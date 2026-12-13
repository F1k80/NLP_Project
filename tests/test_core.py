from dataclasses import replace
import json
from threading import Lock
import unittest
from gateway.core import Action, FieldUpdate, Span, Thread, Turn, ValidationError, Vault, validate_spans
from gateway.scoring import TurnOutcome, score_threads


def span(text, value, label="CASE_REF"):
    i = text.index(value)
    return Span(i, i + len(value), label, value)


def complete(ref="DEMO-041", name=None):
    text = f"Order {ref} has not arrived."
    spans = [span(text, ref)]
    updates = {"order_ref": FieldUpdate(ref, f"Order {ref}"), "issue": FieldUpdate("delivery_delay", "has not arrived")}
    if name:
        text += f" Customer {name}."
        spans.append(span(text, name, "PERSON"))
        updates["customer_name"] = FieldUpdate(name, f"Customer {name}")
    return Turn("customer", text, tuple(spans), updates)


def fresh(**kwargs):
    return Thread(token_counter=lambda text: len(text.encode("utf-8")), **kwargs)


def response(thread, summary=None, reply=None):
    order = thread.facts["order_ref"].token
    person = thread.facts["customer_name"].token if "customer_name" in thread.facts else None
    return {"scope": thread.vault.scope, "order_ref_token": order, "customer_token": person,
            "summary": summary if summary is not None else f"Delivery query for {order}.",
            "reply": reply if reply is not None else f"Please check the delivery policy for {order}."}


class StateChecks(unittest.TestCase):
    def test_transaction_reuses_runtime_tokenizer_without_copying_it(self):
        class Runtime:
            def __init__(self):
                self.tokenizer_lock = Lock()

            def token_count(self, text):
                with self.tokenizer_lock:
                    return len(text.encode("utf-8"))

        counter = Runtime().token_count
        thread = Thread(counter)
        self.assertEqual(thread.apply(complete()).action, Action.READY)
        self.assertIs(thread.token_counter, counter)
        history = list(thread.history)
        facts = dict(thread.facts)
        tokens = dict(thread.vault.by_token)
        input_units = thread.input_units

        text = "Order DEMO-042."
        invalid = Turn("customer", text, (span(text, "DEMO-042"),),
                       {"order_ref": FieldUpdate("DEMO-999", text)})
        self.assertEqual(thread.apply(invalid).action, Action.REVIEW_REQUIRED)
        self.assertTrue(thread.review_locked)
        self.assertIs(thread.token_counter, counter)
        self.assertEqual(thread.history, history)
        self.assertEqual(thread.facts, facts)
        self.assertEqual(thread.vault.by_token, tokens)
        self.assertEqual(thread.input_units, input_units)

    def test_missing_both_has_targeted_question_and_no_payload(self):
        d = fresh().apply(Turn("customer", "Please help."))
        self.assertEqual(d.action, Action.NEED_INFO)
        self.assertEqual(set(d.missing_fields), {"order_ref", "issue"})
        self.assertIsNone(d.protected_payload)

    def test_arabic_missing_order_question(self):
        d = fresh().apply(Turn("customer", "الطلب متأخر.", updates={"issue": FieldUpdate("delivery_delay", "الطلب متأخر")}, language="ar"))
        self.assertEqual(d.question, "ما رقم الطلب؟")
        self.assertIsNone(d.protected_payload)

    def test_missing_issue_does_not_request_name(self):
        text = "Order DEMO-041."
        d = fresh().apply(Turn("customer", text, (span(text, "DEMO-041"),), {"order_ref": FieldUpdate("DEMO-041", text)}))
        self.assertEqual(d.missing_fields, ("issue",))
        self.assertNotIn("name", d.question)

    def test_follow_up_completes_known_issue(self):
        t = fresh()
        t.apply(Turn("customer", "It has not arrived.", updates={"issue": FieldUpdate("delivery_delay", "has not arrived")}))
        text = "My reference is DEMO-041."
        d = t.apply(Turn("customer", text, (span(text, "DEMO-041"),), {"order_ref": FieldUpdate("DEMO-041", text)}))
        self.assertEqual(d.action, Action.READY)
        self.assertEqual(d.protected_payload["issue_category"], "delivery_delay")

    def test_name_is_optional_for_ready_case(self):
        d = fresh().apply(complete())
        self.assertEqual(d.action, Action.READY)
        self.assertIsNone(d.protected_payload["customer_token"])

    def test_protected_payload_excludes_raw_identifiers(self):
        d = fresh().apply(complete(name="Lina"))
        encoded = json.dumps(d.protected_payload)
        self.assertNotIn("DEMO-041", encoded)
        self.assertNotIn("Lina", encoded)

    def test_employee_style_edit_keeps_confirmed_facts(self):
        t = fresh()
        first = t.apply(complete(name="Lina")).protected_payload
        later = t.apply(Turn("employee", "Make the draft shorter.")).protected_payload
        self.assertEqual(first["order_ref_token"], later["order_ref_token"])
        self.assertEqual(first["customer_token"], later["customer_token"])
        self.assertEqual(first["issue_category"], later["issue_category"])

    def test_explicit_correction_allocates_new_token(self):
        t = fresh()
        old = t.apply(complete()).protected_payload["order_ref_token"]
        text = "Correction: the reference is DEMO-042."
        new = t.apply(Turn("customer", text, (span(text, "DEMO-042"),), {"order_ref": FieldUpdate("DEMO-042", text, "correct")})).protected_payload["order_ref_token"]
        self.assertNotEqual(old, new)
        self.assertIn(old, t.vault.retired)
        self.assertEqual(t.vault.by_token[old][1], "DEMO-041")

    def test_unexplained_reference_change_requires_review(self):
        t = fresh()
        t.apply(complete())
        text = "The reference is DEMO-042."
        d = t.apply(Turn("customer", text, (span(text, "DEMO-042"),), {"order_ref": FieldUpdate("DEMO-042", text)}))
        self.assertEqual(d.action, Action.REVIEW_REQUIRED)
        self.assertIsNone(d.protected_payload)
        self.assertEqual(t.facts["order_ref"].value, "DEMO-041")

    def test_clear_reference_returns_to_need_info(self):
        t = fresh()
        old = t.apply(complete()).protected_payload["order_ref_token"]
        text = "That reference was wrong; I do not have one."
        d = t.apply(Turn("customer", text, updates={"order_ref": FieldUpdate(None, text, "clear")}))
        self.assertEqual(d.action, Action.NEED_INFO)
        self.assertIn(old, t.vault.retired)

    def test_invented_reference_is_rejected(self):
        t = fresh()
        d = t.apply(Turn("customer", "My order is late.", updates={"order_ref": FieldUpdate("DEMO-999", "My order is late.")}))
        self.assertEqual(d.action, Action.REVIEW_REQUIRED)
        self.assertFalse(t.facts)

    def test_evidence_from_another_turn_is_rejected(self):
        d = fresh().apply(Turn("customer", "Please help.", updates={"issue": FieldUpdate("delivery_delay", "not arrived")}))
        self.assertEqual(d.action, Action.REVIEW_REQUIRED)

    def test_failed_turn_does_not_commit_partial_vault(self):
        t = fresh()
        text = "Order DEMO-041."
        t.apply(Turn("customer", text, (span(text, "DEMO-041"),), {"order_ref": FieldUpdate("DEMO-999", text)}))
        self.assertFalse(t.vault.by_token)
        self.assertFalse(t.history)

    def test_manual_review_lock_cannot_be_bypassed_by_next_turn(self):
        t = fresh()
        t.apply(Turn("customer", "Two customer cases.", ambiguous=True))
        self.assertEqual(t.apply(complete()).action, Action.REVIEW_REQUIRED)

    def test_fifth_input_turn_requires_review(self):
        t = fresh()
        for _ in range(4):
            self.assertEqual(t.apply(Turn("customer", "Help.")).action, Action.NEED_INFO)
        self.assertEqual(t.apply(Turn("customer", "Help.")).action, Action.REVIEW_REQUIRED)

    def test_budget_counts_prior_turns(self):
        t = fresh(max_tokens=10)
        t.apply(Turn("customer", "123456"))
        self.assertEqual(t.apply(Turn("customer", "78901")).action, Action.REVIEW_REQUIRED)

    def test_unsupported_issue_requires_review(self):
        d = fresh().apply(Turn("customer", "Password issue.", updates={"issue": FieldUpdate("password_reset", "Password issue")}))
        self.assertEqual(d.action, Action.REVIEW_REQUIRED)


class PlaceholderChecks(unittest.TestCase):
    def test_repeated_arabic_name_reuses_token(self):
        v = Vault()
        text = "نورة ثم نورة"
        spans = (Span(0, 4, "PERSON", "نورة"), Span(8, 12, "PERSON", "نورة"))
        protected = v.protect(text, spans)
        token = v.by_value[("PERSON", "نورة")]
        self.assertEqual(protected.count(token), 2)
        self.assertEqual(len(v.by_token), 1)

    def test_separate_threads_have_different_namespaces(self):
        a, b = Vault(), Vault()
        self.assertNotEqual(a.ensure("PERSON", "Lina"), b.ensure("PERSON", "Lina"))

    def test_bad_offsets_rejected(self):
        with self.assertRaises(ValidationError):
            validate_spans("Lina", (Span(0, 3, "PERSON", "Lina"),))

    def test_boolean_offsets_rejected(self):
        with self.assertRaises(ValidationError):
            validate_spans("Lina", (Span(False, 4, "PERSON", "Lina"),))

    def test_overlap_requires_review(self):
        with self.assertRaises(ValidationError):
            validate_spans("Lina Ali", (Span(0, 8, "PERSON", "Lina Ali"), Span(0, 4, "PERSON", "Lina")))

    def test_forged_input_token_rejected(self):
        with self.assertRaises(ValidationError):
            Vault().protect("Use [PERSON_deadbeef_0001]", ())

    def test_valid_bound_response_restores_locally(self):
        t = fresh()
        t.apply(complete(name="Lina"))
        p, o = t.facts["customer_name"].token, t.facts["order_ref"].token
        restored = t.restore(response(t, reply=f"Dear {p}, the reference is {o}."))
        self.assertIn("Dear Lina", restored["reply"])
        self.assertIn("DEMO-041", restored["reply"])

    def test_restored_reply_is_not_appended_to_outbound_history(self):
        t = fresh()
        t.apply(complete(name="Lina"))
        t.restore(response(t))
        self.assertEqual(len(t.history), 1)
        self.assertNotIn("Lina", json.dumps(t.history))

    def test_wrong_case_binding_rejected(self):
        t = fresh()
        t.apply(complete())
        wrong = response(t)
        wrong["scope"] = "anothercase"
        with self.assertRaises(ValidationError):
            t.restore(wrong)

    def test_unknown_response_token_rejected(self):
        t = fresh()
        t.apply(complete())
        with self.assertRaises(ValidationError):
            t.restore(response(t, reply="Hello [PERSON_unknown_0001]."))

    def test_retired_token_rejected_even_if_active_binding_correct(self):
        t = fresh()
        old = t.apply(complete()).protected_payload["order_ref_token"]
        text = "Correction: DEMO-042."
        t.apply(Turn("customer", text, (span(text, "DEMO-042"),), {"order_ref": FieldUpdate("DEMO-042", text, "correct")}))
        with self.assertRaises(ValidationError):
            t.restore(response(t, reply=f"Use {old}."))

    def test_known_plaintext_in_response_rejected(self):
        t = fresh()
        t.apply(complete(name="Lina"))
        with self.assertRaises(ValidationError):
            t.restore(response(t, reply="Hello Lina."))

    def test_contact_details_are_not_restored_by_default(self):
        t = fresh()
        base = complete(name="Lina")
        text = base.text + " Email lina@example.com."
        t.apply(replace(base, text=text, spans=base.spans + (span(text, "lina@example.com", "EMAIL"),)))
        email = t.vault.by_value[("EMAIL", "lina@example.com")]
        result = t.restore(response(t, reply=f"Contact remains {email}."))
        self.assertIn(email, result["reply"])
        self.assertNotIn("lina@example.com", result["reply"])


def outcome(expected="READY", observed="READY", **kwargs):
    values = dict(state_correct=True, placeholders_consistent=True, identifier_leak=False, invented_key_fact=False, wrong_restoration=False, useful_output=True)
    values.update(kwargs)
    return TurnOutcome(expected, observed, **values)


class ScoringChecks(unittest.TestCase):
    def test_correct_final_turn_cannot_erase_earlier_leak(self):
        result = score_threads([[outcome(identifier_leak=True), outcome()]])
        self.assertEqual(result["strict_case_passes"], 0)
        self.assertEqual(result["final_state_accuracy"], 1)

    def test_correct_clarification_can_pass_unresolved_case(self):
        result = score_threads([[outcome("NEED_INFO", "NEED_INFO")]])
        self.assertEqual(result["strict_case_passes"], 1)
        self.assertEqual(result["gold_ready_turns"], 0)
        self.assertIsNone(result["useful_ready_draft_rate"])

    def test_ready_coverage_excludes_expected_clarifications(self):
        result = score_threads([[outcome("NEED_INFO", "NEED_INFO"), outcome()], [outcome("NEED_INFO", "NEED_INFO")]])
        self.assertEqual(result["gold_ready_turns"], 1)
        self.assertEqual(result["useful_ready_draft_rate"], 1)

    def test_false_ready_is_counted(self):
        result = score_threads([[outcome("NEED_INFO", "READY")]])
        self.assertEqual(result["false_ready_turns"], 1)
        self.assertEqual(result["strict_case_passes"], 0)

    def test_longer_threads_do_not_get_extra_macro_weight(self):
        result = score_threads([[outcome("READY", "NEED_INFO")], [outcome(), outcome(), outcome()]])
        self.assertEqual(result["turn_action_accuracy"], 0.75)
        self.assertEqual(result["case_macro_turn_action_accuracy"], 0.5)

    def test_missing_observation_flags_cannot_be_strings(self):
        with self.assertRaises(ValueError):
            outcome(identifier_leak="False")

    def test_empty_or_incomplete_trace_is_rejected(self):
        with self.assertRaises(ValueError):
            score_threads([[]])


if __name__ == "__main__":
    unittest.main()
