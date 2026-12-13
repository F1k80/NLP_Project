import json
import unittest

from gateway.contextual import ContextualAnalyzer, parse_mentions, spans_as_mentions
from gateway.core import Action, ValidationError
from gateway.drafting import TemplateFixtureBackend
from gateway.pilot import SAMPLE_TURNS, TicketPreview, find_spans


class PreviewTests(unittest.TestCase):
    def test_bilingual_clarification_edit_and_correction(self):
        examples = {
            "en": ("Kiera Vale", "kiera.vale@example.invalid", "DEMO-6087", "DEMO-6088"),
            "ar": ("ريم وليد", "reem.stage@example.invalid", "DEMO-٨١٧٥", "DEMO-٨١٧٦"),
        }
        for language, (name, email, old_ref, new_ref) in examples.items():
            with self.subTest(language=language):
                ticket = TicketPreview()
                outputs = [ticket.submit(role, text, language) for role, text in SAMPLE_TURNS[language]]
                missing, complete, edit, corrected = outputs
                self.assertEqual(missing.decision.action, Action.NEED_INFO)
                self.assertEqual(missing.decision.missing_fields, ("order_ref",))
                self.assertIsNone(missing.protected_reply)
                self.assertIsNone(missing.decision.protected_payload)
                self.assertEqual([out.decision.action for out in outputs[1:]], [Action.READY] * 3)
                self.assertEqual(complete.decision.protected_payload["order_ref_token"],
                                 edit.decision.protected_payload["order_ref_token"])
                self.assertNotEqual(edit.decision.protected_payload["order_ref_token"],
                                    corrected.decision.protected_payload["order_ref_token"])
                self.assertIn(edit.decision.protected_payload["order_ref_token"], ticket.thread.vault.retired)
                self.assertEqual(corrected.masked_message.count(corrected.decision.protected_payload["order_ref_token"]), 2)
                for result in outputs[1:]:
                    protected = json.dumps(result.decision.protected_payload, ensure_ascii=False)
                    for value in (name, email, old_ref, new_ref):
                        self.assertNotIn(value, protected)
                        self.assertNotIn(value, result.protected_reply)
                self.assertIn(name, complete.restored["reply"])
                self.assertIn(old_ref, edit.restored["reply"])
                self.assertLess(len(edit.restored["reply"]), len(complete.restored["reply"]))
                self.assertIn(new_ref, corrected.restored["reply"])
                self.assertNotIn(old_ref, corrected.restored["reply"])
                self.assertNotIn(email, corrected.restored["reply"])

    def test_order_alone_requests_issue_instead_of_drafting(self):
        ticket = TicketPreview()
        result = ticket.submit("customer", "Order number DEMO-9254.", "en")
        self.assertEqual(result.decision.missing_fields, ("issue",))
        self.assertIsNone(result.protected_reply)
        result = ticket.submit("customer", "The item arrived damaged.", "en")
        self.assertEqual(result.decision.action, Action.READY)
        self.assertIn("photo of the damage", result.restored["reply"])

    def test_incidental_reference_does_not_confirm_active_order(self):
        ticket = TicketPreview()
        result = ticket.submit("customer", "The parcel is late. I saw DEMO-9284 in a sample.", "en")
        self.assertEqual(result.decision.action, Action.NEED_INFO)
        self.assertNotIn("DEMO-9284", result.masked_message)

    def test_negated_issue_requires_review(self):
        ticket = TicketPreview()
        result = ticket.submit("customer", "Order number DEMO-9126. This is not a late delivery.", "en")
        self.assertEqual(result.decision.action, Action.REVIEW_REQUIRED)
        self.assertIsNone(result.decision.protected_payload)

    def test_conflicting_order_requires_explicit_correction(self):
        ticket = TicketPreview()
        first = ticket.submit("customer", "Order reference DEMO-6204. I want to return it.", "en")
        self.assertEqual(first.decision.action, Action.READY)
        conflicting = ticket.submit("customer", "Order reference DEMO-6205.", "en")
        self.assertEqual(conflicting.decision.action, Action.REVIEW_REQUIRED)
        self.assertIsNone(conflicting.restored)
        self.assertEqual(ticket.thread.facts["order_ref"].value, "DEMO-6204")

    def test_token_budget_is_checked_before_analysis(self):
        def should_not_run(*args):
            self.fail("The analyzer must not run on over-budget input")

        ticket = TicketPreview(should_not_run, len)
        self.assertEqual(ticket.submit("customer", "x" * 513, "en").decision.action, Action.REVIEW_REQUIRED)

    def test_contextual_outputs_feed_the_same_placeholder_boundary(self):
        def generate(system, payload, *, extraction):
            if extraction:
                return '[{"type":"PERSON","text":"نسيم الثريا","occurrence":0}]'
            return json.dumps({
                "updates": {
                    "customer_name": {"value": "نسيم الثريا", "evidence": "معكم نسيم الثريا", "operation": "set"},
                    "order_ref": {"value": "DEMO-9013", "evidence": "رقم الطلب DEMO-9013", "operation": "set"},
                    "issue": {"value": "return_request", "evidence": "طلب إرجاع", "operation": "set"},
                },
                "ambiguous": False,
                "style": None,
            })

        ticket = TicketPreview(ContextualAnalyzer(generate), len)
        result = ticket.submit("customer", "معكم نسيم الثريا. رقم الطلب DEMO-9013. عندي طلب إرجاع.", "ar")
        self.assertEqual(result.decision.action, Action.READY)
        self.assertNotIn("نسيم الثريا", result.masked_message)
        self.assertNotIn("DEMO-9013", result.masked_message)
        self.assertIn("نسيم الثريا", result.restored["reply"])

    def test_nonliteral_model_span_locks_case_without_drafting(self):
        def generates_wrong_entity(*args, **kwargs):
            return '[{"type":"PERSON","text":"Absent name","occurrence":0}]'

        ticket = TicketPreview(ContextualAnalyzer(generates_wrong_entity), len)
        decision = ticket.submit("customer", "The delivery is late.", "en").decision
        self.assertEqual(decision.action, Action.REVIEW_REQUIRED)
        self.assertIsNone(decision.protected_payload)
        self.assertFalse(ticket.thread.history)

    def test_model_update_needs_matching_source_evidence(self):
        def generates_wrong_slot(*args, extraction, **kwargs):
            if extraction:
                return "[]"
            return '{"updates":{"order_ref":{"operation":"set","value":"DEMO-2954","evidence":"DEMO-2954"}},"ambiguous":false,"style":null}'

        ticket = TicketPreview(ContextualAnalyzer(generates_wrong_slot), len)
        result = ticket.submit("customer", "Could someone look into my delivery?", "en")
        self.assertEqual(result.decision.action, Action.REVIEW_REQUIRED)
        self.assertFalse(ticket.thread.facts)

    def test_explicit_bilingual_clarification_and_follow_ups_survive_slot_model_ambiguity(self):
        analyzed = []

        def model(system, payload, *, extraction):
            if not extraction:
                self.fail("Fully recognized clauses should resolve before contextual slot inference")
            text = payload["text"]
            analyzed.append(text)
            if any(text == turns[0][1] for turns in SAMPLE_TURNS.values()):
                return json.dumps(spans_as_mentions(text, find_spans(text, ())), ensure_ascii=False)
            return "malformed extraction"

        for language, turns in SAMPLE_TURNS.items():
            with self.subTest(language=language):
                backend = TemplateFixtureBackend()
                ticket = TicketPreview(ContextualAnalyzer(model), len, backend=backend)
                first = ticket.submit(*turns[0], language)
                self.assertEqual(first.decision.action, Action.NEED_INFO)
                self.assertEqual(first.decision.missing_fields, ("order_ref",))
                self.assertEqual(backend.invocations, 0)
                complete, edit, correction = [ticket.submit(*turn, language) for turn in turns[1:]]
                self.assertEqual([r.decision.action for r in (complete, edit, correction)], [Action.READY] * 3)
                original = complete.draft_request["order_ref_token"]
                self.assertEqual(edit.draft_request["order_ref_token"], original)
                self.assertEqual(edit.draft_request["style"], "short")
                self.assertIn(original, correction.draft_request["retired_tokens"])
                self.assertNotEqual(correction.draft_request["order_ref_token"], original)
                self.assertIsNotNone(correction.restored)
                self.assertEqual(backend.invocations, 3)
        self.assertEqual(analyzed, [turns[0][1] for turns in SAMPLE_TURNS.values()])

    def test_unrecognized_clause_routes_to_contextual_review(self):
        def model(system, payload, *, extraction):
            return '[]' if extraction else '{"updates":{},"ambiguous":true,"style":null}'

        backend = TemplateFixtureBackend()
        ticket = TicketPreview(ContextualAnalyzer(model), len, backend=backend)
        result = ticket.submit("customer", "The delivery is late. I am asking about two separate orders.", "en")
        self.assertEqual(result.decision.action, Action.REVIEW_REQUIRED)
        self.assertEqual(backend.invocations, 0)
        self.assertFalse(ticket.thread.history)

    def test_explicit_resolution_cannot_add_a_missing_detector_span(self):
        def model(system, payload, *, extraction):
            return '[]' if extraction else '{"updates":{},"ambiguous":true,"style":null}'

        backend = TemplateFixtureBackend()
        ticket = TicketPreview(ContextualAnalyzer(model, detector=lambda text, known: ()), len, backend=backend)
        result = ticket.submit("customer", "The delivery is late. The order reference is LAB-3071.", "en")
        self.assertEqual(result.decision.action, Action.REVIEW_REQUIRED)
        self.assertEqual(backend.invocations, 0)
        self.assertNotIn("order_ref", ticket.thread.facts)

    def test_model_occurrence_must_resolve_to_exact_source(self):
        text = "قال وليد ثم رد وليد."
        spans = parse_mentions(text, '[{"type":"PERSON","text":"وليد","occurrence":1}]')
        self.assertEqual(spans[0].start, text.rfind("وليد"))
        with self.assertRaises(ValidationError):
            parse_mentions(text, '[{"type":"PERSON","text":"وليد","occurrence":2}]')
        with self.assertRaises(ValidationError):
            parse_mentions(text, '[{"type":"PERSON","type":"EMAIL","text":"وليد","occurrence":0}]')


if __name__ == "__main__":
    unittest.main()
