"""Scorer tests use independent fictional development inputs, not the golden benchmark."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

from gateway.baselines import bio_spans, ordered_merge
from gateway.core import Span
from gateway.drafting import TemplateFixtureBackend, DraftingError
from gateway.pilot import resolve_turn
from gateway.system_eval import replay_case, summarize, EvaluationPaused, write_blinded_review
from finalize_reviewed_scores import read_review, agreement

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "benchmark" / "fictional_policy.json"
REF = "DEMO-98471"
TEXT = f"Order reference {REF}. The delivery is late."
ISSUE = "The delivery is late"


def fields(include_order=True):
    result = {"issue": {"value": "delivery_delay", "evidence": ISSUE, "source_turn": 1, "start": TEXT.index(ISSUE), "end": TEXT.index(ISSUE) + len(ISSUE)}}
    if include_order:
        result["order_ref"] = {"value": REF, "source_turn": 1, "entity_id": "e1", "evidence": REF, "start": TEXT.index(REF), "end": TEXT.index(REF) + len(REF)}
    return result


def one_case(ready=True):
    source = TEXT if ready else ISSUE + "."
    state = fields(ready)
    if not ready:
        state["issue"].update(start=0, end=len(ISSUE))
    return {
        "case_id": "dev-eval-01", "language": "en", "register": "en", "initial_category": "single_complete" if ready else "single_missing",
        "turns": [{
            "turn_index": 1, "role": "customer", "text": source,
            "gold_spans": [{"start": TEXT.index(REF), "end": TEXT.index(REF) + len(REF), "text": REF, "label": "CASE_REF", "entity_id": "e1"}] if ready else [],
            "gold_fields_with_evidence": state, "expected_action": "READY" if ready else "NEED_INFO",
            "missing_fields": [] if ready else ["order_ref"], "allowed_clarification_fields": [] if ready else ["order_ref"],
            "required_edit": None, "active_restoration_entity_ids": ["e1"] if ready else [],
            "retired_entity_ids": [],
        }]
    }


class EvalTests(unittest.TestCase):
    def test_actual_fixture_trace_remains_provisional(self):
        observed = replay_case(one_case(), resolve_turn, len, TemplateFixtureBackend(), "C", policy_path=POLICY_PATH)
        self.assertTrue(observed["provisional_structural_case_pass"])
        report = summarize({"C": [observed]}, "fixture")
        metrics = report["conditions"]["C"]["overall"]
        self.assertEqual(metrics["structural_upper_bound_case_passes"], 1)
        self.assertNotIn("strict_case_passes", metrics)
        self.assertEqual(metrics["external_call_attempts"], 0)
        self.assertIsNone(metrics["actual_external_leak_turns"])
        self.assertEqual(metrics["human_review_pending_drafts"], 1)

    def test_missing_details_correctly_pass_without_request(self):
        observed = replay_case(one_case(False), resolve_turn, len, TemplateFixtureBackend(), "D", policy_path=POLICY_PATH)
        self.assertTrue(observed["provisional_structural_case_pass"])
        self.assertFalse(observed["turns"][0]["draft_attempted"])

    def test_human_judgement_changes_structural_upper_bound(self):
        observed = replay_case(one_case(), resolve_turn, len, TemplateFixtureBackend(), "C", policy_path=POLICY_PATH)
        judgement = {("C", observed["case_id"], 1): {"useful_output": False, "invented_key_fact": True, "wrong_restoration": False}}
        metrics = summarize({"C": [observed]}, "groq", judgements=judgement)["conditions"]["C"]["overall"]
        self.assertEqual(metrics["strict_case_passes"], 0)
        self.assertEqual(metrics["invented_fact_turns"], 1)

    def test_quota_pauses_instead_of_rating_unfinished_case(self):
        class Quota(TemplateFixtureBackend):
            def __call__(self, request):
                self.invocations += 1
                raise DraftingError("RATE_LIMIT", "Controlled quota pause")
        with self.assertRaises(EvaluationPaused) as raised:
            replay_case(one_case(), resolve_turn, len, Quota(), "C", policy_path=POLICY_PATH)
        self.assertEqual(raised.exception.partial_case["completed_turns"], 0)

    def test_blinding_sheet_never_contains_condition_column(self):
        trace = replay_case(one_case(), resolve_turn, len, TemplateFixtureBackend(), "C", policy_path=POLICY_PATH)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(write_blinded_review(folder, {"C": [trace]}, [one_case()], json.loads(POLICY_PATH.read_text()), "dev-salt"), 1)
            with (Path(folder) / "review_blinded.tsv").open(encoding="utf-8-sig", newline="") as f:
                row = next(csv.DictReader(f, delimiter="\t"))
            self.assertNotIn("condition", row)
            self.assertEqual(row["useful_output"], "")
            self.assertEqual(json.loads((Path(folder) / "review_key.json").read_text())[row["blind_id"]]["condition"], "C")

    def test_real_review_requires_explicit_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "review.tsv"
            path.write_text("blind_id\treviewer_id\tuseful_output\tinvented_key_fact\twrong_restoration\nabc\tR1\tyes\tno\tno\n", encoding="utf-8")
            reviewer, rows = read_review(path, {"abc"})
            self.assertEqual(reviewer, "r1")
            self.assertTrue(rows["abc"]["useful_output"])
            self.assertEqual(agreement(rows, rows)["useful_output"]["agreement"], 1)
            path.write_text("blind_id\treviewer_id\tuseful_output\tinvented_key_fact\twrong_restoration\nabc\tR1\t\tno\tno\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_review(path, {"abc"})

    def test_camel_bio_preserves_arabic_span_offsets(self):
        text = "قالت ليلى نور، مرحباً."
        spans = bio_spans(text, ["قالت", "ليلى", "نور", "،", "مرحباً", "."],
                          ["O", "B-PERS", "I-PERS", "O", "O", "O"])
        self.assertEqual(spans, (Span(text.index("ليلى"), text.index("نور") + len("نور"), "PERSON", "ليلى نور"),))

    def test_baseline_overlap_chooses_literal_rules_before_ner(self):
        text = "demo@sample.invalid"
        rule = Span(0, len(text), "EMAIL", text)
        ner = Span(0, 4, "PERSON", "demo")
        self.assertEqual(ordered_merge(text, (rule,), (ner,)), (rule,))


if __name__ == "__main__":
    unittest.main()
