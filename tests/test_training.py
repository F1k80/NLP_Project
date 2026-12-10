import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from gateway.contextual import candidate_spans, merge_spans, parse_mentions
from gateway.extraction_eval import compare_detector, paired_cases
from gateway.separation import separate
from gateway.training_data import (
    bounded_windows, normalized, synthetic_items, summarize,
)
from train_adapter import run_training


class TrainingPreparationTests(unittest.TestCase):
    def test_synthetic_examples_are_unique_and_families_are_partitioned(self):
        rows = synthetic_items()
        self.assertEqual(len(rows), 600)
        self.assertEqual(len({normalized(row["text"]) for row in rows}), 600)
        groups = {split: {row["source_family"] for row in rows if row["split"] == split} for split in ("train", "dev")}
        self.assertTrue(groups["train"].isdisjoint(groups["dev"]))
        self.assertEqual(summarize(rows)["training_views"], 1080)
        for row in rows:
            parse_mentions(row["text"], json.dumps(row["mentions"], ensure_ascii=False))

    def test_windows_preserve_mapped_annotations_and_exclude_unsupported_ones(self):
        source = "Contact Mara Vale. A distinct record follows."
        spans = [(source.index("Mara"), source.index(" Vale") + 5, "name"),
                 (source.index("distinct"), source.index("distinct") + len("distinct"), "other")]
        candidates = list(bounded_windows(source, spans, {"name": "PERSON"}, set()))
        self.assertEqual(len(candidates), 1)
        text, protected = candidates[0]
        self.assertEqual(text, "Contact Mara Vale.")
        self.assertEqual(protected[0].text, "Mara Vale")
        self.assertEqual(text[protected[0].start:protected[0].end], "Mara Vale")

    def test_digit_normalization_returns_original_arabic_surface(self):
        text = "رقم الطلب LAB-٧١٢٩."
        raw = '[{"type":"CASE_REF","text":"LAB-7129","occurrence":0}]'
        self.assertEqual(parse_mentions(text, raw, normalize_digits=True)[0].text, "LAB-٧١٢٩")

    def test_literal_customer_title_is_removed_from_contextual_person(self):
        text = "العميلة منى نجيب تسأل."
        raw = '[{"type":"PERSON","text":"العميلة منى نجيب","occurrence":0}]'
        self.assertEqual(merge_spans(text, (), parse_mentions(text, raw))[0].text, "منى نجيب")

    def test_explicit_price_is_distinguished_from_financial_identifier(self):
        text = "سعر المنتج ٤٥٠ ريالاً."
        raw = '[{"type":"FINANCIAL_ID","text":"٤٥٠ ريالاً","occurrence":0}]'
        self.assertEqual(merge_spans(text, (), parse_mentions(text, raw)), ())
        text = "Account number 450."
        raw = '[{"type":"FINANCIAL_ID","text":"450","occurrence":0}]'
        self.assertEqual(len(merge_spans(text, (), parse_mentions(text, raw))), 1)

    def test_whole_country_code_phone_is_retained_once(self):
        spans = candidate_spans("Contact +1 212-555-0101.")
        self.assertEqual([(s.label,s.text) for s in spans], [("PHONE","+1 212-555-0101")])

    def test_overlap_excludes_the_entire_offending_family(self):
        rows = [
            {"id": "a", "split": "train", "source_family": "family-a", "text": "A unique long example."},
            {"id": "b", "split": "train", "source_family": "family-a", "text": "Another variant."},
            {"id": "c", "split": "dev", "source_family": "family-c", "text": "Independent development."},
        ]
        gold = [{"case_id": "test-fixture", "turns": [{"turn_index": 1, "text": "A unique long example."}]}]
        remaining, evidence = separate(rows, gold, [])
        self.assertEqual([row["id"] for row in remaining], ["c"])
        self.assertEqual(evidence["excluded_families"], 1)

    def test_invalid_negative_prediction_never_counts_as_success(self):
        cases = [{"case_id": "fixture", "language": "en", "turns": [
            {"turn_index": 1, "text": "Delivery is available.", "gold_spans": []}
        ]}]
        invalid = compare_detector(cases, lambda *args,**kwargs: "invalid", False)
        correct = compare_detector(cases, lambda *args,**kwargs: "[]", True)
        self.assertEqual(invalid["strict_extraction_passes"], 0)
        self.assertEqual(correct["strict_extraction_passes"], 1)
        self.assertEqual(paired_cases(invalid, correct)["wrong_to_right"], 1)

    def test_pending_benchmark_blocks_training_before_installation(self):
        dev = json.loads(Path("data/readiness_dev.json").read_text(encoding="utf-8"))
        report = {"model_revision": dev["model_revision"], "source_revisions": dev["source_revisions"]}
        with tempfile.TemporaryDirectory(prefix="training-gate-check-") as directory:
            with patch("train_adapter.load_prepared", return_value=([],report,"unit-fixture")), \
                    patch("train_adapter.verify_remote", side_effect=ValueError("Golden benchmark reviews incomplete")), \
                    patch("train_adapter.install_dependencies") as install:
                result = run_training(directory, "fixture", "owner/repo", "0"*40, compare_extraction=False)
                install.assert_not_called()
            with ZipFile(result) as bundle:
                actual = json.loads(bundle.read("training_report.json"))
            self.assertEqual(actual["status"], "BLOCKED")
            self.assertEqual(actual["training_steps"], 0)
