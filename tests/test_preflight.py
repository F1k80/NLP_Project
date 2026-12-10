import json
import unittest

from gateway.adapter import extraction_example
from gateway.contextual import ContextualAnalyzer, FormatError, merge_spans, parse_mentions
from gateway.core import ValidationError
from gateway.data_sources import SOURCES, audit_source
from gateway.pilot import find_spans
from preflight import DEV_FILE, replay


class StubTokenizer:
    eos_token_id = 7

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return [1, 2, 3]

    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))


class PreflightTests(unittest.TestCase):
    def test_observed_outputs_reproduce_three_to_five_exact_cases_in_replay(self):
        dev = json.loads(DEV_FILE.read_text(encoding="utf-8"))
        result = replay(dev)
        self.assertEqual((result["base"]["valid"], result["base"]["exact"]), (5, 3))
        self.assertEqual((result["rule_merge"]["valid"], result["rule_merge"]["exact"]), (5, 5))
        last = result["rule_merge"]["cases"][-1]
        self.assertEqual(last["id"], "dev_negative")
        self.assertFalse(last["valid"])

    def test_partial_email_disagreement_still_requires_review(self):
        text = "Contact vera@example.invalid."
        model = parse_mentions(text, '[{"type":"PERSON","text":"vera","occurrence":0}]')
        with self.assertRaises(ValidationError):
            merge_spans(text, find_spans(text, ()), model)

    def test_invalid_detector_json_gets_one_retry(self):
        outputs = iter(['["{broken} trailing', "[]"])
        requests = []

        def model(system, payload, *, extraction):
            requests.append((system, payload, extraction))
            return next(outputs)

        self.assertEqual(ContextualAnalyzer(model).detect("Delivery costs ٣٠ ريال."), ())
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0][1], requests[1][1])
        self.assertNotEqual(requests[0][0], requests[1][0])

    def test_repeated_format_error_stops_after_second_request(self):
        calls = []

        def model(*args, **kwargs):
            calls.append("attempt")
            return "invalid"

        with self.assertRaises(FormatError):
            ContextualAnalyzer(model).detect("Please review.")
        self.assertEqual(calls, ["attempt", "attempt"])

    def test_nonliteral_entity_is_not_retried(self):
        calls = []

        def model(*args, **kwargs):
            calls.append("attempt")
            return '[{"type":"PERSON","text":"Absent name","occurrence":0}]'

        with self.assertRaises(ValidationError):
            ContextualAnalyzer(model).detect("Delivery costs ٣٠ ريال.")
        self.assertEqual(calls, ["attempt"])

    def test_the_prompt_has_no_trainable_labels_and_target_has_eos(self):
        tokenizer = StubTokenizer()
        batch = extraction_example(tokenizer, "A regular message.", [])
        self.assertEqual(batch["labels"], [-100, -100, -100, ord("["), ord("]"), 7])
        self.assertEqual(batch["input_ids"], [1, 2, 3, ord("["), ord("]"), 7])
        self.assertEqual(len(batch["attention_mask"]), len(batch["labels"]))
        with self.assertRaises(ValueError):
            extraction_example(tokenizer, "A regular message.", [], max_length=5)

    def test_source_audit_keeps_unmapped_annotations_visible(self):
        text = "Customer Imani Vale at Stage Company."
        rows = [
            {"language": "Spanish", "generated_text": text, "pii_spans": []},
            {
                "language": "English", "generated_text": text,
                "pii_spans": [
                    {"start": text.index("Imani"), "end": text.index(" Vale") + 5, "label": "name"},
                    {"start": text.index("Stage"), "end": len(text) - 1, "label": "company"},
                ],
            },
        ]
        info = SOURCES["gretelai/synthetic_pii_finance_multilingual"]
        audit = audit_source(rows, info, StubTokenizer())
        self.assertEqual(audit["scanned"], 2)
        self.assertEqual(audit["sampled"], 1)
        self.assertEqual(audit["candidate_target_label_counts"], {"PERSON": 1})
        self.assertEqual(audit["unmapped_label_counts"], {"company": 1})
        self.assertEqual(audit["potentially_usable_whole_rows"], 0)
