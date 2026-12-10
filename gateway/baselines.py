"""Real Presidio/spaCy + CAMeL baseline, with deterministic span reconciliation.

Run the heavyweight recognizers in an independent environment, then replay
their text-only predictions using the same slot interpreter as every condition.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import importlib.metadata as metadata
import json
from pathlib import Path
import re

from .contextual import candidate_spans
from .core import LABELS, Span, ValidationError, validate_spans

PRESIDIO_MAP = {
    "PERSON": "PERSON", "LOCATION": "ADDRESS", "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE", "CREDIT_CARD": "FINANCIAL_ID", "IBAN_CODE": "FINANCIAL_ID",
}
CAMEL_MAP = {"PER": "PERSON", "PERS": "PERSON", "PERSON": "PERSON",
             "LOC": "ADDRESS", "LOCATION": "ADDRESS"}
ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


def bio_spans(text, tokens, labels):
    if len(tokens) != len(labels):
        raise ValidationError("CAMeL labels do not align to its token sequence")
    positions = []
    cursor = 0
    for token in tokens:
        start = text.find(token, cursor)
        if start < 0:
            raise ValidationError("CAMeL token surface does not align to the original text")
        positions.append((start, start + len(token)))
        cursor = start + len(token)
    spans, current = [], None
    for label, (start, end) in zip(labels, positions):
        prefix, _, source = label.partition("-")
        mapped = CAMEL_MAP.get(source.upper())
        if mapped and prefix.upper() == "I" and current and current[2] == mapped:
            current = (current[0], end, mapped)
            continue
        if current:
            a, b, kind = current
            spans.append(Span(a, b, kind, text[a:b]))
            current = None
        if mapped and prefix.upper() in {"B", "I"}:
            current = (start, end, mapped)
    if current:
        a, b, kind = current
        spans.append(Span(a, b, kind, text[a:b]))
    return tuple(spans)


def ordered_merge(text, *groups):
    """Literal domain candidates outrank NER spans; no gold labels are consulted."""
    chosen = []
    for group in groups:
        for span in sorted(group, key=lambda s: (-(s.end - s.start), s.start, s.end, s.label)):
            if span.label not in LABELS or text[span.start:span.end] != span.text:
                raise ValidationError("A recognizer returned an invalid source span")
            if not any(span.start < old.end and old.start < span.end for old in chosen):
                chosen.append(span)
    return validate_spans(text, tuple(chosen))


class PresidioCamelDetector:
    """Presidio English spaCy and Arabic AraBERT NER, plus fixed domain rules."""

    def __init__(self):
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from camel_tools.ner import NERecognizer
        from camel_tools.tokenizers.word import simple_word_tokenize

        config = {"nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}
        nlp = NlpEngineProvider(nlp_configuration=config).create_engine()
        self.presidio = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
        self.supported = set(self.presidio.get_supported_entities(language="en"))
        self.camel = NERecognizer.pretrained(model_name="arabert", use_gpu=False)
        self.tokenize = simple_word_tokenize
        self.info = {
            "packages": {name: metadata.version(name) for name in
                         ("presidio-analyzer", "spacy", "en-core-web-sm", "camel-tools", "transformers", "torch")},
            "english_model": "en_core_web_sm",
            "arabic_model": "CAMeL ner-arabert",
            "threshold": 0.35,
            "coverage": {
                "presidio_entities": sorted(self.supported & PRESIDIO_MAP.keys()),
                "camel_labels": sorted(self.camel.labels()),
                "domain": "Structured identifier rules and case-scoped literal reuse",
                "location_mapping": "LOCATION/LOC -> ADDRESS; broad geographic mentions may be over-masked",
                "mixed": "Both recognizers; rules take precedence on overlaps",
            },
        }

    def detect(self, text, language, known_values=()):
        rules = candidate_spans(text, known_values)
        supported = self.supported & PRESIDIO_MAP.keys()
        # The English NER is used on English/mixed messages; structured
        # recognizers still run for Arabic messages.
        if language == "ar":
            supported -= {"PERSON", "LOCATION"}
        english = []
        if supported:
            for item in self.presidio.analyze(text=text, language="en",
                                              entities=sorted(supported), score_threshold=0.35):
                label = PRESIDIO_MAP.get(item.entity_type)
                if label:
                    english.append(Span(item.start, item.end, label, text[item.start:item.end]))
        arabic = ()
        if language in {"ar", "mixed"} or ARABIC.search(text):
            tokens = self.tokenize(text)
            if tokens:
                arabic = bio_spans(text, tokens, self.camel.predict_sentence(tokens))
        return ordered_merge(text, rules, english, arabic)


def baseline_predictions(cases, detector, golden_sha, output):
    rows = []
    for case in cases:
        for turn in case["turns"]:
            text = turn["text"]
            try:
                spans = detector.detect(text, case["language"])
                valid, error = True, None
            except ValidationError as exc:
                spans, valid, error = (), False, str(exc)
            rows.append({
                "case_id": case["case_id"], "turn_index": turn["turn_index"],
                "language": case["language"], "text_sha256": sha256(text.encode()).hexdigest(),
                "valid": valid, "error": error,
                "spans": [{"start": s.start, "end": s.end, "label": s.label, "text": s.text} for s in spans],
            })
    payload = {
        "status": "COMPLETED", "condition": "E", "golden_sha256": golden_sha,
        "recognizers": detector.info, "cases": len(cases), "turns": len(rows), "predictions": rows,
        "note": "Recognizer inputs were current-turn text and language only; no gold labels or states were supplied.",
    }
    Path(output).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


class PrecomputedBaseline:
    """Validate the complete text-only prediction file before condition E replay."""

    def __init__(self, path, cases, golden_sha):
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if (report.get("status") != "COMPLETED" or report.get("condition") != "E"
                or report.get("golden_sha256") != golden_sha):
            raise ValueError("Condition E predictions do not match the frozen benchmark")
        rows = report["predictions"]
        by_key = {(row["case_id"], row["turn_index"]): row for row in rows}
        expected = {(case["case_id"], t["turn_index"]) for case in cases for t in case["turns"]}
        if len(rows) != len(by_key) or set(by_key) != expected:
            raise ValueError("Condition E must cover every frozen input turn exactly once")
        self.by_text = {}
        self.info = report["recognizers"]
        for case in cases:
            language = case["language"]
            for turn in case["turns"]:
                text = turn["text"]
                row = by_key[(case["case_id"], turn["turn_index"])]
                digest = sha256(text.encode()).hexdigest()
                if row["text_sha256"] != digest or row["language"] != language:
                    raise ValueError("Condition E input hash mismatch")
                spans = validate_spans(text, tuple(Span(**span) for span in row["spans"]))
                value = (row["valid"], row["error"], spans)
                key = (language, digest)
                if key in self.by_text and self.by_text[key] != value:
                    raise ValueError("Inconsistent duplicate-text baseline predictions")
                self.by_text[key] = value

    def detector(self, language):
        def detect(text, known_values):
            valid, error, spans = self.by_text[(language, sha256(text.encode()).hexdigest())]
            if not valid:
                raise ValidationError("Condition E recognizer could not produce valid spans")
            return ordered_merge(text, candidate_spans(text, known_values), spans)
        return detect
