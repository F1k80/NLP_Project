"""Audit literal labels in the public training sources before conversion."""

from collections import Counter
from itertools import islice
import json


SOURCES = {
    "mabahboh/sitr-arabic-pii": {
        "language": "ar", "text": "text", "spans": "entities",
        "map": {
            "private_phone": "PHONE", "gulf_phone": "PHONE", "syria_phone": "PHONE", "spoken_phone": "PHONE",
            "private_email": "EMAIL", "private_address": "ADDRESS", "national_address": "ADDRESS",
            "short_address": "ADDRESS", "account_number": "FINANCIAL_ID", "gulf_iban": "FINANCIAL_ID",
            "credit_card": "FINANCIAL_ID", "card_pin": "FINANCIAL_ID", "card_cvv": "FINANCIAL_ID",
        },
    },
    "gretelai/synthetic_pii_finance_multilingual": {
        "language": "en", "text": "generated_text", "spans": "pii_spans",
        "map": {
            "name": "PERSON", "street_address": "ADDRESS", "phone_number": "PHONE",
            "email": "EMAIL", "bban": "FINANCIAL_ID", "iban": "FINANCIAL_ID",
            "credit_card_number": "FINANCIAL_ID", "account_pin": "FINANCIAL_ID",
        },
    },
}


def parse_source_spans(text, raw):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Source row has empty text")
    spans = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(spans, list):
        raise ValueError("Source annotations must be a list")
    result = []
    for span in spans:
        span = json.loads(span) if isinstance(span, str) else span
        if not isinstance(span, dict):
            raise ValueError("A source annotation must be an object")
        start, end, label = span.get("start"), span.get("end"), span.get("label")
        if (
            type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
            or not isinstance(label, str) or not label.strip()
        ):
            raise ValueError("Source annotation has invalid offsets or label")
        if "text" in span and text[start:end] != span["text"]:
            raise ValueError("Source annotation disagrees with the text")
        result.append((start, end, label.strip().casefold()))
    return sorted(result)


def audit_source(rows, spec, tokenizer, desired=64, scan_limit=1536):
    sizes, observations, mapped, errors = Counter(), Counter(), Counter(), Counter()
    label_map = spec["map"]
    for row in islice(rows, scan_limit):
        sizes["scanned"] += 1
        if spec["language"] == "en" and str(row.get("language", "")).strip().casefold() != "english":
            continue
        sizes["sampled"] += 1
        try:
            text = row[spec["text"]]
            spans = parse_source_spans(text, row[spec["spans"]])
            labels = [label for _, _, label in spans]
            observations.update(labels)
            mapped.update(label_map[label] for label in labels if label in label_map)
            within_budget = len(tokenizer.encode(text, add_special_tokens=False)) <= 512
            nonoverlap = all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
            sizes["valid"] += 1
            sizes["within_512_source_tokens"] += within_budget
            sizes["nonoverlapping"] += nonoverlap
            sizes["potentially_usable_whole_rows"] += (
                bool(labels) and all(label in label_map for label in labels) and within_budget and nonoverlap
            )
        except (ValueError, TypeError, KeyError) as exc:
            errors[type(exc).__name__] += 1
        if sizes["sampled"] >= desired:
            break
    return {
        "sample_target": desired,
        "scanned": sizes["scanned"],
        "sampled": sizes["sampled"],
        "valid": sizes["valid"],
        "within_512_source_tokens": sizes["within_512_source_tokens"],
        "nonoverlapping": sizes["nonoverlapping"],
        "potentially_usable_whole_rows": sizes["potentially_usable_whole_rows"],
        "source_label_counts": dict(sorted(observations.items())),
        "candidate_target_label_counts": dict(sorted(mapped.items())),
        "unmapped_label_counts": {label: count for label, count in sorted(observations.items()) if label not in label_map},
        "malformed_rows": dict(errors),
    }
