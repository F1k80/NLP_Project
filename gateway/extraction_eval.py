"""Typed exact-span and paired case evaluation on an already frozen benchmark."""

from collections import Counter
import json
import random

from .contextual import EXTRACTION_PROMPT, parse_mentions
from .core import LABELS, Span, ValidationError


def measure(counts):
    tp, fp, fn = (counts.get(key, 0) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def compare_detector(cases, generate, use_adapter):
    counts = Counter()
    by_label = {label: Counter() for label in sorted(LABELS)}
    by_language = {language: Counter() for language in ("ar", "en", "mixed")}
    traces = []
    for case in cases:
        turns = []
        for turn in case["turns"]:
            text = turn["text"]
            expected = {Span(item["start"], item["end"], item["label"], item["text"])
                        for item in turn["gold_spans"]}
            valid, raw, reason = True, None, None
            try:
                raw = generate(EXTRACTION_PROMPT, {"text": text}, extraction=True, use_adapter=use_adapter)
                predictions = set(parse_mentions(text, raw, normalize_digits=True))
            except ValidationError as exc:
                valid, predictions, reason = False, set(), str(exc)
            correct, extra, missed = expected & predictions, predictions - expected, expected - predictions
            exact = valid and expected == predictions
            for key, spans in (("tp", correct), ("fp", extra), ("fn", missed)):
                counts[key] += len(spans)
                by_language[case["language"]][key] += len(spans)
                for span in spans:
                    by_label[span.label][key] += 1

            def serial(spans):
                return [
                    {"start": s.start, "end": s.end, "label": s.label, "text": s.text}
                    for s in sorted(spans, key=lambda item: (item.start, item.end, item.label))
                ]

            turns.append({
                "turn_index": turn["turn_index"], "valid": valid, "exact": exact,
                "predictions": serial(predictions), "false_positives": serial(extra),
                "false_negatives": serial(missed), "raw": raw, "reason": reason,
            })
        traces.append({"case_id": case["case_id"], "language": case["language"], "turns": turns,
                       "strict_extraction_pass": all(t["exact"] for t in turns)})
    turns = [t for case in traces for t in case["turns"]]
    label_metrics = {label: measure(data) for label, data in by_label.items()}
    f1_values = [item["f1"] for item in label_metrics.values() if item["f1"] is not None]
    return {
        "cases": len(traces), "turns": len(turns),
        "valid_outputs": sum(t["valid"] for t in turns),
        "exact_turns": sum(t["exact"] for t in turns),
        "strict_extraction_passes": sum(c["strict_extraction_pass"] for c in traces),
        "micro": measure(counts), "macro_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "by_label": label_metrics, "by_language": {lang: measure(data) for lang,data in by_language.items()},
        "traces": traces,
    }


def paired_cases(before, after, repetitions=2000, seed=20261210):
    base = {c["case_id"]: int(c["strict_extraction_pass"]) for c in before["traces"]}
    tuned = {c["case_id"]: int(c["strict_extraction_pass"]) for c in after["traces"]}
    if set(base) != set(tuned) or not base:
        raise ValueError("Paired predictions must contain the same complete case IDs")
    differences = [tuned[key] - base[key] for key in sorted(base)]
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(repetitions))
    return {
        "cases": n, "wrong_to_right": differences.count(1), "right_to_wrong": differences.count(-1),
        "paired_difference": sum(differences) / n,
        "case_bootstrap_95_interval": [samples[int(repetitions * .025)], samples[int(repetitions * .975) - 1]],
        "bootstrap_draws": repetitions, "seed": seed,
    }
