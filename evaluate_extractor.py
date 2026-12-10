"""Replicate the base and adapted extraction conditions using identical inputs."""
import json
from pathlib import Path

from gateway.contextual import LocalQwen
from gateway.extraction_eval import compare_detector, paired_cases
from prepare_training import write_json


def run_extractor_evaluation(model_directory, adapter, frozen_folder, output):
    cases = [json.loads(line) for line in (Path(frozen_folder) / "benchmark/golden_draft.jsonl").read_bytes().splitlines() if line.strip()]
    runtime = LocalQwen(model_directory, adapter)
    before = compare_detector(cases, runtime.generate, False)
    write_json(Path(output) / "extractor_base_A.json", before)
    after = compare_detector(cases, runtime.generate, True)
    write_json(Path(output) / "extractor_adapted_B.json", after)
    summary = {
        "method": "Identical pinned base weights, evaluation prompt, decoding and cases; only the adapter changes",
        "A_base": {key: value for key, value in before.items() if key != "traces"},
        "B_adapted": {key: value for key, value in after.items() if key != "traces"},
        "paired": paired_cases(before, after),
    }
    write_json(Path(output) / "extractor_comparison.json", summary)
    return summary
