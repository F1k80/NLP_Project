"""Measure the real Presidio/CAMeL detector on frozen input text, without Qwen."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from gateway.baselines import PresidioCamelDetector, baseline_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-sha", required=True)
    args = parser.parse_args()
    data = args.golden.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != args.expected_sha:
        raise SystemExit("The baseline input is not the reviewed golden version.")
    parsed = [json.loads(line) for line in data.splitlines() if line.strip()]
    # Gold annotations are deliberately removed before passing anything to the recognizer.
    inputs = [{"case_id": c["case_id"], "language": c["language"],
               "turns": [{"turn_index": t["turn_index"], "text": t["text"]} for t in c["turns"]]} for c in parsed]
    detector = PresidioCamelDetector()
    report = baseline_predictions(inputs, detector, digest, args.output)
    print("Condition E predictor finished:", report["cases"], "cases,", report["turns"], "turns")


if __name__ == "__main__":
    main()
