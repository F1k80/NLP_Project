"""Import two real blinded reviews and compute the declared strict thread scores."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from evaluate_system import load_traces, digest_file, write_json
from gateway.system_eval import summarize

FLAGS = ("useful_output", "invented_key_fact", "wrong_restoration")


def parse_boolean(value):
    lookup = {"yes": True, "no": False, "true": True, "false": False, "1": True, "0": False}
    if not isinstance(value, str) or value.strip().casefold() not in lookup:
        raise ValueError("Each review flag must be explicitly yes or no")
    return lookup[value.strip().casefold()]


def read_review(path, required):
    reviewers, result = set(), {}
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            key = row["blind_id"].strip()
            if key in result:
                raise ValueError("Duplicate blinded review ID")
            reviewers.add(row.get("reviewer_id", "").strip().casefold())
            result[key] = {name: parse_boolean(row.get(name, "")) for name in FLAGS}
    if set(result) != set(required):
        raise ValueError(f"Each review must cover exactly the required IDs: {len(result)}/{len(required)}")
    if len(reviewers) != 1 or not next(iter(reviewers)):
        raise ValueError("Each independent review requires a non-empty reviewer ID")
    return next(iter(reviewers)), result


def agreement(first, second):
    total = len(first)
    if not total:
        return {}
    result = {}
    for flag in FLAGS:
        yes_first = sum(row[flag] for row in first.values()) / total
        yes_second = sum(row[flag] for row in second.values()) / total
        observed = sum(first[key][flag] == second[key][flag] for key in first) / total
        expected = yes_first * yes_second + (1 - yes_first) * (1 - yes_second)
        result[flag] = {"agreement": observed, "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None}
    return result


def finalize(run_dir, golden, review_one=None, review_two=None, adjudication=None):
    run_dir, golden = Path(run_dir), Path(golden)
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    if config["mode"] != "groq":
        raise ValueError("Offline fixture replays cannot become live utility results")
    if digest_file(golden) != config["golden_sha256"]:
        raise ValueError("Review must use the same frozen golden benchmark")
    cases = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    traces = load_traces(run_dir, cases)
    key = json.loads((run_dir / "review_key.json").read_text(encoding="utf-8"))
    expected = {(condition, trace["case_id"], row["turn_index"])
                for condition, condition_traces in traces.items() for trace in condition_traces
                for row in trace["turns"] if row["human_semantic_review_required"]}
    by_id = {blind: (row["condition"], row["case_id"], row["turn_index"]) for blind, row in key.items()}
    if len(set(by_id.values())) != len(by_id) or set(by_id.values()) != expected:
        raise ValueError("Review key must cover every released draft exactly once")
    if key:
        if not review_one or not review_two:
            raise ValueError("Two actual independent reviews are required")
        r1, first = read_review(review_one, key)
        r2, second = read_review(review_two, key)
        if r1 == r2:
            raise ValueError("Reviewers must be distinct")
        disagreements = {blind for blind in key if first[blind] != second[blind]}
        evidence = {"drafts": len(key), "independent_reviews": 2, "agreement": agreement(first, second),
                    "disputed_drafts": len(disagreements), "resolved_drafts": 0}
        agreed = {blind: first[blind] for blind in key if blind not in disagreements}
        if disagreements:
            if adjudication is None:
                write_json(run_dir / "pending_draft_adjudication.json", sorted(disagreements))
                write_json(run_dir / "draft_review_evidence.json", {**evidence, "status": "ADJUDICATION_PENDING"})
                raise ValueError(f"{len(disagreements)} disagreements require genuine adjudication")
            _, resolved = read_review(adjudication, disagreements)
            agreed.update(resolved)
            evidence["resolved_drafts"] = len(resolved)
        # Reviewer names and free-text comments are not exported to public metrics.
        evidence["status"] = "TWO_REVIEWERS_ADJUDICATED"
    else:
        agreed = {}
        evidence = {"drafts": 0, "independent_reviews": 0, "status": "NO_RELEASED_DRAFTS_TO_REVIEW"}
    results = summarize(traces, "groq", judgements={by_id[blind]: row for blind, row in agreed.items()})
    results["total_expected_cases_per_condition"] = len(cases)
    results["completed_cases"] = {condition: len(rows) for condition, rows in traces.items() if rows}
    results["review_evidence"] = evidence
    write_json(run_dir / "draft_review_evidence.json", evidence)
    write_json(run_dir / "final_reviewed_scores.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--golden", required=True)
    parser.add_argument("--review-one")
    parser.add_argument("--review-two")
    parser.add_argument("--adjudication")
    args = parser.parse_args()
    result = finalize(args.run_dir, args.golden, args.review_one, args.review_two, args.adjudication)
    print("Completed human-reviewed scores for:", result["completed_cases"])
