"""Check the benchmark and match approvals to the exact reviewed annotations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from audit_golden import audit
from authoring import draft_hash


ARTIFACTS = ("golden_draft.jsonl", "golden_test_plan.json", "fictional_policy.json", "review_log.tsv")
REVIEW_COLUMNS = {
    "Case ID", "Draft fingerprint", "Reviewer 1", "Reviewer 1 decision",
    "Reviewer 2", "Reviewer 2 decision", "Agreed corrections",
}


def approval_status(cases, review_file, minimum_reviewers=2):
    if minimum_reviewers not in (1, 2):
        raise ValueError("The review protocol must require one or two team reviewers")
    with review_file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not REVIEW_COLUMNS <= set(reader.fieldnames or ()):
            raise ValueError("The review log does not contain the required columns")
        rows = {}
        for row in reader:
            case_id = row["Case ID"]
            if None in row or any(row[column] is None for column in REVIEW_COLUMNS):
                raise ValueError("The review log has a malformed row")
            if case_id in rows:
                raise ValueError(f"Duplicate review row for {case_id}")
            rows[case_id] = row
    if rows.keys() != {case["case_id"] for case in cases}:
        raise ValueError("The review log and benchmark must contain the same case IDs")
    accepted = 0
    pending = {}
    for case in cases:
        case_id = case["case_id"]
        row = rows[case_id]
        names = [row[f"Reviewer {n}"].strip().casefold() for n in (1, 2)]
        decisions = [row[f"Reviewer {n} decision"].strip().casefold() for n in (1, 2)]
        if row["Draft fingerprint"].strip() != draft_hash(case):
            pending[case_id] = "The text or labels changed after this fingerprint was recorded"
        elif "revise" in decisions or row["Agreed corrections"].strip():
            pending[case_id] = "Reconcile edits and review the revised annotation"
        elif not names[0] or decisions[0] != "accept":
            pending[case_id] = "Awaiting the primary reviewer's accept decision"
        elif minimum_reviewers == 2 and (not names[1] or names[0] == names[1] or decisions[1] != "accept"):
            pending[case_id] = "Awaiting the independent second reviewer's accept decision"
        else:
            accepted += 1
    return accepted, pending


def artifact_names(directory):
    return ARTIFACTS + tuple(name for name in ("review_protocol.json", "review_revisions.json") if (directory / name).is_file())


def check_commit(directory, revision):
    def git(*arguments):
        result = subprocess.run(
            ["git", "-C", str(directory), *arguments], capture_output=True, check=False
        )
        if result.returncode:
            raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
        return result.stdout

    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    prefix = git("rev-parse", "--show-prefix").decode().rstrip("\n")
    for name in artifact_names(directory):
        if git("show", f"{commit}:{prefix}{name}") != (directory / name).read_bytes():
            raise ValueError(f"Review artifact differs from the selected commit: {name}")
    return commit


def load_review(directory):
    cases = [
        json.loads(line)
        for line in (directory / "golden_draft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    plan = json.loads((directory / "golden_test_plan.json").read_text(encoding="utf-8"))
    policy = json.loads((directory / "fictional_policy.json").read_text(encoding="utf-8"))
    report = audit(cases, plan, policy)
    protocol_file = directory / "review_protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8")) if protocol_file.is_file() else {}
    minimum = protocol.get("minimum_reviewers_before_training", 2)
    accepted, pending = approval_status(cases, directory / "review_log.tsv", minimum)
    report["minimum_reviewers_before_training"] = minimum
    report["planned_team_reviewers"] = protocol.get("planned_team_reviewers", 2)
    report["second_review_status"] = protocol.get("second_review_status", "PENDING")
    return report, accepted, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true", help="Exit unsuccessfully while reviews are pending")
    parser.add_argument("--commit", help="Confirm the accepted annotations match a Git commit")
    parser.add_argument("--show-pending", action="store_true", help="List pending case IDs and the reasons")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    report, accepted, pending = load_review(directory)
    receipt = {
        "status": "HUMAN_REVIEW_PENDING" if pending else "ANNOTATIONS_ACCEPTED",
        "cases": report["cases"],
        "input_turns": report["input_turns"],
        "accepted_cases": accepted,
        "pending_cases": len(pending),
        "minimum_reviewers_before_training": report["minimum_reviewers_before_training"],
        "planned_team_reviewers": report["planned_team_reviewers"],
        "second_review_status": report["second_review_status"],
        "sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in artifact_names(directory)},
    }
    if args.show_pending:
        receipt["pending"] = pending
    if args.commit and not pending:
        receipt["annotation_commit"] = check_commit(directory, args.commit)
    print(json.dumps(receipt, indent=2))
    return 1 if pending and (args.require_complete or args.commit) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(str(exc))
