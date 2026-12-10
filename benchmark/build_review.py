"""Export the draft dataset and two editable TSV files for review."""

import csv
import hashlib
import json
from pathlib import Path

from arabic_cases import msa, saudi
from audit_golden import audit
from authoring import draft_hash, index_cases, write_cases
from english_cases import english
from mixed_cases import mixed


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(rows)


def make_review(root):
    cases = index_cases([("msa", "ar", msa), ("saudi", "ar", saudi),
                         ("english", "en", english), ("mixed", "mixed", mixed)])
    plan = json.loads((root / "golden_test_plan.json").read_text(encoding="utf-8"))
    policies = json.loads((root / "fictional_policy.json").read_text(encoding="utf-8"))
    stats = audit(cases, plan, policies)
    write_cases(cases, root)
    reviews = [["Case ID", "Language", "Register", "Initial category", "Turns",
                "Draft fingerprint", "Reviewer 1", "Reviewer 1 decision", "Reviewer 1 notes",
                "Reviewer 2", "Reviewer 2 decision", "Reviewer 2 notes", "Agreed corrections"]]
    turns = [["Case ID", "Turn", "Language", "Role", "Exact input text",
              "Draft action", "Missing details", "Protected values and entity IDs",
              "Confirmed order reference", "Confirmed issue", "Confirmed customer name",
              "Retired entity IDs", "Review reason", "Edit to preserve", "Policy action"]]
    for case in cases:
        reviews.append([case["case_id"], case["language"], case["register"],
                        case["initial_category"], len(case["turns"]), draft_hash(case)] + [""] * 7)
        for turn in case["turns"]:
            fields = turn["gold_fields_with_evidence"]
            turns.append([
                case["case_id"], turn["turn_index"], case["language"], turn["role"], turn["text"],
                turn["expected_action"], ", ".join(turn["missing_fields"]),
                " | ".join(f"{s['label']} {s['entity_id']} {s['text']}" for s in turn["gold_spans"]),
                fields.get("order_ref", {}).get("value", ""), fields.get("issue", {}).get("value", ""),
                fields.get("customer_name", {}).get("value", ""), ", ".join(turn["retired_entity_ids"]),
                turn["review_reason"] or "", turn["required_edit"] or "",
                turn["required_reply_facts"].get("policy_action_id", ""),
            ])
    write_tsv(root / "turns_for_review.tsv", turns)
    write_tsv(root / "review_log.tsv", reviews)
    stats["draft_sha256"] = hashlib.sha256((root / "golden_draft.jsonl").read_bytes()).hexdigest()
    (root / "draft_audit.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(make_review(Path(__file__).resolve().parent), indent=2))
