"""Validate post-freeze reconfirmation of only the eleven revised cases.

The frozen benchmark, original review log, policy and scoring files are never
rewritten. A received workbook is checked against exact current fingerprints.
"""

import argparse
import hashlib
import json
from pathlib import Path

from authoring import draft_hash
from import_reviews import read_workbook

ROOT = Path(__file__).resolve().parent
FORMAT = "nlp_gateway_post_freeze_reconfirmation_v1"
FROZEN_COMMIT = "33024cc22163da82ff46c7d0c9544bbb344e81a4"


def review_fields(case):
    thread, spans, states = [], [], []
    for turn in case["turns"]:
        index = turn["turn_index"]
        thread.append(f"T{index} / {turn['role']}\n{turn['text']}")
        entities = "\n".join(
            f"{s['label']} [{s['entity_id']}]  {s['text']}" for s in turn["gold_spans"]
        ) or "None"
        spans.append(f"T{index}\n{entities}")
        facts = "\n".join(
            f"{field}: {data['value']} (T{data['source_turn']})"
            for field, data in turn["gold_fields_with_evidence"].items()
        ) or "No confirmed facts"
        rows = [turn["expected_action"], facts]
        for label, field in (("Ask", "missing_fields"), ("Restore", "active_restoration_entity_ids"),
                             ("Retired", "retired_entity_ids")):
            if turn[field]:
                rows.append(label + ": " + ", ".join(turn[field]))
        if turn["review_reason"]:
            rows.append("Review: " + turn["review_reason"])
        if turn["required_edit"]:
            rows.append("Edit: " + turn["required_edit"])
        states.append(f"T{index}\n" + "\n".join(rows))
    return {
        "case_id": case["case_id"], "language": case["language"] + "\n" + case["register"],
        "ticket_thread": "\n\n".join(thread), "expected_spans": "\n\n".join(spans),
        "expected_state": "\n\n".join(states), "fingerprint": draft_hash(case),
    }


def reconfirmation_packet(directory=ROOT):
    directory = Path(directory)
    raw = (directory / "golden_draft.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    revision = json.loads((directory / "review_revisions.json").read_text(encoding="utf-8"))
    if digest != revision["corrected_sha256"]:
        raise ValueError("Reconfirmation requires the exact frozen corrected revision")
    current = {c["case_id"]: c for c in (json.loads(line) for line in raw.splitlines() if line.strip())}
    result = []
    for entry in revision["cases"]:
        item = review_fields(current[entry["case_id"]])
        if item["fingerprint"] != entry["corrected_fingerprint"]:
            raise ValueError("Revised case fingerprint does not match: " + item["case_id"])
        item["changes"] = entry["applied_changes"]
        result.append(item)
    if len(result) != 11 or len({r["case_id"] for r in result}) != 11:
        raise ValueError("Expected exactly the eleven declared corrected cases")
    return {"format": FORMAT, "dataset_sha256": digest, "frozen_commit": FROZEN_COMMIT, "cases": result}


def normalize(value):
    return str(value or "").replace("\r\n", "\n")


def parse_reconfirmation(workbook, directory=ROOT):
    packet = reconfirmation_packet(directory)
    cells = read_workbook(Path(workbook))
    if (cells.get("D21", "").strip() != packet["dataset_sha256"] or
            cells.get("D22", "").strip() != FORMAT or
            cells.get("D23", "").strip() != FROZEN_COMMIT):
        raise ValueError("The review sheet is not for this frozen revision")
    reviewer = cells.get("D5", "").strip()
    if not reviewer:
        raise ValueError("The reviewer must enter their own name in D5")
    expected = {case["case_id"]: case for case in packet["cases"]}
    seen, records, missing = set(), [], []
    for row in range(9, 20):
        key = cells.get(f"B{row}", "").strip()
        if key not in expected or key in seen:
            raise ValueError("Reconfirmation case IDs are missing, duplicated or changed")
        seen.add(key)
        target = expected[key]
        for col, field in (("C", "language"), ("D", "ticket_thread"), ("E", "expected_spans"),
                           ("F", "expected_state"), ("I", "fingerprint")):
            if normalize(cells.get(f"{col}{row}")) != normalize(target[field]):
                raise ValueError(f"Source annotation changed for {key} ({field})")
        decision = cells.get(f"G{row}", "").strip().casefold()
        notes = cells.get(f"H{row}", "").strip()
        if not decision:
            missing.append(key)
            continue
        if decision not in {"accept", "revise"}:
            raise ValueError(f"Invalid decision for {key}")
        if decision == "revise" and not notes:
            raise ValueError(f"A revision of {key} requires a correction note")
        records.append({"case_id": key, "fingerprint": target["fingerprint"], "decision": decision, "notes": notes})
    return {
        "format": FORMAT, "dataset_sha256": packet["dataset_sha256"], "frozen_commit": FROZEN_COMMIT,
        "reviewer": reviewer, "records": records, "missing_cases": missing,
        "accepted": sum(r["decision"] == "accept" for r in records),
        "revision_requested": sum(r["decision"] == "revise" for r in records),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", type=Path)
    parser.add_argument("--packet", type=Path, help="Write the immutable source fields for a blank workbook")
    args = parser.parse_args()
    if args.packet:
        args.packet.write_text(json.dumps(reconfirmation_packet(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif args.workbook:
        print(json.dumps(parse_reconfirmation(args.workbook), ensure_ascii=False, indent=2))
    else:
        parser.error("Supply a completed workbook or --packet")
