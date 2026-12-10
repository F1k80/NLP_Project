"""Import separately completed human review workbooks or JSON exports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from posixpath import normpath
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from authoring import draft_hash


NAMESPACE = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
ROOT = Path(__file__).resolve().parent


def read_workbook(path):
    ns = NAMESPACE
    with ZipFile(path) as bundle:
        book = ET.fromstring(bundle.read("xl/workbook.xml"))
        sheets = book.findall("x:sheets/x:sheet", ns)
        sheet = next((item for item in sheets if item.get("name") == "Review"), None)
        if sheet is None:
            raise ValueError("The Review worksheet is missing")
        rel_namespace = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        rel_id = sheet.get("{" + rel_namespace + "}id")
        relations = ET.fromstring(bundle.read("xl/_rels/workbook.xml.rels"))
        rel = next((item for item in relations if item.get("Id") == rel_id), None)
        if rel is None:
            raise ValueError("The Review worksheet relationship is missing")
        target = rel.get("Target")
        member = target.lstrip("/") if target.startswith("/") else normpath("xl/" + target)
        strings = []
        if "xl/sharedStrings.xml" in bundle.namelist():
            shared = ET.fromstring(bundle.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in si.findall(".//x:t", ns)) for si in shared.findall("x:si", ns)]
        cells = {}
        for cell in ET.fromstring(bundle.read(member)).findall(".//x:c", ns):
            if cell.find("x:f", ns) is not None:
                continue
            value = cell.find("x:v", ns)
            inline = cell.find("x:is", ns)
            content = value.text if value is not None else ""
            if cell.get("t") == "s":
                content = strings[int(content)]
            elif inline is not None:
                content = "".join(t.text or "" for t in inline.findall(".//x:t", ns))
            cells[cell.get("r")] = content or ""
    return cells


def from_workbook(path, cases, dataset_sha, previous=None):
    cells = read_workbook(path)
    actual_sha = cells.get("D110", "").strip()
    old_revision = previous if previous and actual_sha == previous["previous_sha256"] else None
    if actual_sha != dataset_sha and old_revision is None:
        raise ValueError("The review workbook's benchmark fingerprint does not match")
    old_fingerprints = {entry["case_id"]: entry["previous_fingerprint"] for entry in old_revision["cases"]} if old_revision else {}
    records = []
    by_id = {case["case_id"]: case for case in cases}
    seen = set()
    for row in range(9, 109):
        case_id = cells.get(f"B{row}", "")
        if case_id not in by_id or case_id in seen:
            raise ValueError("The case IDs changed in the review workbook")
        seen.add(case_id)
        case = by_id[case_id]
        expected_thread = "\n\n".join(f"T{t['turn_index']} / {t['role']}\n{t['text']}" for t in case["turns"])
        if cells.get(f"D{row}", "").replace("\r\n", "\n") != expected_thread:
            raise ValueError(f"Ticket text changed in the workbook: {case_id}")
        protected = []
        states = []
        for turn in case["turns"]:
            entities = "\n".join(f"{s['label']} [{s['entity_id']}]  {s['text']}" for s in turn["gold_spans"]) or "None"
            protected.append(f"T{turn['turn_index']}\n{entities}")
            facts = "\n".join(
                f"{field}: {data['value']} (T{data['source_turn']})"
                for field, data in turn["gold_fields_with_evidence"].items()
            ) or "No confirmed facts"
            state = [turn["expected_action"], facts]
            for label, field in (("Ask", "missing_fields"), ("Restore", "active_restoration_entity_ids"),
                                 ("Retired", "retired_entity_ids")):
                if turn[field]:
                    state.append(label + ": " + ", ".join(turn[field]))
            if turn["review_reason"]:
                state.append("Review: " + turn["review_reason"])
            if turn["required_edit"]:
                state.append("Edit: " + turn["required_edit"])
            states.append("T" + str(turn["turn_index"]) + "\n" + "\n".join(state))
        if cells.get(f"E{row}", "").replace("\r\n", "\n") != "\n\n".join(protected) or (
            case_id not in old_fingerprints and cells.get(f"F{row}", "").replace("\r\n", "\n") != "\n\n".join(states)
        ):
            raise ValueError(f"Expected annotations changed in the workbook: {case_id}")
        decision = cells.get(f"G{row}", "").strip().casefold()
        if decision:
            records.append({
                "case_id": case_id, "fingerprint": old_fingerprints.get(case_id, draft_hash(case)), "decision": decision,
                "notes": cells.get(f"H{row}", "").strip(),
            })
    return {
        "format": "nlp_gateway_golden_review_v1", "dataset_sha256": actual_sha,
        "reviewer": cells.get("D5", "").strip(), "records": records,
    }


def import_review(path, cases, dataset_sha, previous=None):
    result = (from_workbook(path, cases, dataset_sha, previous) if path.suffix.casefold() == ".xlsx"
              else json.loads(path.read_text(encoding="utf-8")))
    old_revision = previous if previous and result.get("dataset_sha256") == previous["previous_sha256"] else None
    if result.get("format") != "nlp_gateway_golden_review_v1" or (result.get("dataset_sha256") != dataset_sha and old_revision is None):
        raise ValueError("Review is for a different benchmark")
    name = result.get("reviewer", "").strip()
    if not name:
        raise ValueError("Reviewer name is missing")
    fingerprints = {case["case_id"]: draft_hash(case) for case in cases}
    old_fingerprints = {entry["case_id"]: entry["previous_fingerprint"] for entry in old_revision["cases"]} if old_revision else {}
    records, stale, seen = {}, [], set()
    for row in result["records"]:
        case_id = row["case_id"]
        if case_id in seen:
            raise ValueError("Duplicate case in review: " + case_id)
        seen.add(case_id)
        if case_id in old_fingerprints and row.get("fingerprint") == old_fingerprints[case_id]:
            stale.append(case_id)
            continue
        if fingerprints.get(case_id) != row.get("fingerprint"):
            raise ValueError("Duplicate or changed case in review: " + case_id)
        if row.get("decision") not in {"accept", "revise"} or not isinstance(row.get("notes"), str):
            raise ValueError("Invalid decision in review: " + case_id)
        if row["decision"] == "revise" and not row["notes"].strip():
            raise ValueError("A revision requires a correction note: " + case_id)
        records[case_id] = row
    return name, records, stale


def merge_exports(directory, files):
    dataset = (directory / "golden_draft.jsonl").read_bytes()
    cases = [json.loads(line) for line in dataset.splitlines() if line.strip()]
    fingerprint = hashlib.sha256(dataset).hexdigest()
    revision_file = directory / "review_revisions.json"
    previous = json.loads(revision_file.read_text(encoding="utf-8")) if revision_file.is_file() else None
    reviewers = [import_review(file, cases, fingerprint, previous) for file in files]
    if len({name.casefold() for name, _, _ in reviewers}) != len(reviewers):
        raise ValueError("Use two separate reviewer names")
    path = directory / "review_log.tsv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        headers = reader.fieldnames
        rows = list(reader)
    existing = [{row[f"Reviewer {n}"].strip().casefold() for row in rows if row[f"Reviewer {n}"].strip()} for n in (1, 2)]
    columns = []
    for name, _, _ in reviewers:
        slot = next((i for i, names in enumerate(existing, 1) if name.casefold() in names), None)
        if slot is None:
            slot = next((i for i, names in enumerate(existing, 1) if not names and i not in columns), None)
        if slot is None or slot in columns:
            raise ValueError("The submitted reviewer names do not match the available review columns")
        columns.append(slot)
    for n, (name, records, stale) in zip(columns, reviewers):
        for row in rows:
            case_id = row["Case ID"]
            if case_id not in records:
                continue
            if row["Draft fingerprint"] != records[case_id]["fingerprint"]:
                raise ValueError("The current review log fingerprint is out of date")
            row[f"Reviewer {n}"] = name
            row[f"Reviewer {n} decision"] = records[case_id]["decision"]
            row[f"Reviewer {n} notes"] = records[case_id]["notes"]
    temporary = path.with_suffix(".new")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return {"submitted": {name: len(records) for name, records, _ in reviewers},
            "updated_review_needed": {name: stale for name, _, stale in reviewers if stale},
            "both_accepted": sum(row["Reviewer 1 decision"] == row["Reviewer 2 decision"] == "accept" for row in rows),
            "revision_requested": sum("revise" in (row["Reviewer 1 decision"], row["Reviewer 2 decision"]) for row in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.reviews) > 2:
        parser.error("Supply one or two separate reviewer exports")
    print(json.dumps(merge_exports(ROOT, args.reviews), ensure_ascii=False, indent=2))
