"""Prepare the independent extraction corpus and export its audit evidence."""

from datetime import datetime, timezone
import csv
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from gateway.training_data import (
    PUBLIC_DEV, PUBLIC_TRAIN, SEED, collect_public, encode_views, normalized,
    review_sample, summarize, synthetic_items,
)
from gateway.contextual import parse_mentions


ROOT = Path(__file__).resolve().parent
DEV_RECORD = ROOT / "data/readiness_dev.json"
DATA_PACKAGES = ("transformers==4.57.1", "datasets==4.3.0", "accelerate==1.11.0")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def package_folder(folder):
    result = folder.with_suffix(".zip")
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    return result


def tokenized_rows(rows, tokenizer):
    for row in rows:
        if len(tokenizer.encode(row["text"], add_special_tokens=False)) > 512:
            raise ValueError("Source token budget exceeded: " + row["id"])
        parse_mentions(row["text"], json.dumps(row["mentions"], ensure_ascii=False))
        encode_views(tokenizer, row["text"], row["mentions"])


def write_corpus(folder, rows, source_reports, dev):
    # IDs and normalized inputs must remain unique across the two partitions.
    if len({row["id"] for row in rows}) != len(rows) or len({normalized(row["text"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate IDs or normalized texts in the prepared corpus")
    groups = {split: {row["template_family"] for row in rows if row["split"] == split}
              for split in ("train", "dev")}
    if groups["train"] & groups["dev"]:
        raise ValueError("Template family crossed the training/development boundary")
    with (folder / "training_items.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    sample = review_sample(rows)
    with (folder / "training_audit.tsv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["ID", "Language", "Source", "Split", "Text", "Expected entities", "Reviewer", "Decision", "Notes"])
        for row in sample:
            writer.writerow([row["id"], row["language"], row["source"], row["split"],
                             row["text"], json.dumps(row["mentions"], ensure_ascii=False), "", "", ""])
    summary = summarize(rows)
    summary["source_audits"] = source_reports
    summary["source_revisions"] = dev["source_revisions"]
    summary["model_revision"] = dev["model_revision"]
    summary["selection_seed"] = SEED
    summary["review_sample_items"] = len(sample)
    summary["training_steps"] = 0
    summary["golden_test_used"] = False
    requested = [r["counts"].get("train", 0) == PUBLIC_TRAIN and r["counts"].get("dev", 0) == PUBLIC_DEV
                 for r in source_reports]
    summary["status"] = "PREPARED" if len(requested) == 2 and all(requested) else "INCOMPLETE_SOURCE_QUOTAS"
    return summary


def prepare(output_root, install=True):
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    folder = Path(output_root) / ("nlp_gateway_training_data_" + tag)
    folder.mkdir(parents=True)
    dev = json.loads(DEV_RECORD.read_text(encoding="utf-8"))
    report = {"status": "STARTED", "training_steps": 0, "golden_test_used": False}
    try:
        if install:
            result = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *DATA_PACKAGES],
                                    capture_output=True, text=True)
            if result.returncode:
                (folder / "dependency_error.txt").write_text(result.stderr[-10000:], encoding="utf-8")
                raise RuntimeError("Pinned package installation failed")
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            dev["model_id"], revision=dev["model_revision"], trust_remote_code=False, token=False,
        )
        rows = synthetic_items()
        seen_text = {normalized(row["text"]) for row in rows}
        from gateway.training_data import digest
        text_hashes = {digest(text) for text in seen_text}
        group_hashes, source_reports = set(), []
        for source, revision in dev["source_revisions"].items():
            stream = load_dataset(source, split="train", streaming=True, revision=revision, token=False)
            items, counts = collect_public(stream.shuffle(seed=SEED, buffer_size=512), source, tokenizer,
                                           revision, text_hashes, group_hashes)
            rows.extend(items)
            source_reports.append(counts)
            print(source, counts, flush=True)
        tokenized_rows(rows, tokenizer)
        report = write_corpus(folder, rows, source_reports, dev)
        report["packages"] = {name: importlib.metadata.version(name)
                              for name in ("datasets", "transformers", "tokenizers")}
    except Exception as exc:
        report.update(status="BLOCKED", error=f"{type(exc).__name__}: {exc}"[:1000])
    write_json(folder / "data_report.json", report)
    result_path = package_folder(folder)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print("Download", result_path, flush=True)
    return result_path


if __name__ == "__main__":
    prepare(ROOT / "runs")
