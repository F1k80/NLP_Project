"""Run development replay, Kaggle inference, and forward-only QLoRA checks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from gateway.contextual import ContextualAnalyzer, LocalQwen, merge_spans, parse_mentions
from gateway.core import ValidationError
from gateway.pilot import SAMPLE_TURNS, TicketPreview, find_spans

ROOT = Path(__file__).resolve().parent
DEV_FILE = ROOT / "data" / "readiness_dev.json"
PACKAGES = (
    "transformers==4.57.1", "accelerate==1.11.0", "datasets==4.3.0",
    "peft==0.17.1", "bitsandbytes==0.50.2",
    "lm-format-enforcer==0.11.3",
)


def write_json(destination, payload):
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def score_case(case, detect):
    text = case["text"]
    expected = set(parse_mentions(text, json.dumps(case["expected_json"], ensure_ascii=False)))
    try:
        actual = set(detect(text))
    except ValidationError as exc:
        return {"id": case["id"], "valid": False, "exact": False, "review_reason": str(exc)}

    def serialize(spans):
        return [
            {"start": span.start, "end": span.end, "type": span.label, "text": span.text}
            for span in sorted(spans, key=lambda span: (span.start, span.end, span.label))
        ]

    return {
        "id": case["id"], "valid": True, "exact": actual == expected,
        "missed": serialize(expected - actual), "extra": serialize(actual - expected),
    }


def summarize_cases(rows):
    return {
        "examples": len(rows),
        "valid": sum(row["valid"] for row in rows),
        "exact": sum(row["exact"] for row in rows),
        "cases": rows,
    }


def replay(dev):
    base, hybrid = [], []
    for case in dev["cases"]:
        raw = case["observed_raw_json"]
        base.append(score_case(case, lambda text: parse_mentions(text, raw)))
        hybrid.append(score_case(
            case, lambda text: merge_spans(text, find_spans(text, ()), parse_mentions(text, raw))
        ))
    return {
        "scope": "Same six development examples, using already observed outputs",
        "base": summarize_cases(base),
        "rule_merge": summarize_cases(hybrid),
    }


def test_walkthrough(model):
    outputs = {}
    for language, turns in SAMPLE_TURNS.items():
        ticket = TicketPreview(ContextualAnalyzer(model.generate), model.token_count)
        expected = ("NEED_INFO", "READY", "READY", "READY")
        observations = []
        for (role, text), target in zip(turns, expected):
            started = perf_counter()
            preview = ticket.submit(role, text, language)
            decision = preview.decision
            payload = decision.protected_payload or {}
            observations.append({
                "expected_action": target, "observed_action": decision.action.value,
                "missing_fields": decision.missing_fields, "reason": decision.reason,
                "order_placeholder": payload.get("order_ref_token"),
                "protected_message": preview.masked_message, "local_reply": (preview.restored or {}).get("reply"),
                "seconds": round(perf_counter() - started, 3),
            })
        values = [row["order_placeholder"] for row in observations]
        final_reference = {"ar": "DEMO-٨١٧٦", "en": "DEMO-6088"}[language]
        outcomes_match = all(row["observed_action"] == row["expected_action"] for row in observations)
        stable = bool(values[1]) and values[1] == values[2]
        corrected = bool(values[3]) and values[2] != values[3]
        outputs[language] = {
            "actions_match": outcomes_match,
            "asked_for_missing_order_only": observations[0]["missing_fields"] == ("order_ref",),
            "edit_kept_order_placeholder": stable,
            "correction_replaced_order_placeholder": corrected,
            "final_reply_uses_corrected_reference": final_reference in (observations[-1]["local_reply"] or ""),
            "turns": observations,
        }
    return outputs


def check_live(dev, directory):
    import torch

    torch.cuda.reset_peak_memory_stats(0)
    model = LocalQwen(directory)
    hybrid = ContextualAnalyzer(model.generate)
    try:
        rows = []
        for case in dev["cases"]:
            started = perf_counter()
            result = score_case(case, hybrid.detect)
            result["seconds"] = round(perf_counter() - started, 3)
            rows.append(result)
        return {
            "detector": summarize_cases(rows),
            "walkthroughs": test_walkthrough(model),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
        }
    finally:
        del hybrid
        del model
        gc.collect()
        torch.cuda.empty_cache()


def check_sources(dev, directory):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from gateway.data_sources import SOURCES, audit_source

    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    summaries = {}
    for source, info in SOURCES.items():
        revision = dev["source_revisions"][source]
        try:
            rows = load_dataset(source, split="train", streaming=True, revision=revision, token=False)
            summary = audit_source(rows.shuffle(seed=20261208, buffer_size=128), info, tokenizer)
            summaries[source] = {"status": "SAMPLED" if summary["sampled"] else "EMPTY", "revision": revision, **summary}
        except Exception as exc:
            summaries[source] = {"status": "BLOCKED", "revision": revision, "error": f"{type(exc).__name__}: {exc}"[:750]}
    return summaries


def check_qlora(directory):
    import torch
    from transformers import AutoTokenizer

    from gateway.adapter import extraction_example, load_qlora

    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    torch.cuda.reset_peak_memory_stats(0)
    model = load_qlora(directory)
    try:
        text = "جاءت الرسالة من ليان فواز بخصوص الطلب DEMO-7094."
        mentions = [
            {"type": "PERSON", "text": "ليان فواز", "occurrence": 0},
            {"type": "CASE_REF", "text": "DEMO-7094", "occurrence": 0},
        ]
        batch = extraction_example(tokenizer, text, mentions)
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not trainable or any(".lora_" not in name for name in trainable):
            raise RuntimeError("Expected only LoRA adapter parameters to be trainable")
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("Expected a 4-bit base model")
        model.eval()
        with torch.no_grad():
            result = model(**{key: torch.tensor([value], device=model.device) for key, value in batch.items()})
            loss = result.loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("The adapter forward check returned a non-finite loss")
        return {
            "quantization": "NF4", "adapter_rank": 8, "adapter_alpha": 16, "optimizer_updates": 0,
            "trainable_parameters": sum(p.numel() for p in trainable.values()),
            "forward_loss_finite": True, "smoke_loss": round(loss.item(), 6),
            "masked_prompt_tokens": batch["labels"].count(-100),
            "supervised_tokens": sum(label != -100 for label in batch["labels"]),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
        }
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def install_dependencies(directory):
    versions = dict(version.split("==", 1) for version in PACKAGES)
    mismatches = []
    for name, version in versions.items():
        try:
            if name in sys.modules and importlib.metadata.version(name) != version:
                mismatches.append(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if mismatches:
        raise RuntimeError("Start a fresh notebook session for: " + ", ".join(mismatches))
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *PACKAGES],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode:
        (directory / "dependency_error.txt").write_text(completed.stderr[-10000:], encoding="utf-8")
        raise RuntimeError("Could not install the pinned preflight dependencies")
    return {name: importlib.metadata.version(name) for name in ("torch", *versions)}


def run_preflight(output_root):
    dev = json.loads(DEV_FILE.read_text(encoding="utf-8"))
    key = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    directory = Path(output_root) / ("nlp_gateway_preflight_" + key)
    directory.mkdir(parents=True)
    report = {
        "scope": "Development checks and forward-only adapter preflight",
        "model_id": dev["model_id"],
        "model_revision": dev["model_revision"],
        "previous_run_sha256": dev["readiness_sha256"],
        "training_steps": 0,
        "golden_cases_used": 0,
        "stages": {},
    }

    def stage(name, operation):
        started = perf_counter()
        try:
            value = operation()
            entry = {"status": "EXECUTED", "details": value}
        except Exception as exc:
            entry = {"status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        entry["seconds"] = round(perf_counter() - started, 2)
        report["stages"][name] = entry
        write_json(directory / "preflight_report.json", report)
        print(name, entry["status"], entry.get("error", ""), flush=True)
        return entry.get("details")

    stage("observed_output_replay", lambda: replay(dev))
    versions = stage("dependencies", lambda: install_dependencies(directory))

    if versions:
        def environment():
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable a GPU accelerator and start a fresh session")
            return {
                "gpu": torch.cuda.get_device_name(0),
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
            }

        def snapshot():
            from huggingface_hub import snapshot_download

            return snapshot_download(
                repo_id=dev["model_id"], revision=dev["model_revision"], token=False,
                allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
            )

        device = stage("device", environment)
        model_directory = stage("pinned_model", snapshot) if device else None
        if model_directory:
            stage("live_hybrid", lambda: check_live(dev, model_directory))
            stage("qlora_forward", lambda: check_qlora(model_directory))
            stage("source_label_audit", lambda: check_sources(dev, model_directory))

    report["runs_by_status"] = dict(Counter(item["status"] for item in report["stages"].values()))
    write_json(directory / "preflight_report.json", report)
    archive_path = directory.with_suffix(".zip")
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted(directory.iterdir()):
            archive.write(file, arcname=file.name)
    print("Download this ZIP:", archive_path, flush=True)
    return archive_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.replay_only:
        print(json.dumps(replay(json.loads(DEV_FILE.read_text(encoding="utf-8"))), ensure_ascii=False, indent=2))
    else:
        run_preflight(args.output)


if __name__ == "__main__":
    main()
