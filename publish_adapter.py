"""Prepare a public model card and the verified PEFT adapter; publish only if explicitly selected."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from evaluate_system import prepare_trained_archive, digest_file, write_json


def percent(value):
    return f"{100 * value:.2f}%" if isinstance(value, (float, int)) else "Not measured"


def prepare_publication(training_zip, destination):
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Use an empty adapter-publication directory")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        report, adapter, _ = prepare_trained_archive(training_zip, temporary)
        for file in adapter.iterdir():
            if file.is_file() and file.name != "README.md":
                shutil.copy2(file, destination / file.name)
    config = json.loads((destination / "adapter_config.json").read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = report["config"]["base_model"]
    config["revision"] = report["config"]["base_revision"]
    write_json(destination / "adapter_config.json", config)
    measurement = report.get("extraction_comparison", {})
    rows = []
    if measurement.get("status") == "COMPLETED":
        for key, label in (("A_base", "Base"), ("B_adapted", "Adapted")):
            item = measurement[key]
            rows.append(f"| {label} | {item['cases']} | {item['turns']} | {percent(item['micro']['precision'])} | {percent(item['micro']['recall'])} | {percent(item['micro']['f1'])} | {percent(item['macro_f1'])} |")
    metrics = ("| Extractor | Cases | Turns | Precision | Recall | Micro F1 | Macro F1 |\n"
               "|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows)) if rows else (
               "Paired extractor evaluation is not yet complete in the supplied training evidence.")
    cfg = report["config"]
    card = f"""---
license: apache-2.0
base_model: {cfg['base_model']}
language:
- en
- ar
pipeline_tag: text-generation
tags:
- peft
- lora
- pii-detection
- customer-support
- privacy
---

# Bilingual customer-support PII extractor

A PEFT adapter for literal Arabic, English, and mixed-language extraction of PERSON, EMAIL, PHONE, ADDRESS, CASE_REF and FINANCIAL_ID mentions. The model returns JSON type/text/occurrence objects. It is one component of a local fictional retailer support gateway, not a standalone anonymization service.

## Training

- Base: {cfg['base_model']} at revision `{cfg['base_revision']}`.
- Verified pre-training benchmark: [frozen GitHub commit](https://github.com/F1k80/NLP_Project/commit/33024cc22163da82ff46c7d0c9544bbb344e81a4).
- Configuration: {cfg['quantization']} QLoRA, rank {cfg['rank']}, alpha {cfg['alpha']}, {cfg['epochs']} epoch, sequence budget {cfg['sequence_length']}.
- Actual optimizer steps: {report['training_steps']}; actual trainable parameters: {cfg['trainable_parameters']}.
- Data sources: filtered English Gretel synthetic PII finance windows, Arabic Sitr windows and fictional team-domain template messages. See the repository dataset card and measured data-preparation evidence.

## Measured extraction results

{metrics}

These extractor results do not establish complete workflow correctness or a privacy guarantee. The project uses a rule-based detector, local slot interpretation, case-scoped mappings, and response validation. Full-system drafting results and human utility review are independently assessed.

## Loading

Load the pinned base weights with Transformers and then the adapter with PEFT. Use the versioned extraction prompt and exact source-offset validation in [the project repository](https://github.com/F1k80/NLP_Project). Use only fictional or properly authorized data.

## Limitations

Unseen identifiers, Arabic spelling variants, unsupported sensitive categories and incorrect local state interpretation can cause failures. The model is experimental and requires validation and human oversight. The benchmark was primary-reviewed before training, with the independent second review still pending at that freeze. No real customer data are included in this public package.
"""
    (destination / "README.md").write_text(card, encoding="utf-8")
    write_json(destination / "training_evidence.json", {
        "benchmark_commit": "33024cc22163da82ff46c7d0c9544bbb344e81a4",
        "adapter_sha256": digest_file(destination / "adapter_model.safetensors"),
        "config": cfg, "training_steps": report["training_steps"],
        "validation_metrics": report.get("validation_metrics", {}),
        "extraction_comparison": measurement,
    })
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-zip", required=True)
    parser.add_argument("--output", default="adapter_publication")
    parser.add_argument("--publish", action="store_true", help="Explicitly publish the verified public adapter")
    parser.add_argument("--repo-id", help="Your Hugging Face username / model repository name")
    args = parser.parse_args()
    destination = prepare_publication(args.training_zip, args.output)
    print("Public adapter package prepared:", destination)
    if args.publish:
        if not args.repo_id or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo_id):
            raise ValueError("Use your exact Hugging Face user/model repository ID")
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise ValueError("Set a private Hugging Face write token in your environment or Kaggle secrets")
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=False)
        commit = api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=destination)
        print("Published model:", "https://huggingface.co/" + args.repo_id, "commit:", commit.oid)


if __name__ == "__main__":
    main()
