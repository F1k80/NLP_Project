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
        allowed = {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json",
                   "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "chat_template.jinja", "vocab.json", "merges.txt"}
        for file in adapter.iterdir():
            if file.is_file() and file.name in allowed:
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
    language_rows = []
    if measurement.get("status") == "COMPLETED":
        for key, name in (("ar", "Arabic"), ("en", "English"), ("mixed", "Mixed-language")):
            a, b = (measurement[c]["by_language"][key] for c in ("A_base", "B_adapted"))
            language_rows.append(f"| {name} | {percent(a['f1'])} | {percent(b['f1'])} | {percent(b['recall'])} |")
    lang_metrics = ("| Language | Base micro F1 | Adapted micro F1 | Adapted recall |\n"
                    "|---|---:|---:|---:|\n" + "\n".join(language_rows)) if language_rows else "Not measured."
    full_case_comparison = "Not measured."
    if measurement.get("status") == "COMPLETED":
        a, b = measurement["A_base"], measurement["B_adapted"]
        paired = measurement["paired"]
        lo, hi = paired["case_bootstrap_95_interval"]
        full_case_comparison = (
            f"Exact per-turn extraction: {a['exact_turns']}/{a['turns']} before adaptation, "
            f"{b['exact_turns']}/{b['turns']} after adaptation. Strict all-turn extraction: "
            f"{a['strict_extraction_passes']}/{a['cases']} and {b['strict_extraction_passes']}/{b['cases']} cases. "
            f"Paired change: {100 * paired['paired_difference']:+.1f} percentage points "
            f"(case-bootstrap 95% interval: {100 * lo:+.1f} to {100 * hi:+.1f} points)."
        )
    corpus = report.get("corpus", {})
    train_loss = report.get("train_metrics", {}).get("train_loss")
    val_loss = report.get("validation_metrics", {}).get("eval_loss")
    loss_text = (f"Training loss {train_loss:.5f}; validation loss {val_loss:.5f}." if
                 isinstance(train_loss, (int, float)) and isinstance(val_loss, (int, float)) else
                 "Loss not available in the supplied report.")
    card = f"""---
license: apache-2.0
base_model: {cfg['base_model']}
library_name: peft
datasets:
- gretelai/synthetic_pii_finance_multilingual
- mabahboh/sitr-arabic-pii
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
- Actual optimizer steps: {report['training_steps']}; actual trainable parameters: {cfg['trainable_parameters']:,}.
- Corpus: {corpus.get('training_items', 'not reported')} training items ({corpus.get('training_views', 'not reported')} prompt views) and {corpus.get('development_items', 'not reported')} development items. {loss_text}
- Data sources: filtered English [Gretel synthetic PII finance windows](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual), Arabic [Sitr windows](https://huggingface.co/datasets/mabahboh/sitr-arabic-pii) and fictional team-domain template messages. See the [dataset card](https://github.com/F1k80/NLP_Project/blob/main/DATA_CARD.md) for the pinned source revisions, annotation scope and separation methodology.

## Measured extraction results

{metrics}

### Language breakdown

{lang_metrics}

{full_case_comparison}

The metric is literal typed, exact-span matching on the frozen 100-case, 180-input-turn benchmark. A case passes strict extraction only when every turn is valid and its predictions exactly match its expected spans. The same pinned base, prompt, constrained decoding and cases were used in A/B; only adapter activation differed. These extractor results do not establish complete workflow correctness or a privacy guarantee. The project uses a rule-based detector, local slot interpretation, case-scoped mappings, and response validation. Full-system drafting results and human utility review are independently assessed.

## Loading

Load the pinned base weights with Transformers and then the adapter with PEFT. Use the versioned extraction prompt and exact source-offset validation in [the project repository](https://github.com/F1k80/NLP_Project). Use only fictional or properly authorized data.

## Limitations

Unseen identifiers, Arabic spelling variants, unsupported sensitive categories and incorrect local state interpretation can cause failures. The measured Arabic extraction recall is a substantial limitation; this adapter must not be used alone to approve real-world disclosure. The model is experimental and requires validation and human oversight. The benchmark was primary-reviewed before the freeze; a second team member subsequently reviewed the original cases in a shared consensus process (89 unchanged cases and 11 adjudicated corrections). This was not blinded independent agreement. See the [review receipt](https://github.com/F1k80/NLP_Project/blob/main/verification/second_review_status.json).

The release includes only the adapter, its tokenizer/configuration, and aggregate measured evidence. Raw training/test texts, model predictions, pickle objects, secrets and private reviewer records are not included. Weight memorization has not been evaluated; testing with real personal information is out of scope.
"""
    (destination / "README.md").write_text(card, encoding="utf-8")
    write_json(destination / "training_evidence.json", {
        "benchmark_commit": "33024cc22163da82ff46c7d0c9544bbb344e81a4",
        "adapter_sha256": digest_file(destination / "adapter_model.safetensors"),
        "config": cfg, "training_steps": report["training_steps"],
        "corpus": report.get("corpus", {}), "corpus_sha256": report.get("data_hash"),
        "runtime_probe": report.get("runtime_probe", {}),
        "train_metrics": report.get("train_metrics", {}),
        "validation_metrics": report.get("validation_metrics", {}),
        "peak_allocated_gib": report.get("peak_allocated_gib"),
        "extraction_comparison": measurement,
    })
    license_file = Path(__file__).resolve().parent / "MODEL_LICENSE.txt"
    shutil.copyfile(license_file, destination / "LICENSE")
    (destination / "NOTICE.md").write_text(
        "# Source attribution\n\n"
        f"The referenced base model is {cfg['base_model']} (revision `{cfg['base_revision']}`). "
        "Its distributed tokenizer and model are made available by Qwen under Apache License 2.0. "
        "The local trained PEFT adapter was created for the bilingual customer-support privacy gateway course project. "
        "No original base weight files are redistributed in this package.\n\n"
        "Training sources include the Apache-2.0 licensed Gretel synthetic PII finance multilingual dataset "
        "(revision `7b844d16738527a04264f50214cb426a4cea0897`) and Sitr Arabic PII dataset "
        "(revision `9635384c7e241c57258ac8db73120deba3f34223`), alongside fictional project templates. "
        "No raw dataset is distributed here. See the source dataset cards and the project DATA_CARD.md.\n",
        encoding="utf-8")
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
