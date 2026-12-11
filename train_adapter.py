"""Train an NF4 adapter only after verification of the reviewed GitHub benchmark."""

from datetime import datetime, timezone
import gc
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

from gateway.adapter import load_qlora
from gateway.freeze import verify_remote
from gateway.pilot import SAMPLE_TURNS
from gateway.separation import separate
from gateway.training_data import SEED, encode_views, normalized, summarize
from prepare_training import DEV_RECORD, write_json


TRAIN_PACKAGES = (
    "transformers==4.57.1", "accelerate==1.11.0", "datasets==4.3.0",
    "peft==0.17.1", "bitsandbytes==0.50.2", "lm-format-enforcer==0.11.3",
)


def load_prepared(package):
    with ZipFile(package) as archive:
        report = json.loads(archive.read("data_report.json"))
        if report.get("status") not in {"PREPARED", "INCOMPLETE_SOURCE_QUOTAS"}:
            raise ValueError("Use the generated training-data ZIP with its completed data report")
        data = archive.read("training_items.jsonl")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = {row["id"] for row in rows}
    texts = {normalized(row["text"]) for row in rows}
    if len(ids) != len(rows) or len(texts) != len(rows):
        raise ValueError("Duplicate source items")
    if not all(row["split"] in {"train", "dev"} for row in rows):
        raise ValueError("Invalid split")
    groups = {split: {row["source_family"] for row in rows if row["split"] == split} for split in ("train", "dev")}
    if groups["train"] & groups["dev"]:
        raise ValueError("Source families overlap")
    if summarize(rows)["unique_items"] != report["unique_items"]:
        raise ValueError("Corpus and report disagree")
    return rows, report, sha256(data).hexdigest()


def install_dependencies(folder):
    for requirement in TRAIN_PACKAGES:
        name, expected = requirement.split("==")
        if name in sys.modules and importlib.metadata.version(name) != expected:
            raise RuntimeError("Restart the notebook before training with the pinned packages")
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", *TRAIN_PACKAGES],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode:
        (folder / "dependency_error.txt").write_text(completed.stderr[-10000:], encoding="utf-8")
        raise RuntimeError("Training package installation failed")


def probe_quantization_runtime(folder):
    """Fail early with actual import and NF4 CUDA-kernel evidence (no optimizer)."""
    probe = {"status": "STARTED", "optimizer_updates": 0}
    try:
        versions = {req.split("==", 1)[0]: importlib.metadata.version(req.split("==", 1)[0])
                    for req in TRAIN_PACKAGES}
        probe["packages"] = versions
        expected = dict(req.split("==", 1) for req in TRAIN_PACKAGES)
        if versions != expected:
            raise RuntimeError("Training worker requires the exact pinned dependency versions")
        import torch
        from transformers.utils import is_bitsandbytes_available
        probe["torch"] = torch.__version__
        probe["cuda_version"] = torch.version.cuda
        probe["transformers_bnb_available"] = bool(is_bitsandbytes_available(check_library_only=True))
        if not probe["transformers_bnb_available"]:
            raise RuntimeError("Transformers could not see bitsandbytes on import; run launch_training.py in a fresh process")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Use a Kaggle GPU session with CUDA_VISIBLE_DEVICES=0")
        probe["device"] = torch.cuda.get_device_name(0)
        import bitsandbytes as bnb
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        # Verify the CUDA NF4 path and its input gradients, using a tiny synthetic
        # layer, not training/dev/golden examples. No optimizer step is performed.
        layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=dtype,
                                  compress_statistics=True, quant_type="nf4").to("cuda:0")
        layer.requires_grad_(False)
        inputs = torch.ones((2, 64), dtype=dtype, device="cuda:0", requires_grad=True)
        output = layer(inputs)
        loss = output.float().square().mean()
        loss.backward()
        probe["nf4_forward_finite"] = bool(torch.isfinite(output).all().item())
        probe["nf4_input_gradient_finite"] = bool(inputs.grad is not None and torch.isfinite(inputs.grad).all().item())
        if not (probe["nf4_forward_finite"] and probe["nf4_input_gradient_finite"]):
            raise RuntimeError("NF4 CUDA forward/gradient check failed")
        del layer, inputs, output, loss
        torch.cuda.empty_cache()
        probe["status"] = "PASSED"
        print("Pinned runtime and NF4 CUDA probe passed.", flush=True)
    except Exception as exc:
        probe.update(status="BLOCKED", error=f"{type(exc).__name__}: {exc}"[:1500])
        raise
    finally:
        write_json(folder / "runtime_probe.json", probe)
    return probe


def encoded_partitions(rows, tokenizer):
    split_data = {"train": [], "dev": []}
    for item in rows:
        if len(tokenizer.encode(item["text"], add_special_tokens=False)) > 512:
            raise ValueError("Training input exceeds the source budget: " + item["id"])
        split_data[item["split"]].extend(encode_views(tokenizer, item["text"], item["mentions"]))
    random.Random(SEED).shuffle(split_data["train"])
    if not all(split_data.values()):
        raise ValueError("Both training and development partitions require examples")
    return split_data


def collate(features, pad_token_id):
    import torch

    width = ((max(len(item["input_ids"]) for item in features) + 7) // 8) * 8
    values = {"input_ids": [], "attention_mask": [], "labels": []}
    pads = {"input_ids": pad_token_id, "attention_mask": 0, "labels": -100}
    for item in features:
        for key in values:
            values[key].append(item[key] + [pads[key]] * (width - len(item[key])))
    return {key: torch.tensor(rows, dtype=torch.long) for key, rows in values.items()}


def run_training(output_root, data_zip, repository, commit, github_token=None, resume_checkpoint=None,
                 compare_extraction=True, *, dependencies_preinstalled=False):
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    folder = Path(output_root) / ("nlp_gateway_training_" + tag)
    folder.mkdir(parents=True)
    report = {"status": "STARTED", "training_steps": 0}
    trainer = model = None
    started = perf_counter()
    try:
        rows, data_report, data_hash = load_prepared(data_zip)
        dev = json.loads(DEV_RECORD.read_text(encoding="utf-8"))
        if data_report["model_revision"] != dev["model_revision"] or data_report["source_revisions"] != dev["source_revisions"]:
            raise ValueError("Prepared data uses different source or model revisions")
        gold, freeze = verify_remote(repository, commit, folder / "frozen", github_token)
        write_json(folder / "freeze_receipt.json", freeze)
        report["freeze"] = freeze
        fixtures = [(c["id"], c["text"]) for c in dev["cases"]]
        fixtures += [(f"walkthrough/{lang}/{n}", text) for lang, turns in SAMPLE_TURNS.items()
                     for n, (_, text) in enumerate(turns, 1)]
        retained, separation = separate(rows, gold, fixtures)
        report.update(data_hash=data_hash, separation=separation, corpus=summarize(retained))
        write_json(folder / "separation_report.json", separation)
        write_json(folder / "training_report.json", report)
        report["dependency_install_strategy"] = ("pinned-before-fresh-worker" if dependencies_preinstalled
                                                  else "in-process-legacy-entry")
        if not dependencies_preinstalled:
            install_dependencies(folder)
        report["runtime_probe"] = probe_quantization_runtime(folder)
        write_json(folder / "training_report.json", report)

        import torch
        from datasets import Dataset
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, Trainer, TrainingArguments, TrainerCallback, set_seed

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Use a fresh Kaggle GPU session with CUDA_VISIBLE_DEVICES=0")
        set_seed(SEED)
        report["packages"] = {name: importlib.metadata.version(name)
                              for name in ("torch", "transformers", "accelerate", "datasets", "peft", "bitsandbytes")}
        report["device"] = torch.cuda.get_device_name(0)
        directory = snapshot_download(
            repo_id=dev["model_id"], revision=dev["model_revision"], token=False,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
        )
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        budgets = [(case["case_id"], sum(len(tokenizer.encode(t["text"], add_special_tokens=False)) for t in case["turns"]))
                   for case in gold]
        report["golden_max_source_tokens"] = max(length for _, length in budgets)
        oversized = [case_id for case_id, length in budgets if length > 512]
        if oversized:
            raise ValueError("Frozen benchmark exceeds the declared input budget: " + ", ".join(oversized))
        encoded = encoded_partitions(retained, tokenizer)
        report["encoded_views"] = {split: len(items) for split, items in encoded.items()}
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        model = load_qlora(directory, use_gradient_checkpointing=True, rank=16)
        trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or any(".lora_" not in name for name, _ in trainable):
            raise RuntimeError("Unexpected trainable base-model parameters")
        report["config"] = {
            "base_model": dev["model_id"], "base_revision": dev["model_revision"],
            "rank": 16, "alpha": 32, "dropout": 0.05, "quantization": "NF4",
            "sequence_length": 1536, "epochs": 1, "learning_rate": 0.0002,
            "batch_size": 2, "gradient_accumulation": 8, "seed": SEED,
            "precision": "bf16" if native_bf16 else "fp16",
            "trainable_parameters": sum(p.numel() for _, p in trainable),
        }
        write_json(folder / "training_report.json", report)

        class SaveEvidence(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                import math
                if logs and any(isinstance(logs.get(key), (float,int)) and not math.isfinite(logs[key])
                                for key in ("loss", "eval_loss")):
                    raise RuntimeError("Non-finite loss")
                # Mixed precision can skip an overflowing gradient update.
                # Preserve the observation without converting it into a fake finite value.
                safe_logs = {key: str(value) if isinstance(value, float) and not math.isfinite(value) else value
                             for key, value in (logs or {}).items()}
                with (folder / "training_log.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps({"step": state.global_step, **safe_logs}) + "\n")

        arguments = TrainingArguments(
            output_dir=str(folder / "checkpoints"), num_train_epochs=1,
            per_device_train_batch_size=2, per_device_eval_batch_size=2,
            gradient_accumulation_steps=8, learning_rate=2e-4, warmup_ratio=0.03,
            bf16=native_bf16, fp16=not native_bf16,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch", logging_steps=10, logging_nan_inf_filter=False,
            eval_strategy="epoch", save_strategy="steps", save_steps=50, save_total_limit=2,
            report_to="none", seed=SEED, data_seed=SEED, remove_unused_columns=False,
            label_names=["labels"], dataloader_num_workers=0,
        )
        trainer = Trainer(
            model=model, args=arguments,
            train_dataset=Dataset.from_list(encoded["train"]),
            eval_dataset=Dataset.from_list(encoded["dev"]),
            data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
            callbacks=[SaveEvidence()],
        )
        torch.cuda.reset_peak_memory_stats(0)
        outcome = trainer.train(resume_from_checkpoint=resume_checkpoint)
        report["training_steps"] = int(outcome.global_step)
        report["train_metrics"] = outcome.metrics
        if report["training_steps"] < 1:
            raise RuntimeError("Training completed without optimizer updates")
        destination = folder / "adapter"
        trainer.save_model(str(destination))
        tokenizer.save_pretrained(str(destination))
        validations = [entry for entry in trainer.state.log_history if "eval_loss" in entry]
        report["validation_metrics"] = validations[-1] if validations else {}
        report["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(0) / 2**30, 3)
        report["status"] = "TRAINED"
    except Exception as exc:
        report["status"] = "BLOCKED"
        report["error"] = f"{type(exc).__name__}: {exc}"[:1500]
        if trainer is not None:
            report["training_steps"] = int(trainer.state.global_step)
        print(report["error"], flush=True)
    finally:
        report["seconds"] = round(perf_counter() - started, 2)
        write_json(folder / "training_report.json", report)
        if trainer is not None:
            del trainer
        if model is not None:
            del model
        gc.collect()
    if report["status"] == "TRAINED" and compare_extraction:
        evaluation_start = perf_counter()
        try:
            import torch
            from evaluate_extractor import run_extractor_evaluation

            torch.cuda.empty_cache()
            summary = run_extractor_evaluation(directory, destination, folder / "frozen", folder)
            report["extraction_comparison"] = {"status": "COMPLETED", **summary}
        except Exception as exc:
            report["extraction_comparison"] = {"status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        report["extraction_seconds"] = round(perf_counter() - evaluation_start, 2)
        write_json(folder / "training_report.json", report)
    # Full optimizer checkpoints remain available in the notebook output.
    # The primary delivery includes adapter, reports and immutable benchmark bytes.
    result = folder.with_suffix(".zip")
    from zipfile import ZIP_DEFLATED
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted(folder.rglob("*")):
            if file.is_file() and "checkpoints" not in file.relative_to(folder).parts:
                archive.write(file, file.relative_to(folder))
    print("Download", result, flush=True)
    return result
