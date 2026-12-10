"""Verify the training archive and download the exact public base model locally."""
import argparse
from pathlib import Path
import shutil

from evaluate_system import prepare_trained_archive, digest_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-zip", required=True)
    parser.add_argument("--models", default="models")
    args = parser.parse_args()
    models = Path(args.models).resolve()
    report, adapter, _ = prepare_trained_archive(args.training_zip, models / "verified_training")
    target = models / "adapter"
    if target.exists():
        if digest_file(target / "adapter_model.safetensors") != digest_file(adapter / "adapter_model.safetensors"):
            raise ValueError("A different adapter already exists. Use a fresh models directory.")
    else:
        shutil.copytree(adapter, target)
    from huggingface_hub import snapshot_download
    base_dir = models / "qwen3-1.7b"
    snapshot_download(repo_id=report["config"]["base_model"], revision=report["config"]["base_revision"],
                      token=False, local_dir=base_dir,
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])
    write_json(models / "local_model_receipt.json", {
        "base_model": report["config"]["base_model"], "base_revision": report["config"]["base_revision"],
        "adapter_sha256": digest_file(target / "adapter_model.safetensors"),
        "training_steps": report["training_steps"],
    })
    print("Verified local model and adapter are ready. Use Start-Local-Demo.ps1.")


if __name__ == "__main__":
    main()
