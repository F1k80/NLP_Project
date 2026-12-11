"""Kaggle launcher: install pinned dependencies before fresh worker processes.

The notebook kernel is only an orchestrator. In particular, a Transformers
import during data preparation must never carry cached optional-package
availability into the QLoRA worker.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent


def worker_environment():
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1"}


def install_runtime():
    # This module and its imports must remain lightweight. Never import any ML
    # package in the launcher or change installed packages inside the workers.
    from train_adapter import TRAIN_PACKAGES
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "--disable-pip-version-check", *TRAIN_PACKAGES],
                   cwd=ROOT, env=worker_environment(), check=True)


def prepared_digest(path):
    with ZipFile(path) as archive:
        report = json.loads(archive.read("data_report.json"))
        if not isinstance(report, dict) or report.get("status") not in {"PREPARED", "INCOMPLETE_SOURCE_QUOTAS"}:
            raise ValueError("Prepared corpus did not finish")
        digest = sha256()
        with archive.open("training_items.jsonl") as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
    return digest.hexdigest()


def find_prepared(output_root, data_zip=None, *, input_root=Path("/kaggle/input")):
    if data_zip:
        path = Path(data_zip).expanduser().resolve()
        prepared_digest(path)  # A user-selected invalid corpus must not be ignored.
        return path
    candidates = list(Path(output_root).glob("nlp_gateway_training_data_*.zip"))
    if input_root.is_dir():
        candidates.extend(input_root.rglob("nlp_gateway_training_data_*.zip"))
    valid = {}
    for path in sorted(set(p.resolve() for p in candidates)):
        try:
            digest = prepared_digest(path)
        except (BadZipFile, KeyError, OSError, ValueError):
            print("Ignoring an incomplete prepared data archive:", path.name, flush=True)
            continue
        valid.setdefault(digest, []).append(path)
    if len(valid) > 1:
        raise ValueError("Multiple different prepared corpora found; set DATA_ZIP explicitly")
    if not valid:
        return None
    return max(next(iter(valid.values())), key=lambda p: (p.stat().st_mtime_ns, str(p)))


def run_worker(stage, output_root, *, data_zip=None, repository=None, commit=None,
               compare_extraction=True):
    with tempfile.TemporaryDirectory(prefix="gateway-worker-", dir=output_root) as temp:
        marker = Path(temp) / "result.txt"
        command = [sys.executable, "-u", str(ROOT / "launch_training.py"), "--worker", stage,
                   "--output-root", str(output_root), "--result-file", str(marker)]
        if stage == "train":
            command += ["--data-zip", str(data_zip), "--repository", repository, "--commit", commit]
            if not compare_extraction:
                command.append("--skip-extraction-comparison")
        subprocess.run(command, cwd=ROOT, env=worker_environment(), check=True)
        result = Path(marker.read_text(encoding="utf-8")).resolve()
        if result.parent != Path(output_root).resolve() or not result.is_file() or result.suffix != ".zip":
            raise RuntimeError("Worker did not return a valid output archive")
        with ZipFile(result) as archive:
            if stage == "prepare":
                name = "data_report.json"
            else:
                name = "training_report.json"
            if name not in archive.namelist():
                raise RuntimeError("Worker archive is missing its run report")
        return result


def blocker_archive(output_root, stage, error):
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    result = Path(output_root) / ("nlp_gateway_training_" + tag + ".zip")
    # A killed training worker might have performed optimizer updates. Do not
    # claim zero unless the failure occurred before it was launched.
    steps = None if stage == "train_in_fresh_process" else 0
    report = {"status": "BLOCKED", "training_steps": steps, "blocked_stage": stage,
              "error": f"{type(error).__name__}: {error}"[:1500],
              "runtime_isolation": "separate processes"}
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("training_report.json", json.dumps(report, indent=2) + "\n")
    print(report["error"], flush=True)
    print("Download", result, flush=True)
    return result


def launch(output_root, repository, commit, *, data_zip=None, compare_extraction=True):
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stage = "select_prepared_corpus"
    try:
        prepared = find_prepared(output_root, data_zip)
        stage = "install_pinned_dependencies"
        install_runtime()
        if prepared is None:
            stage = "prepare_corpus_in_fresh_process"
            prepared = run_worker("prepare", output_root)
        stage = "verify_prepared_corpus"
        digest = prepared_digest(prepared)
        print("Prepared archive:", prepared, "\nCorpus SHA256:", digest, flush=True)
        stage = "train_in_fresh_process"
        # Never mutate model packages in the worker: they were installed above.
        print("Starting a fresh training process.", flush=True)
        return run_worker("train", output_root, data_zip=prepared, repository=repository,
                          commit=commit, compare_extraction=compare_extraction)
    except Exception as exc:
        return blocker_archive(output_root, stage, exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("prepare", "train"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--data-zip", type=Path)
    parser.add_argument("--repository")
    parser.add_argument("--commit")
    parser.add_argument("--skip-extraction-comparison", action="store_true")
    args = parser.parse_args()
    if args.worker and args.result_file is None:
        parser.error("Workers require a result marker")
    if args.worker == "prepare":
        from prepare_training import prepare
        result = prepare(args.output_root, install=False)
    elif args.worker == "train":
        if not all((args.data_zip, args.repository, args.commit)):
            parser.error("The training worker requires the prepared corpus and frozen commit")
        from train_adapter import run_training
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret("GITHUB_TOKEN")
            except Exception:
                token = None
        result = run_training(args.output_root, args.data_zip, args.repository, args.commit,
                              github_token=token, compare_extraction=not args.skip_extraction_comparison,
                              dependencies_preinstalled=True)
    else:
        if not args.repository or not args.commit:
            parser.error("Specify the repository and exact frozen annotation commit")
        result = launch(args.output_root, args.repository, args.commit, data_zip=args.data_zip,
                        compare_extraction=not args.skip_extraction_comparison)
    if args.result_file is not None:
        args.result_file.write_text(str(Path(result).resolve()), encoding="utf-8")


if __name__ == "__main__":
    main()
