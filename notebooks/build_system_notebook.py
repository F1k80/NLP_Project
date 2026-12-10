"""Build the portable post-training integration and evaluation notebook."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "gateway/__init__.py", "gateway/core.py", "gateway/pilot.py", "gateway/contextual.py",
    "gateway/drafting.py", "gateway/baselines.py", "gateway/safety.py", "gateway/system_eval.py",
    "gateway/extraction_eval.py", "gateway/scoring.py", "gateway/freeze.py",
    "evaluate_system.py", "extract_baseline.py", "finalize_reviewed_scores.py", "requirements-model.txt",
    "requirements-baseline.txt", "benchmark/fictional_policy.json", "config/safety_cases.json", "config/experiment_protocol.json",
    "data/readiness_dev.json", "verification/freeze_receipt.json",
)
INTRO = """# Bilingual Customer Support Privacy Gateway — integration and evaluation

## Run this after successful adapter training

1. Open a new Kaggle notebook with Internet and a GPU accelerator enabled.
2. Add the completed `nlp_gateway_training_*.zip` as a private input dataset (or keep it in the current notebook's working directory).
3. In Kaggle **Add-ons → Secrets**, add a secret named **GROQ_API_KEY**, using a free GroqCloud API key from your own account. Grant notebook access. Never paste the key into a cell or repository.
4. Leave `STAGE = "smoke"` and run all cells first. This checks the live hosted connector using fictional rules-based examples and separately exercises the trained local hybrid. It reads no golden outcome for prediction.
5. Download the printed `nlp_gateway_system_*.zip`. Inspect the smoke evidence before running the final benchmark.
6. Once the configuration is frozen, use `STAGE = "full"` for C, D, F and E. A/B are produced by the training notebook. The full replay stores completed cases and pauses if the free hosted quota is reached. For a restarted Kaggle session, add the previous evaluation ZIP and set `RESUME_ZIP` to its path.

All data sent to the hosted service must be fictional and protected. The local model and mappings stay local. A template fixture run proves engineering behaviour only; it is not evidence of live draft utility. Released live drafts require two genuine blinded reviews.
"""
CONFIG = """# Set the final paths here only if automatic detection is ambiguous.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

TRAINING_ZIP = None             # e.g. "/kaggle/input/my-private-training/nlp_gateway_training_....zip"
RESUME_ZIP = None               # previous system-evaluation checkpoint ZIP, if resuming
STAGE = "smoke"                 # switch to "full" only after the smoke has been checked
DRAFT_MODE = "groq"             # "fixture" is offline engineering only, NOT a live result
CONDITIONS = ("C", "D", "F", "E")
PREPARE_BASELINE_E = True       # isolated Presidio/CAMeL environment
HOSTED_TOKEN_BUDGET = 170_000   # conservative free-plan run budget
MAX_CASES = None                # keep None for the full 100 cases per condition

import sys
from pathlib import Path
from datetime import datetime, timezone
output_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
source_root = output_root / "nlp_gateway_system_source"
source_root.mkdir(parents=True, exist_ok=True)
for folder in ("gateway", "benchmark", "data", "config", "verification"):
    (source_root / folder).mkdir(exist_ok=True)
os.chdir(source_root)
sys.path.insert(0, str(source_root))
print("Evaluation source workspace ready.")
"""
EXECUTE = """# Install the same local-model dependencies as the trained extractor.
import json
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import PurePosixPath

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-model.txt"], check=True)

def is_trained(path):
    try:
        with ZipFile(path) as z:
            report = json.loads(z.read("training_report.json"))
            return report.get("status") == "TRAINED" and report.get("training_steps", 0) > 0
    except (OSError, ValueError, KeyError):
        return False
    except Exception:
        return False

if TRAINING_ZIP is None:
    candidates = list(output_root.glob("nlp_gateway_training_*.zip"))
    if Path("/kaggle/input").exists():
        candidates.extend(Path("/kaggle/input").rglob("nlp_gateway_training_*.zip"))
    verified = [p for p in candidates if is_trained(p)]
    if not verified and Path("/kaggle/input").exists():
        # Also accept an input dataset containing the unpacked training result.
        for report_path in Path("/kaggle/input").rglob("training_report.json"):
            parent = report_path.parent
            evidence = json.loads(report_path.read_text(encoding="utf-8"))
            if (evidence.get("status") == "TRAINED" and (parent / "adapter/adapter_model.safetensors").exists()
                    and (parent / "freeze_receipt.json").exists()):
                rebuilt = output_root / "nlp_gateway_training_from_input.zip"
                with ZipFile(rebuilt, "w", compression=ZIP_DEFLATED) as archive:
                    for path in parent.rglob("*"):
                        rel = path.relative_to(parent)
                        if path.is_file() and (rel.parts[0] in {"adapter", "frozen"} or str(rel) in
                               {"training_report.json", "freeze_receipt.json", "extractor_comparison.json"}):
                            archive.write(path, rel)
                verified.append(rebuilt)
                break
    if len(verified) != 1:
        raise ValueError(f"Found {len(verified)} successfully trained archives. Set TRAINING_ZIP to the exact intended path in the first code cell.")
    TRAINING_ZIP = str(verified[0])
print("Training archive found:", Path(TRAINING_ZIP).name)

api_key = os.environ.get("GROQ_API_KEY")
if DRAFT_MODE == "groq" and not api_key:
    try:
        from kaggle_secrets import UserSecretsClient
        api_key = UserSecretsClient().get_secret("GROQ_API_KEY")
    except Exception:
        api_key = None
if DRAFT_MODE == "groq":
    print("Hosted API key available:", bool(api_key))

tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
run_dir = output_root / ("nlp_gateway_system_run_" + tag)
run_dir.mkdir()
if RESUME_ZIP:
    with ZipFile(RESUME_ZIP) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if (not member.is_dir() and len(path.parts) == 1 and not path.is_absolute()
                    and ".." not in path.parts and path.suffix in {".json", ".jsonl", ".tsv", ".txt", ".log"}):
                (run_dir / path.name).write_bytes(archive.read(member))

from evaluate_system import evaluate_workflow
result_zip = evaluate_workflow(TRAINING_ZIP, run_dir, stage=STAGE, mode=DRAFT_MODE, api_key=api_key,
                               conditions=CONDITIONS, prepare_e=PREPARE_BASELINE_E,
                               hosted_token_budget=HOSTED_TOKEN_BUDGET, max_cases=MAX_CASES)
print(json.loads((run_dir / "run_status.json").read_text(encoding="utf-8")))
"""
def build():
    cells = []
    def cell(kind, source):
        result = {"cell_type": kind, "metadata": {}, "source": source, "id": f"system-{len(cells)+1:02d}"}
        if kind == "code":
            result.update(execution_count=None, outputs=[])
            if source.startswith("%%writefile"):
                path, content = source.split("\n", 1)
                if path.endswith(".py"):
                    ast.parse(content)
            else:
                ast.parse(source)
        cells.append(result)
    cell("markdown", INTRO)
    cell("code", CONFIG)
    cell("markdown", "## Reproducible project modules\nRun all of the following source cells without editing them.")
    for name in FILES:
        cell("code", "%%writefile " + name + "\n" + (ROOT / name).read_text(encoding="utf-8"))
    cell("markdown", "## Execute the selected stage and export evidence")
    cell("code", EXECUTE)
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python", "version": "3.12"},
                                          "accelerator": "GPU", "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
                "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks/NLP_Gateway_System_Evaluation.ipynb"
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out, len(cells), "cells")


if __name__ == "__main__":
    build()
