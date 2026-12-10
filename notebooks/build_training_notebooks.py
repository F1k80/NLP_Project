"""Generate portable Kaggle notebooks from the versioned project modules."""
import ast
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
COMMON = (
    "gateway/__init__.py", "gateway/core.py", "gateway/pilot.py", "gateway/contextual.py", "gateway/drafting.py",
    "gateway/adapter.py", "gateway/data_sources.py", "gateway/training_data.py", "data/readiness_dev.json",
    "prepare_training.py",
)


def cell(kind, source):
    item = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build(path, introduction, sources, directories, setup, execute):
    cells = [
        cell("markdown", introduction),
        cell("code", setup + """
import os
from pathlib import Path
import sys

output_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
source_root = output_root / "nlp_gateway_training_source"
source_root.mkdir(parents=True, exist_ok=True)
for folder in """ + repr(directories) + """:
    (source_root / folder).mkdir(exist_ok=True)
os.chdir(source_root)
sys.path.insert(0, str(source_root))
print("Project workspace ready.")
"""),
        cell("markdown", "## Project modules\n\nRun every cell in order to write the project source into the notebook workspace."),
    ]
    for name in sources:
        source = (PROJECT / name).read_text(encoding="utf-8")
        cells.append(cell("code", f"%%writefile {name}\n{source}"))
    cells.extend([cell("markdown", "## Execute and export"), cell("code", execute)])
    for index, item in enumerate(cells, 1):
        item["id"] = f"run-{index:02d}"
        if item["cell_type"] == "code" and not item["source"].startswith("%%writefile"):
            ast.parse(item["source"])
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def data_notebook():
    build(
        PROJECT / "notebooks/NLP_Gateway_Day3_Data_Preparation.ipynb",
        """# NLP Gateway • Training data preparation

Open in a fresh Kaggle notebook and enable Internet. CPU is sufficient. Run all cells and download the ZIP printed at the end.

The notebook uses the pinned Sitr and Gretel revisions from the verified pilot, extracts eligible annotated windows, generates independent fictional support examples, partitions source/template families, and checks each example against the actual tokenizer. It exports a class-aware 100-item audit sheet. The expected corpus contains 1,940 training items, each with two prompt views, and 300 development items. Model optimizer updates and golden-test access remain zero.
""", COMMON, ["gateway", "data"], "",
        """from IPython.display import FileLink, display
from prepare_training import prepare

result = prepare(output_root)
display(FileLink(str(result)))
""",
    )


def fit_notebook():
    build(
        PROJECT / "notebooks/NLP_Gateway_Train_Adapter.ipynb",
        """# NLP Gateway — QLoRA training and extractor comparison

Use a fresh Kaggle GPU notebook with Internet and run every cell. The reviewed public GitHub commit is already configured. If a prepared data ZIP is attached, the notebook uses it. Otherwise, the corpus preparation stage runs automatically before training. The notebook checks the actual GitHub commit, the accepted review protocol, data separation and token budgets, then runs one training epoch. It exports the adapter, measured training evidence and paired base/adapted extraction results. Download the final ZIP even if a stage reports a blocker.
""",
        COMMON + (
            "gateway/separation.py", "gateway/freeze.py", "gateway/extraction_eval.py",
            "benchmark/authoring.py", "benchmark/audit_golden.py", "benchmark/review_status.py",
            "train_adapter.py", "evaluate_extractor.py",
        ),
        ["gateway", "data", "benchmark"],
        """import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Verified reviewed benchmark commit, recorded before training.
REPOSITORY = "F1k80/NLP_Project"
FROZEN_COMMIT = "33024cc22163da82ff46c7d0c9544bbb344e81a4"
# Optional, when more than one prepared ZIP is present.
DATA_ZIP = ""
COMPARE_EXTRACTION = True
""",
        """from IPython.display import FileLink, display
from train_adapter import run_training

if not DATA_ZIP:
    available = list(output_root.glob("nlp_gateway_training_data_*.zip"))
    if Path("/kaggle/input").exists():
        available.extend(Path("/kaggle/input").rglob("nlp_gateway_training_data_*.zip"))
    if not available:
        from prepare_training import prepare
        DATA_ZIP = str(prepare(output_root))
    elif len(available) == 1:
        DATA_ZIP = str(available[0])
    else:
        raise RuntimeError("Set DATA_ZIP to one of the prepared archive paths.")

token = os.environ.get("GITHUB_TOKEN")
if not token:
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        token = None
result = run_training(output_root, DATA_ZIP, REPOSITORY, FROZEN_COMMIT,
                      github_token=token, compare_extraction=COMPARE_EXTRACTION)
display(FileLink(str(result)))
""",
    )


if __name__ == "__main__":
    data_notebook()
    fit_notebook()
