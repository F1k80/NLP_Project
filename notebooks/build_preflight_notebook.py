"""Assemble a self-contained Kaggle notebook using the checked project sources."""

import ast
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
MODULES = (
    "gateway/__init__.py", "gateway/core.py", "gateway/pilot.py", "gateway/contextual.py",
    "gateway/adapter.py", "gateway/data_sources.py", "preflight.py", "data/readiness_dev.json",
)


def cell(kind, source, tags=()):
    result = {"cell_type": kind, "metadata": {"tags": list(tags)} if tags else {}, "source": source}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    cells = [
        cell("markdown", """# Bilingual Customer Support Privacy Gateway

## Development and QLoRA preflight

In a fresh Kaggle notebook, enable a GPU accelerator and Internet. Select **Run All**. Download the `nlp_gateway_preflight_*.zip` printed by the last cell, even if one stage reports a blocker.

The notebook replays the six observed development examples, runs the updated detector and two ticket threads with the same pinned Qwen revision, checks an NF4 QLoRA forward pass, and samples the two public training sources. It uses fictional walkthroughs and reports data-source counts. It performs zero optimizer updates and reads zero golden-test cases.
"""),
        cell("code", """import os
import sys
from pathlib import Path

output_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
source_root = output_root / "nlp_gateway_preflight_source"
(source_root / "gateway").mkdir(parents=True, exist_ok=True)
(source_root / "data").mkdir(exist_ok=True)
os.chdir(source_root)
sys.path.insert(0, str(source_root))
print("Preflight workspace prepared.")
"""),
        cell("markdown", """## Project code

The following cells write the gateway and preflight modules into the notebook workspace. Run them in order before starting the checks.
"""),
    ]
    for name in MODULES:
        source = (PROJECT / name).read_text(encoding="utf-8")
        cells.append(cell("code", f"%%writefile {name}\n{source}", ("source",)))
    cells += [
        cell("markdown", """## Run checks and export evidence

The stages print their status as they finish. The output ZIP contains the full report and any installation error details.
"""),
        cell("code", """from IPython.display import FileLink, display
from preflight import run_preflight

result = run_preflight(output_root)
display(FileLink(str(result)))
"""),
    ]
    for item in cells:
        if item["cell_type"] == "code" and not item["source"].startswith("%%writefile"):
            ast.parse(item["source"])
    for i, item in enumerate(cells, 1):
        item["id"] = f"preflight-{i:02d}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


if __name__ == "__main__":
    path = PROJECT / "notebooks" / "NLP_Gateway_Day2_Preflight.ipynb"
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
