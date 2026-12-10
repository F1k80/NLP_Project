# Bilingual Customer Support Privacy Gateway

Development checkpoint for the four-person NLP project. The local preview
handles a fictional retailer's delivery delays, returns, and damaged items
in Arabic and English. It accepts up to four messages per ticket.

## Current training checkpoint

The December 10 Kaggle run executed all seven preflight stages. The NF4 adapter at
rank 8 had 8,716,288 trainable parameters, finite forward loss, and 2.426 GiB peak
allocated GPU memory. The live hybrid detector returned four structurally valid
predictions and two exact matches across six development examples. Both live
thread walkthroughs entered manual review on the first message.

The next experiment uses the proposal's rank-16 configuration and 1,536-token
sequence budget. The revised runtime includes structured JSON decoding,
candidate-assisted extraction, offset-preserving digit matching and targeted
reconciliation of role titles and ordinary prices. Its live quality remains
to be measured.

1. Run the self-contained `notebooks/NLP_Gateway_Day3_Data_Preparation.ipynb` with
   Internet enabled. CPU is sufficient. Download the training-data ZIP.
2. Review the golden test using the supplied Excel workbook or independent reviewer
   JSON exports. Import the completed files with
   `python benchmark/import_reviews.py reviewer_one.xlsx reviewer_two.xlsx`.
3. Check agreement and resolve revisions with `python benchmark/review_status.py`.
   Commit the accepted benchmark, reviewer log, policy and scoring rules to GitHub.
4. Run `notebooks/NLP_Gateway_Train_Adapter.ipynb` on Kaggle GPU with the prepared
   data ZIP when available. The verified commit is preconfigured and missing
   training data can be prepared automatically. The notebook verifies the remote
   commit before optimization and exports the adapter and paired extraction scores.

See DATA_CARD.md for dataset provenance and the labeling policy. The final data
report will contain measured corpus sizes. The primary team reviewer checked all 100 cases, requested 11 corrections, and confirmed the applied changes on 10 December. The second review is pending. The committed primary-reviewed version will be used for the fixed pre-training evaluation.

## Replay the verified preview

Use Python 3.10 or newer from the directory with this README.

```powershell
python preview.py --language en
python preview.py --language ar
python -m unittest discover -s tests -v
```

Each walkthrough starts with an issue and a missing order reference, then
adds the reference, asks for a shorter reply, and corrects the reference.
The output shows the question, active placeholder, protected message, and
locally restored reply. The same placeholder persists through the edit.
Repeating the corrected reference produces the same new placeholder in each
occurrence. Email stays masked in the protected view.

## Open the local Streamlit preview

In PowerShell, create an environment in this directory and start the app.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Choose a reply language and
click **Add next example message** four times. Use **New ticket** to replay
the other language. The form accepts additional fictional tickets and
identifies customer and support-employee messages separately.

The offline mode uses bounded rules, a UTF-8 byte limit, and fixed reply
templates. The interface has a local ticket pane and a protected pane. It
binds to localhost. Use fictional data while evaluating the prototype.

## Try the hybrid path after the readiness check

The optional model path combines rule-based spans with exact identifier
proposals from local Qwen3 weights. Literal email rules take precedence
when the entire span matches. Differences in span boundaries require review.
Malformed detector JSON gets one retry. A separate base-model call proposes
field updates. If an adapter is selected, extraction uses it and slot
interpretation disables it. The runtime checks 512 cumulative input tokens
with the Qwen tokenizer. Drafts use the same fictional policy templates.

After installing the appropriate PyTorch build for the machine and the
packages in `requirements-model.txt`, run with a local copy of
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

```powershell
python preview.py --language ar --model-dir .\models\qwen3-1.7b
```

An eventual trained adapter can be provided as `--adapter-dir PATH`.
To use the same path in the app, set the PowerShell environment variable
`NLP_GATEWAY_MODEL_DIR` to the base directory and optionally
`NLP_GATEWAY_ADAPTER_DIR` to the adapter directory before launching it.
Each points to a directory on the same machine.

## Review and freeze the benchmark before training

The `benchmark/` folder contains the existing 100-case draft and its
review sheets. See [the benchmark instructions](benchmark/README.md) to record
the reviews and verify the accepted annotation commit. Preserve any work
already recorded against the same fingerprints.

```powershell
python benchmark/review_status.py
```

For evaluation, score the action and correctness of each turn. A strict
case pass requires every turn to pass, including the correct clarification,
placeholder continuity, safe restoration, and a useful draft where expected.
Final state accuracy is an additional measure. Freeze the reviewed set after
checking separation from the training sources and confirming the token budget.

## Verification status

The CLI walkthroughs, parser checks and observed-output replay ran in the
development environment. The revised hybrid path and optimizer run await the reviewed benchmark and Kaggle training run. The Streamlit runtime test awaits local installation.
The primary-reviewed benchmark and scoring rules are frozen at commit 33024cc22163da82ff46c7d0c9544bbb344e81a4. The second reviewer is still pending. The final report and
recording depend on the marked submission guideline and measured results.

The preflight uses the public [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization),
[bitsandbytes installation guidance](https://huggingface.co/docs/bitsandbytes/main/en/installation),
and the [Sitr label definitions](https://huggingface.co/datasets/mabahboh/sitr-arabic-pii).
