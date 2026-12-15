# Bilingual Customer Support Privacy Gateway

A research prototype for a fictional Saudi online retailer. The local gateway identifies sensitive information in Arabic, English and mixed-language customer tickets. It protects identifiers before an external model drafts a policy-based summary and reply, then restores approved values on the local machine. The application never contacts customers or performs refunds, returns or other transactions.

## Architecture and supported workflow

```text
Local ticket / employee edit
          |
Structured rules + local contextual PII extractor
          |
Exact-source validation + fixed local slot interpreter
          |
Per-ticket state, typed placeholders and readiness checks
          |
  NEED_INFO --> targeted local question (no external call)
  REVIEW_REQUIRED --> locked manual review (no automatic draft)
  READY --> validated protected history + active state + fixed policy
          |
Optional hosted Qwen drafting service (GroqCloud)
          |
Schema, active binding, residual identifier and token-allowlist checks
          |
Locally restored summary / suggested reply; employee review required
```

The local extractor is Qwen3-1.7B, within the course's 4B training limit. A rank-16 NF4 QLoRA adapter is used only for extraction. The slot interpreter grounds explicit bilingual clauses in the detector's spans and uses the base model with the adapter disabled for contextual interpretation. Placeholders are stable within a ticket, separate between tickets, and retired when a confirmed reference is corrected. The supported issues are delivery delays, return requests and damaged items. The maximum is four input turns and 512 cumulative Qwen input tokens.

Only a protected request may cross the optional drafting boundary. The request contains masked role-labelled history, confirmed placeholder tokens, retired-token identifiers, a fixed issue category, reply style and necessary fictional policy. Restored output, original mappings and evidence excerpts are never forwarded. Residual rule checks and output validation reduce risk; previously undetected sensitive data can still escape masking. Use **fictional data only**. This prototype does not establish anonymity, security certification or regulatory compliance.

## Verified benchmark and current status

The 100-case benchmark (180 messages) was primary-reviewed, with 11 requested corrections applied and confirmed before the benchmark freeze on 10 December. On 11 December, the group leader confirmed that a second team member personally checked all 100 original cases while viewing the primary review and agreed with its decisions. This is a consensus review, not independent blinded agreement. The 89 unchanged case fingerprints carry forward the second-person concurrence. For the 11 corrected cases, the returned workbook marked Revise with no additional notes; the group leader clarified that these were the same original requests, already applied and verified. Those 11 are resolved by consensus adjudication, not fresh second-person Accept entries. All 100 cases are now consensus-reviewed and resolved. The original two-independent-reviews-before-training plan retains a documented methodological and timing deviation. See the [post-freeze review status](verification/second_review_status.json).

- [Fixed pre-training benchmark and scoring commit](https://github.com/F1k80/NLP_Project/commit/33024cc22163da82ff46c7d0c9544bbb344e81a4)
- [Exact checksum and date receipt](verification/freeze_receipt.json)
- [Dataset card](DATA_CARD.md)
- [Independent review procedure](benchmark/README.md)

The December 10 Kaggle preflight completed all seven stages. Its rank-8 NF4 model had 8,716,288 trainable parameters, finite forward loss and 2.426 GiB allocated GPU memory. The earlier live hybrid detector produced four valid and two exact predictions on six development examples, and both live thread walkthroughs entered review on the first message. The earlier preflight was development-only. On 11 December the subsequent real rank-16 QLoRA run succeeded: the NF4 CUDA probe passed, all 243 optimizer steps completed, and the exported adapter contains 17,432,576 finite parameters. The frozen extraction traces were recomputed independently from the archived predictions.

The local engineering suite covers the protected drafting boundary, missing-information handling, multi-turn edits, baseline integration and scoring. See `verification/connector_checks.json`. All six planned evaluation conditions are measured. The full replay completed C, D, E and F on all 100 cases and 180 turns each. The live local analyzer with controlled responses passed 8 of 10 safety cases.

## 1. Prepare and train on Kaggle

1. Import `notebooks/NLP_Gateway_Train_Adapter.ipynb` into a fresh Kaggle notebook with GPU and Internet enabled.
2. The pinned notebook checks the exact GitHub freeze before any optimizer step. It automatically prepares a corpus if the training-data ZIP is absent. A separate CPU preparation notebook is available in `notebooks/NLP_Gateway_Day3_Data_Preparation.ipynb`.
3. Training exports a ZIP with measured corpus and separation reports, actual adapter, training log, frozen input bytes and the paired base/adapted extraction evaluation (A/B). Keep this result and the Kaggle checkpoint until submission.
4. Review the generated data audit. Report human review coverage honestly; automatic structural checks do not constitute independent human checking.

The distributed training notebook retains the pinned pre-integration experiment snapshot. The first attempt on 11 December prepared the corpus and verified the freeze but stopped at NF4 dependency initialization with zero optimizer updates. The revised notebook uses `launch_training.py` to install all pinned packages before launching distinct data-preparation and training workers, reuses an existing valid prepared corpus, and verifies actual NF4 CUDA execution before loading the base model. The frozen benchmark, source revisions, A/B extraction prompt, rank-16 QLoRA configuration and evaluation rules are unchanged. See `verification/training_retry_note.json`. The corrected run used the exact same prepared corpus, verified all seven frozen artifact hashes, and completed training on the Tesla T4. See the [verified training and extraction evidence](verification/verified_training_evidence.json).

### Measured A/B extraction comparison (100 cases, 180 input turns)

| Metric | Base A | Adapted B |
| --- | ---: | ---: |
| Precision | 65.65% | 73.71% |
| Recall | 27.22% | 58.54% |
| Micro F1 | 38.48% | 65.26% |
| Macro F1 | 36.17% | 64.52% |
| Exact turns | 45/180 | 82/180 |
| Strict all-turn extraction | 8/100 | 28/100 |

The same base revision, literal extraction prompt, constrained decoder and cases were used with and without the adapter. The paired strict case difference was +20 percentage points (case-bootstrap 95% interval +11 to +30 points; 23 improved and 3 regressed). Arabic micro F1 remained 38.58% after adaptation, compared with 85.71% English and 61.86% mixed-language F1. This is an important privacy limitation; extractor F1 is not equivalent to safe outbound drafting or complete gateway correctness. The final model is fixed for C/D/E/F; the golden outcomes are not used to tune it. The reported training and development losses were 0.04333 and 0.03494. No new optimization is needed for the gateway experiments. To reproduce the archived extraction metrics and finite-adapter checks, run `python verify_training_results.py --training-zip PATH_TO_SUCCESSFUL_ZIP` (optionally supply the earlier blocked run with `--blocked-attempt`).

## 2. Verify the hosted integration, then evaluate

The optional external service uses Groq's published free-plan quota and the pinned multilingual `qwen/qwen3.8-27b` drafting model. It is a separate hosted tool, not the locally trained model. Create your own free API key in [Groq Console](https://console.groq.com/keys). Do not paste it into source, notebooks, public files or chat.

Import `notebooks/NLP_Gateway_System_Evaluation.ipynb` in a fresh GPU notebook. Make the completed training ZIP available as a private input. Add a Kaggle secret named `GROQ_API_KEY` and grant the notebook access. Run the default **full** stage. It records both adapted development threads before the golden replay. An explicit **smoke** run also executes the rules-based connector probes.

The 13 December development runs exposed two separate issues in slot interpretation and hosted drafting. The shared slot interpreter resolves fully recognized clauses from source evidence. The connector constrains each response to active bindings and retries a short provider-reported cooldown once. The next run restored nine live drafts across the adapted English thread and both rules-based probes. Its adapted Arabic thread asked for the missing order reference, then stopped when the extractor returned malformed JSON for an explicit reference containing Arabic-Indic digits. The hybrid now routes exact, fully recognized order-reference messages and edits through literal rules before contextual extraction. These changes used development runs before the C/D/E/F replay.

All four workflows use their own accumulated state and share the same slot interpreter, policy, drafting service and restoration checks.

| Condition | Detector |
| --- | --- |
| A | Well-prompted base extractor, current-turn task |
| B | Adapted extractor, identical current-turn task |
| C | Adapted hybrid gateway |
| D | Base hybrid gateway |
| E | Presidio with English spaCy and Arabic CAMeL NER plus structured domain rules |
| F | Rules-only detector |

Condition E uses a separate CPU package environment to protect the Qwen dependencies. Unsupported or unavailable recognizers are reported; another detector is never substituted and called E. An explicitly named gold-span oracle (O) is optional diagnostic work only.

### Verified full-system results (100 cases per condition)

| Condition | Typed-span precision | Typed-span recall | Typed-span micro F1 | Correct turn actions | Structural case passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| C · Adapted hybrid | 81.97% | 47.47% | 60.12% | 6/180 | 0/100 |
| D · Base hybrid | 81.45% | 31.96% | 45.91% | 6/180 | 0/100 |
| E · Presidio, spaCy and CAMeL | 74.65% | 33.54% | 46.29% | 6/180 | 0/100 |
| F · Rules only | 98.48% | 20.57% | 34.03% | 6/180 | 0/100 |

C improved overall typed-span micro F1 by 14.21 percentage points over D. E had the highest Arabic micro F1 among the four workflows at 49.45%, compared with 33.92% for C. Every case entered review on the first turn. Across all workflows, the six correctly classified review turns were the only action matches, and all 124 draft-eligible turns per condition remained unreleased. The zero external calls leave an empty sample for measuring benchmark draft utility and leakage per call.

The adapted Arabic development thread completed four turns and restored three live drafts. The English development thread in the same export asked for the missing reference and stopped on a hosted HTTP 400 at turn two. The completed run reused the previously measured C, D and F traces byte for byte. The frozen hashes, evaluator hashes and all 720 replayed turns were independently verified. See the [aggregate full-system evidence](verification/verified_full_system_evidence.json).

The full runner checkpoints whole cases and pauses on a free-tier budget or account/quota blocker. Resume from the prior ZIP using the **same** code, model revision, adapter, benchmark, and endpoint. Preallocated 100-case totals are not measured results. The comparison report reports actual completed denominators and error counts, typed span metrics, provisional structural thread results, privacy checks and latency. Live semantic draft utility requires two genuine blinded human reviews. Only their agreed/adjudicated flags are imported into the frozen scoring rules. Reviewers fill separate copies of `review_blinded.tsv` using yes/no for usefulness, invented facts and wrong restoration. Keep `review_key.json` separate until review is complete. No human comments or identifiers are required in published aggregate metrics.

Use `python finalize_reviewed_scores.py --help` for importing the two independent reviews. The fixture mode is an offline engineering fallback and is not live-model evidence.

## 3. Run the local demonstration (Windows)

The course recording uses the trained local Qwen3 hybrid extractor and a local policy template for drafting. The app shows the protected ticket and the locally restored reply.

Open PowerShell in the directory containing `app.py`. The example below uses Python 3.13 and the official CPU PyTorch build. Python 3.11 or 3.12 can also be used. For a supported NVIDIA GPU, use the matching official CUDA PyTorch build.

```powershell
py -3.13 -m venv .venv
$nlpPython = ".\.venv\Scripts\python.exe"
& $nlpPython -m pip install --upgrade pip
& $nlpPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $nlpPython -m pip install -r requirements-model.txt -r requirements-ui.txt
& $nlpPython setup_local_demo.py --training-zip "C:\path\to\verified_training_archive.zip"
.\Start-Local-Demo.ps1 -Offline
```

The setup uses the verified training archive and downloads the pinned base model into `models/qwen3-1.7b`. After setup, the offline launcher reads the base weights and adapter from disk.

If PowerShell blocks the launcher, run Streamlit directly from the same PowerShell window.

```powershell
$nlpPython = ".\.venv\Scripts\python.exe"
$env:NLP_GATEWAY_MODEL_DIR = (Resolve-Path ".\models\qwen3-1.7b").Path
$env:NLP_GATEWAY_ADAPTER_DIR = (Resolve-Path ".\models\adapter").Path
$env:NLP_GATEWAY_DRAFT_MODE = "offline"
& $nlpPython -m streamlit run app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit. Confirm the **Local Qwen hybrid** caption and the **External call attempts** counter at zero. For a short English walkthrough, submit `The delivery is late.` as a customer. Supply `The order reference is DEMO-6087.` in the same ticket when the clarification appears. The protected view shows the order placeholder. The restored view shows the order reference in the local reply.

For an Arabic walkthrough, start a new ticket with Arabic selected. Submit `التوصيل تأخر.` and then `رقم الطلب DEMO-٨١٧٥.` as two customer messages. The restored reply retains the reference with its original Arabic-Indic digits. The detector marked the ordinary delay sentence as an address in the observed rehearsal.

The Windows CPU rehearsal measured 37.54 s for the short English opening request. The English and Arabic order-reference follow-ups each took 0.04 s. The app made zero external calls in the offline rehearsals. Processing time varies with the machine and the message.

### Optional hosted drafting for development

Run `.\Start-Local-Demo.ps1` to enable the optional Groq connector. The launcher prompts for the key in PowerShell. To launch directly, set the same local model paths as above, select `groq` as the draft mode, and enter the key in a hidden prompt.

```powershell
$env:NLP_GATEWAY_DRAFT_MODE = "groq"
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Groq API key (hidden)" -AsSecureString)).Password
try {
    & $nlpPython -m streamlit run app.py --server.address 127.0.0.1
} finally {
    Remove-Item Env:GROQ_API_KEY -ErrorAction SilentlyContinue
}
```

### Rules-only development preview

```powershell
python preview.py --language en
python preview.py --language ar
python -m unittest discover -s tests -v
python -m gateway.safety
```

## 4. Published adapter and reproduction

The trained QLoRA adapter and its model card are available on [Hugging Face](https://huggingface.co/F1k80/nlp-gateway-qwen3-1.7b-pii-lora).

The successful optimizer run is now verified. The helper verifies the archive and builds the release PEFT adapter with a model card populated only by recorded training and A/B measurement evidence, normalizes the base-model path to the pinned Hub revision, and excludes raw records and pickle files:

```powershell
python publish_adapter.py --training-zip "C:\path\to\nlp_gateway_training_...zip"
```

The published package contains the adapter, tokenizer configuration and measured evidence. The adapter SHA-256 is `761dc90072c76aba7068e35851f3fc6126a041fa19b57530208dd4c4ec7b0492`. The helper's optional `--publish --repo-id USER/MODEL` option uses `HF_TOKEN` from the local environment.

## References and constraints

- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization).
- [Groq supported models](https://console.groq.com/docs/models), [rate limits](https://console.groq.com/docs/rate-limits), [structured responses](https://console.groq.com/docs/structured-outputs), [data controls](https://console.groq.com/docs/your-data).
- [Presidio analyzer](https://microsoft.github.io/presidio/analyzer/), [CAMeL NER](https://camel-tools.readthedocs.io/en/stable/api/ner.html).
- The final course submission provides the report PDF and recorded local demo alongside the GitHub and Hugging Face links.
