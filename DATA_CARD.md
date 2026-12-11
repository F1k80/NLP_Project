# Extraction data

The project uses six target entity labels covering person names, email addresses, telephone numbers, addresses, support case references and financial identifiers. English, Arabic and mixed-language examples are kept as separate reporting groups.

## Sources and licenses

| Source | Pinned revision | License and use |
| --- | --- | --- |
| [Gretel synthetic PII finance multilingual](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | 7b844d16738527a04264f50214cb426a4cea0897 | Apache 2.0. Selected English extraction windows. |
| [Sitr Arabic PII](https://huggingface.co/datasets/mabahboh/sitr-arabic-pii) | 9635384c7e241c57258ac8db73120deba3f34223 | Apache 2.0. Selected Arabic extraction windows. |
| Project fictional support templates | This repository | 600 programmatically generated candidate messages, including names, repeated references, corrections, missing details and identifier-free edits. |

Source labels are converted individually in gateway/data_sources.py. The window selector retains literal character offsets and excludes unsupported annotations. In English source windows, ordinary annotated company names, dates and times may remain as background. Sitr lacks person-name annotations, which is addressed by the fictional supplement. Individual source text can contain unlabelled identifiers. The six-label extraction scope leaves some other sensitive categories outside this prototype.

## Planned preparation

Two prompt views of the same source item stay in the same partition. The preparation target is 700 English source items, 700 Arabic source items and 540 fictional items for training, giving 3,880 prompt views. The development target is 300 source items from distinct document or template families.

The team reviews a class-aware audit export of 100 prepared items. Automated exact-offset and token-budget validation applies to every item. Individual human review of the fictional supplement remains to be recorded. The recorded preparation produced 2,240 unique source items. The normalized exact/near-duplicate audit excluded three training families matching development items (no recorded golden-test matches), leaving 2,237 unique items: 1,937 training items and 300 development items. This corresponds to 3,874 training views and 600 development views. Final training items by language: Arabic 877, English 880, mixed 180; development: Arabic 140, English 140, mixed 20. The same source-corpus SHA256 was recorded for the blocked attempt and successful run. Detailed measured entity counts and configuration are in [verified_training_evidence.json](verification/verified_training_evidence.json). The training-data audit sample was generated for review, but completed human decisions on that sample are not evidenced by the training archive.

## Independent golden test

The 100-case benchmark includes 180 messages. The primary team reviewer completed all 100 cases and confirmed 11 applied corrections on 10 December, before the freeze. On 11 December the group leader reported that a second member checked all 100 original cases while viewing the completed primary review and agreed with the decisions. The 89 unchanged fingerprints carry the second-person concurrence forward. A returned current-version workbook marked the 11 corrected annotations Revise without additional notes. The group leader clarified that these referred to the same original correction requests. The 11 applied changes were verified and resolved through consensus adjudication, rather than fresh second-person Accept entries. This closes all 100 reviewed cases. This is a shared consensus process rather than independent blinded scoring. The original freeze remains unchanged, and the departure from the proposed pre-training independent-review timing and methodology is documented separately in verification/second_review_status.json. The annotation commit and its GitHub date are verified before optimization. Normalized exact and near-duplicate checks remove conflicting training families without modifying the frozen test.

The prepared data and development cases are used to select model settings. The golden labels are used for integrity verification and final evaluation.
