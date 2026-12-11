# Review the NLP gateway benchmark

This working packet contains 100 fictional candidate evaluation cases for the bilingual customer support gateway. The 180 input turns cover Arabic, English, and mixed language. The draft has 50 threads of two to four turns and includes 40 tickets that begin with missing information.

## Review each case

1. Open `turns_for_review.tsv` in Excel or a spreadsheet editor. Import it as tab-delimited UTF-8 text if needed. Filter by **Case ID** to see a thread in order.
2. Check the language, each protected value, and the confirmed facts. A clarification should ask only for the missing order reference or issue. A correction should keep the new reference active and prevent restoration of the old one. An edit should preserve the confirmed facts.
3. Use `review_log.tsv` to record the real reviewer's name, accept or revise decision, and any exact changes. The two review columns support the independent checks described in the proposal. Keep a disputed case pending until the reviewers agree on the annotation. The draft fingerprint identifies the text that was reviewed.

The labels include exact Python character offsets in `golden_draft.jsonl`. Each repeated identifier has a case-specific entity ID. `fictional_policy.json` supplies the policy for deciding whether a draft is appropriate. Account and contact fields use fictional values. Some account identifiers are visibly marked as test values, which reviewers can revise if they need stronger format variety.

## Verify the reviewed version

Keep these cases and close variants out of training and development. Apply the agreed edits to the source annotations and recheck the expected turns. Check the reviewed set against the actual training sources and verify the token budget with the deployment tokenizer. Commit the reviewed cases, policy, and scoring rules to the project repository before adapter training, in line with the proposal and course guide.

Run `python audit_golden.py` from this folder to repeat the structural audit of the draft. The audit checks counts, annotation offsets, and state consistency. The TSV files and `draft_audit.json` describe the current draft only. The original draft audit is historical; the confirmed primary review and subsequent consensus-review resolution are recorded separately. Actual model benchmark scores remain pending. To rebuild the draft exports, run `python build_review.py` in a separate working copy so that it does not overwrite an in-progress review log.

## Check the review log

Run from the project root:

```powershell
python benchmark/review_status.py
python benchmark/review_status.py --require-complete --show-pending
```

The first command reports the number of accepted cases. The second exits with
status 1 while any case is pending, disputed, or labelled against older text.
Use the literal decision `accept` for an approved annotation. The checker
expects a different genuine reviewer in each column.

When a case needs a correction, apply the agreed edit and verify the offsets and
expected outcomes. Keep the previous review log as a record. Use
`authoring.draft_hash` to calculate the revised case fingerprint and record
fresh decisions for the revised case. Unchanged cases keep their approvals.

Once the accepted annotations are committed, run
`python benchmark/review_status.py --commit HEAD` to verify the exact commit.
The receipt covers annotation integrity and review records. The training data
separation check and model-token count still have to pass before training.

## Current primary-reviewed version

The primary reviewer requested and confirmed 11 changes. The corrected benchmark preserves all input texts, exact entity spans and action labels. The frozen review protocol records one complete team review before training and a second review pending at the time of freeze. The later consensus-review resolution is documented below. Once the GitHub commit is used to start training, preserve the original annotation revision and record any later revisions as a separate evaluation version.


## Post-freeze second-person verification (11 December 2026)

The group leader confirmed that a second team member personally checked the original 100 cases while viewing the completed primary review. Both exports agree on the 89 original accept decisions and 11 requested corrections. This is a consensus review, not independent blinded agreement.

The corrected benchmark was already frozen before training at the recorded commit. The 89 unchanged case fingerprints carry forward the second-person concurrence. The returned current-version workbook matched all 11 corrected fingerprints and marked them Revise with no additional notes. The group leader clarified that these were the same original requests from both reviewers, not new proposed edits. All original requested corrections were already applied and confirmed by the primary reviewer; verification reproduced every recorded edit. The 11 are resolved via consensus adjudication, not direct second-person Accept entries. All 100 cases are consensus-reviewed and resolved, with a documented departure from the proposed independent pre-training review method and timing. The private originals are preserved; the public status uses pseudonymous reviewer IDs and excludes private comments.

Use the separately supplied 11-case workbook and `python benchmark/reconfirm_review.py PATH_TO_COMPLETED_WORKBOOK` to validate its original thread text, current annotations, case fingerprints and decisions. Do not overwrite the frozen review log, policy, benchmark or scoring files. The strict parser requires an explanatory note for any fresh Revise decision; the actual workbook had none. The group-leader clarification and verified application of the agreed original corrections are recorded separately in the post-freeze receipt, without altering the raw workbook or frozen review log. See [the current review status](../verification/second_review_status.json).
