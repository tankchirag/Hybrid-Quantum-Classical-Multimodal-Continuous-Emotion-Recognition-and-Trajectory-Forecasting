# Phase 2B-8 — Sampled audio/visual and transcript correspondence review

## Scope

This **human review protocol** consumes the already generated Phase 2B-7 sampled
intervals and the existing transcript-enriched canonical metadata and media
eligibility table. It **does not** create new model windows or modify upstream
metadata, target reconstruction, dataset splits, or training configurations.

## Run (Windows PowerShell, repository root)

```powershell
python -m tools.media.review_omg_content_alignment `
    --sampled-csv reports/omg_media_timing_sampled_utterances.csv `
    --enriched-csv reports/omg_canonical_metadata_with_transcripts.csv `
    --eligibility-csv reports/omg_utterance_media_eligibility.csv `
    --reports-dir reports
```

Outputs: `omg_content_alignment_review_queue.csv`,
`omg_content_alignment_decisions_template.csv`, and
`omg_content_alignment_review_summary.json` in `reports/`.
The reviewer queue is sorted by source and annotated start time. It contains
paths and transcript content and should stay **local/protected** (ignored by Git).
The template is **never overwritten** on reruns, to preserve annotations.

## Manual procedure

For each sampled row, inspect the existing local media at its annotated
start/end times (for example with FFplay or a video player); listen to the spoken
content and compare against the expected utterance transcript. The official
transcript may differ from actual words owing to ASR errors; record uncertain
cases honestly. Also check that face/speaker and source video appear to match
and that the scene appears correctly timed. Do not alter source files.

Reviewer records separate values for:

- `source_identity_review` — correct source media appears to correspond
- `audio_transcript_review` — spoken content plausibly matches utterance text
- `video_timing_review` — video content corresponds at the annotated interval

Each value is exactly `unreviewed`, `match`, `mismatch`, or `uncertain`.
Record `reviewer`, `review_date` and evidence notes. Use a copy of the template
as `reports/omg_content_alignment_decisions.csv`; preserve the source template.
Recompute summary only after entering independent decisions:

```powershell
python -m tools.media.review_omg_content_alignment `
    --decisions-csv reports/omg_content_alignment_decisions.csv
```

**Do not place reviewer-made transcripts, local media paths or clips in public Git.**
For thesis evidence, retain a sanitized summary with cryptographic hashes and
reference to protected internal decision records.

## Scientific limits

- Successful FFmpeg decoding and metadata clocks are **not** semantic alignment.
- Three verified examples per source (at most) never prove the rest of the source.
- This sampled check does not establish word-level transcript time alignment.
- A fully matched sample is evidence for **that sampled utterance only**.
- Original `temporal_alignment_verified` must remain `false` until a separate
  fully specified alignment policy is actually implemented and justified.
- Text representing the complete utterance becomes available **at the utterance
  end**, never at its beginning, for causal forecasting.
- CASE and B1/B2/B3/QSAL model code are unchanged by this stage.
