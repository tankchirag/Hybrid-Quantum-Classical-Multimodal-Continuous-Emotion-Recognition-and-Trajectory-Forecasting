# Phase 2B-7: Source A/V Stream-Clock and Sampled Boundary-Decode Audit

## Scope

This read-only second-level integrity audit uses the **existing** Phase 2B-2
`reports/omg_utterance_media_eligibility.csv` and recovered local media. It
complements `datasets/preprocessing/omg/media_verification.py`; it does not
replace its source verification, modify annotations, build manifests or alter
any upstream `temporal_alignment_verified` field.

The implementation lives in `datasets/preprocessing/omg/media_temporal_integrity.py`
under the existing preprocessing package and is executed through
`tools/media/audit_omg_media_timing.py`. Settings are in the single
`configs/datasets/omg.yaml` file.

## Checks

- Stable `sample_id`, finite utterance intervals, source-to-file identity
  consistency within the existing eligibility table.
- `ffprobe` format duration, video and audio stream start timestamps and
  their absolute difference; flag offsets above the configured tolerance.
- For each eligible source, deterministically sample the first, interior and
  last eligible utterance (or fewer if the source has fewer). Seek and attempt
  short dual-stream FFmpeg decoding inside each sampled utterance.
- Record unresolved or failed checks without deleting source rows.

## Not proved by this audit

The stream clocks may agree even if the recovered YouTube file has a different
edit, leading title, inserted advertisement or different dialogue. A successful
FFmpeg command may also return without proving that the desired face or spoken
words were present. Thus **zero sources are declared content-aligned by this
stage**. A separate content/ASR/manual reference check is required before
claiming annotation-to-source semantic correspondence.

## Execution

```powershell
python -m unittest discover -s tests -p "test_omg_media_temporal_integrity.py" -v
python -m tools.media.audit_omg_media_timing --config configs/datasets/omg.yaml --eligibility-csv reports/omg_utterance_media_eligibility.csv --reports-dir reports
```

Persistent outputs (within existing `reports/`):

- `omg_media_timing_sources.csv` — source-level stream clock/decode status;
- `omg_media_timing_sampled_utterances.csv` — sampled intervals and results;
- `omg_media_timing_summary.json` — compact provenance/aggregate summary.

Commit the code, tests, central YAML and protocol after real-data review;
keep large raw media outside Git. Save the JSON report and the short sampled
ledger in durable storage with its input hashes.
