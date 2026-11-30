# Phase 2B-2 — OMG Source-Media Basic Verification Protocol

## Scope

Read-only verification of recovered *source-level* media files. Uses canonical train/validation annotations and the exact source-ID file naming convention established by `media_recovery.py`.

## Entry point

```powershell
python -m tools.media.verify_omg_media `
  --canonical-csv reports/omg_canonical_metadata.csv `
  --media-root "D:\Datasets\OMG_media" `
  --reports-dir reports
```

## Outputs

- `reports/omg_media_verification.csv`: one row per canonical source, with file match status, streams, media duration, max annotation endpoint, first-five-second decode result, and disposition.
- `reports/omg_media_verification_summary.json`: aggregate counts, suitable for a small Git report.

CSV outputs may be ignored by the repository's general `*.csv` rule. Media remains outside Git.

## Verified status meaning

`basic_verified` requires: exactly one matched media file; valid positive FFprobe format duration; video and audio streams; successful first-five-second FFmpeg decode; and max annotation end not greater than media duration (within 1 ms). `missing`, `ambiguous_files`, `probe_failed`, `missing_required_stream`, `decode_failed`, and `annotation_out_of_duration` remain separate.

**Limitations:** A five-second decode does not prove entire-file decodability. Duration coverage does not prove that the *content* at those times matches OMG annotations. Timestamp semantics and cross-partition audiovisual content overlap still need separate verification. The full experiment requires an explicit source-independent evaluation policy. No automatic sample exclusion, repartitioning, download, conversion or feature extraction is performed here.

## Regression tests

```powershell
python -m unittest discover -s tests -p 'test_omg_media_verification.py' -v
```

The tests mock FFprobe and FFmpeg and do not require external media.
