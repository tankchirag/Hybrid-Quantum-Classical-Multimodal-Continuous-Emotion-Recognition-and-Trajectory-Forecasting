# OMG full-duration cache integrity audit — schema correction and observed evidence

**Date:** 2026-12-04  
**Scope:** `datasets/omg_feature_cache_full_dev_v1`, source-disjoint candidate-v1 assignments.  
**Status:** Observed audit has a **single verifier-schema defect**; integrity is **pending corrected rerun**, and pretrained-encoder provenance remains a separate unresolved gate.

## Observed from Windows execution (before correction)

| Check | Observed |
|---|---|
| Manifest rows / NPZ on disk | 84 / 84 |
| Train / validation sequences | 65 / 19 |
| Train / validation distinct sources | 60 / 15 |
| Total distinct development sources | 75 |
| Source overlap between development train and validation | 0 |
| Train / validation time steps | 13,060 / 3,696 |
| Successfully SHA-256 verified files | 84 |
| Arrays present in every NPZ | `times`, `video_features`, `video_mask`, `audio_features`, `audio_mask`, `text_features`, `text_mask` |
| Feature widths | video 512; audio 768; text 384 |
| Mask valid fractions | video 0.66794; audio 0.77125; text 0.92612 |
| Audit result before correction | `FAIL_OR_SCHEMA_REVIEW_REQUIRED`, one issue |

**Root cause of one reported issue:** the final verifier check required literal `video`, `audio`, `text` keys even though actual cache files use `video_features`, `audio_features`, `text_features`. The preceding array inventory showed each of those keys 84 times. The source-candidate parser also needed to accept quarantined `assigned_partition: excluded` entries without permitting excluded sources in the cache; that earlier fix passed seven tests.

## Audit correction, not a feature-cache mutation

`tools/audit/audit_omg_full_cache.py` now recognizes both the actual `*_features` schema and the original synthetic fixture schema. It validates *every individual NPZ* for mandatory modality features and corresponding masks, exact expected feature shapes, finite values, one recognized time vector, chronological ordering, and consistency of time-grid endpoints with manifest metadata. Existing SHA-256, path traversal, candidate source assignment and train/validation source-leakage checks remain active. `tests/test_omg_full_cache_audit.py` includes ten tests, all passed locally on synthetic fixtures, including excluded-source, corrupt-file, missing-mask, invalid-feature-width and actual-cache-key cases.

**Important:** this patch has not itself executed on the user's actual 84-file Windows cache. A new complete audit output is needed before changing this document status to `PASS`.

## Required follow-up verification

Run:

```powershell
python -m unittest discover -s tests -p test_omg_full_cache_audit.py -v
if ($LASTEXITCODE -ne 0) { throw 'Cache audit test failure' }
python -m tools.audit.audit_omg_full_cache `
    --cache datasets/omg_feature_cache_full_dev_v1 `
    --source-split-candidate datasets/manifests/omg/candidate_v1/source_split_candidate.csv
if ($LASTEXITCODE -ne 0) { throw 'Full OMG cache audit is not PASS' }
```

The manifest status string `feature_cache_pilot_not_training_manifest` is a historical artifact of the extraction software and is **not proof that the generated full-duration embeddings are unusable**; training readiness instead depends on validated artifacts and a correct full-window manifest.

## Additional scientific gates

1. Verify Wav2Vec2 positional convolution parameter restoration from the actual pretrained checkpoint, following the original newly-initialized weights warning, as well as AffectNet checkpoint provenance.
2. Generate **source-disjoint development-only** full-duration native utterance-span VA windows with the existing window builder, preserving provisional T=10, H=10, K_input=0, stride=1 and masks; no local test.
3. Implement and verify CASE-equivalent OMG configuration controls consumed by model/training code, without duplicating models or modifying CASE.
4. Begin matched, monitored full development training only after these gates, recording per-VA and per-horizon metrics, source-group outcomes and checkpoint selection criteria.

**Git policy:** commit audit source, tests and this report. Do not commit generated NPZ files, raw media, checkpoint weights or cache directories.
