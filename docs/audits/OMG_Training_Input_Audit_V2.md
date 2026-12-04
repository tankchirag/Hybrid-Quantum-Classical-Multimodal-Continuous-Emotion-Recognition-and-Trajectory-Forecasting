# OMG Phase 2 — V2 Training-Input Audit

**Date:** 2026-12-04  
**Artifact:** `omg_native_va_windows_full_dev_candidate_v2`  
**Audit implementation:** `tools/audit/audit_omg_training_inputs.py`  
**Machine-readable report:** `reports/omg_training_input_audit_v2.json`  
**Result:** PASS — Development integration validation

## Dataset and temporal settings

- Development training: 1,517 windows
- Internal validation: 345 windows
- Observation history: 10 steps at 2 Hz
- Forecast horizon: 10 steps at 2 Hz
- Input features: video 512D, audio 768D, text 384D
- Ground-truth VA history inputs: disabled
- Targets: retrospective native OMG utterance-level VA annotations

## Observation-mask audit

| Modality | Train missing positions | Validation missing positions |
|---|---:|---:|
| Video | 1,749 | 156 |
| Audio | 0 | 0 |
| Text | 105 | 45 |

The audit successfully loaded and adapted every development window, preserving modality observation masks in the CASE-style batch interface.

## Scientific status

The dataset-loader and batch-adapter contracts passed.

This audit does not establish that the downstream B1, B2, B3 or QSAL architectures handle missing observations correctly throughout their forward passes.

The original held-out local-test data was not used.

The feature-extractor checkpoint provenance and final benchmark approval remain outstanding.

**Conclusion:** V2 window data is ready for model-integration testing, but not yet for approved benchmark training.