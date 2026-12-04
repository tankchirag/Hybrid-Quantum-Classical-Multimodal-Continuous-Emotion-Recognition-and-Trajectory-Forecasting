# CASE-V2 preprocessing conformance — evidence and next gate

**Status:** Source inspection complete for the available frozen CASE-V2 source-review archive; HPC cohort statistical audit awaits running `tools/diagnostics/audit_case_v2_preprocessing.py` against the real development dataset.

## Confirmed from available source

- `tools/case_v2/build.py`: processes original author/calibration pipeline; interpolates physiology onto 1-ms grid; selects previous 500 samples ending at each 2-Hz observation timestamp; checks V1 scalar endpoint and original label equivalence. Writes frame tensors once per subject/video.
- `datasets/preprocessing/case_harmonizer.py`: `resample_physiology` uses `np.interp` for the *legacy V1* scalar 2-Hz representation. The inspected path does not implement a dedicated physiological low-pass anti-alias filter before this reduction.
- `tools/case_v2/build.py`: CASE-V2 uses full-subject statistics computed from legacy V1 2-Hz physiology for waveform normalization. This is retrospective full-session normalization, not strict causal online normalization.
- CASE-V2 reuses V1 `label_history` and `y`, unchanged. The V2 exporter does not introduce a new anti-alias filter for 20-to-2-Hz emotion annotations. Existing upstream annotation operations need separate source-specific review before describing them as filtered or unfiltered.
- `models/encoders/waveform_frame_encoder.py`: Conv1d / AvgPool1d / Conv1d / AvgPool1d / Conv1d / adaptive pooling encoder; pooling itself must not be presented as a proven explicit anti-alias stage.
- The current tested B2 implementation replaces sensor encoders but reuses fusion, Transformer, forecasting head and MSE loss.

## Scope of attached executable audit

The audit uses only `processed_v2/sequences`, `processed_v2/reports`, Fold-1 train/validation manifests and **unchanged development V1 targets** (`processed/samples`). It validates a 25-subject, 200-video, 35,500-window development contract; checks frame dimensions, grid, channel order, metadata and exporter report claims; samples frames evenly per video; computes per-subject waveform and label descriptive distributions. Participants 26–30 are never selected. It creates `audit.json` and `subject_summary.csv` inside a new versioned output directory; no existing data or checkpoints are modified.

This is a **dataset integrity and distribution audit**, not a raw-source frequency-response test, neural-network information analysis, test-set evaluation, or causal attribution of model failure. Per-subject distribution differences do not by themselves prove incorrect normalization or explain the poor subject-1 model metrics. Frame sampling captures non-independent windows; interpretation must remain descriptive.

## Execute (HPC login CPU; no SLURM GPU required)

```bash
python -m unittest discover -s tests -p test_case_v2_preprocessing_audit.py -v
python -m tools.diagnostics.audit_case_v2_preprocessing \
  --root /hpc/faststorage/chandrayan/thesis_case_v2/dataset \
  --out runs/case_v2/diagnostics/preprocessing_audit_20261204_v1 \
  --max-frames-per-video 128
```

Run `head -n 25 runs/case_v2/diagnostics/preprocessing_audit_20261204_v1/subject_summary.csv` after completion. Expected return value is PASS; no conclusion should be drawn before the real HPC run.

## Subsequent scientific gates

1. Review Subject 1 against training subjects using waveform/VA distributions and channel-specific scale, considering training-only vs full-subject normalization, without using sealed subjects.
2. Compare physical raw signal and exported frame spectrum/aliases on a controlled development recording; separate physiological anti-alias alternatives from waveform preservation.
3. Evaluate legacy V1 B2 and V2 B2 checkpoints on the common eligible Fold-1 windows; then perform matched optimizer/epoch/seed comparisons if an improvement claim is desired.
4. Investigate temporal-head collapsed change CCC with synthetic targets / decoder-gradient probes before changing the forecasting loss.
5. Only after protocol stabilization, scale to multi-fold four-method comparisons.
