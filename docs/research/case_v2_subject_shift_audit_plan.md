# CASE-V2 — Participant Distribution-Shift Audit

## Objective

Investigate whether held-out subjects 1–5 show unusual physiological
or affect-label distributions relative to training subjects 6–25.

This follows the validated CASE-V2 B2 Fold 1 experiment and frozen
checkpoint diagnostics, including the severe Subject 1 valence error.

## Inputs

- Existing CASE-V2 preprocessing subject_summary.csv
- Eight physiological waveform channels
- Valence and arousal recognition-target statistics

## Method

For each channel and descriptive statistic, calculate the training
cohort median and median absolute deviation (MAD). Report robust
standardized deviations for all five validation participants.

Statistics: mean, standard deviation, 1st percentile, 99th percentile.

Training participants are the reference population. No test subjects
26–30 are read.

## Interpretation

This is a distribution-screening analysis, not a causal explanation
for cross-subject generalisation or forecasting failure.

The source preprocessing audit sampled waveform frames; it is not an
exhaustive raw-signal spectral analysis. The audit cannot establish
whether anti-alias filters were used or whether timing is correct.

The analysis does not retrain, modify checkpoints, or modify datasets.

## Next decision

Review the largest physiological and label-distribution deviations.
Then investigate whether they align with the observed subject-level
recognition and forecasting errors. Perform a separate raw-signal
spectral and normalization audit before changing preprocessing.
