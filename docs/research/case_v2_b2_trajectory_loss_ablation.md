# CASE-V2 B2 — Trajectory-aware loss ablation

## Research question

Can explicitly supervising adjacent future-emotion changes
improve 10-second VA forecast dynamics while retaining
absolute emotion estimation accuracy?

## Control

Existing controlled V2 B2 checkpoint:
runs/case_v2/controlled_b2/training/v2/fold_01/
20261204_221223_151542

Best validation combined MSE: 0.7409176887.
Selected epoch: 2.

## Intervention

Original loss:
  recognition valence/arousal MSE
  + forecast valence/arousal MSE.

New loss:
  original loss
  + 1.0 * sum over valence/arousal of
    mean squared adjacent-step change error.

No change to the B2 model, waveform encoder, fusion,
forecasting head or optimizer configuration.

The added term is computed only from training labels
during optimization, never supplied as model input.

## Dataset and training

- CASE development participants 1-25
- Train participants 6-25
- Validation participants 1-5
- 28,400 matched training windows
- 7,100 matched validation windows
- 20 forecast steps at 2 Hz
- Three epochs, batch size eight, seed 42
- Same deterministic training batches as baseline
- Same scheduler, optimizer and clipping

## Model selection

Retain the original absolute four-channel global
validation MSE for checkpoint selection.

No validation-only delta-loss tuning is performed.

## Required evaluation

- Absolute recognition and forecasting MSE/CCC
- Forecast-minus-recognition-hold MSE
- Future-change CCC
- Predicted/true within-horizon SD ratio
- Per-participant MSE/CCC
- Horizon-wise forecast metrics

## Limitations

This is a one-fold, one-seed exploratory ablation.

Adjacent-step targets may have low amplitude.
Increasing loss weight could introduce noise or
oscillatory predictions without adding forecast skill.

Full-subject physiological normalization is noncausal.

Validation is used for model selection.

Sealed participants 26-30 remain untouched.
