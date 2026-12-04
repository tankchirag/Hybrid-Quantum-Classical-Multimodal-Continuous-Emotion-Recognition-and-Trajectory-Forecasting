# CASE-V1 vs CASE-V2: Matched B2 Fold-1 Evaluation

## Objective

Compare historical trained B2 checkpoints on the identical 7,100
validation windows represented in the CASE-V2 Fold-1 manifest.

## Models

V1: original 2 Hz scalar physiology, best checkpoint epoch 2.
V2: 500-sample waveform frames, checkpoint epoch 1.

Both: train subjects 6–25, validation subjects 1–5.
Sealed subjects 26–30 remain inaccessible.

## Matching

V2 v1_window_start determines the corresponding V1 NPZ
window index. V1 window zero of each of the 40 validation
videos is excluded.

The evaluation validates unique (subject, video, window)
keys and requires all 7,100 windows to be present.

## Measurements

- Recognition and forecasting CCC/MSE
- Per-participant errors
- Recognition-hold baseline
- Forecast future-change CCC
- Within-window predicted/true trajectory SD
- Errors over the 20 forecast horizons

## Interpretation limitation

This is a matched-window checkpoint comparison, not a fully
controlled representation experiment.

Historical V1 and V2 differ in training epochs, batch size,
dropout and physiological encoder parameterisation.

It cannot isolate the causal effect of waveform preservation.
The next stage must use controlled training protocols.
