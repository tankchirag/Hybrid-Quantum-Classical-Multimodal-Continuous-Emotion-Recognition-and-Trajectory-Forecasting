# CASE-V1/V2 — Controlled B2 checkpoint evaluation

## Research question

Under the same development-fold training protocol,
does waveform-based physiological representation improve:

1. Absolute valence/arousal estimation?
2. Genuine future-emotion trajectory forecasting?
3. Subject-independent generalization?

## Training protocol

- Train: CASE subjects 6-25
- Validation: subjects 1-5
- Matched windows: 28,400 train, 7,100 validation
- Seed: 42
- Epoch budget: 3
- Batch size: 8
- Dropout: 0.15
- Optimizer: AdamW, LR 1e-4
- Selection: lowest combined validation MSE
- Same deterministic window-key batch schedule

## Source runs

V1 controlled checkpoint: GPU job 12205, epoch 1.

V2 controlled checkpoint: GPU job 12206, epoch 2.

These are independently selected checkpoints.
The selection procedure is identical but selected epochs differ.

## Evaluation

Reuse the existing V1 matched-window evaluator and V2
checkpoint evaluator. Do not retrain.

For each model calculate:

- Recognition and forecasting CCC/MSE
- Model-recognition-hold baseline
- Forecast minus recognition-hold MSE
- Within-horizon future-change CCC
- Per-window predicted/true trajectory SD ratio
- Per-subject results
- Horizon-wise results from 0.5 to 10 seconds

## Limitations

This is one development fold and one random seed.

The models have different physiological encoder designs
and parameter counts.

Full-subject physiological normalization contains
future-recording information, limiting online causal claims.

Overlapping windows are not independent samples.

The selected validation checkpoint scores are not an
independent final test evaluation.

Do not access sealed CASE subjects 26-30.

## Decision rule

Do not claim successful trajectory forecasting on the basis
of pooled CCC alone.

Inspect within-horizon change CCC and improvement over
recognition hold before choosing any forecasting intervention.
