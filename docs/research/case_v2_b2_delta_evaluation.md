# CASE-V2 B2 — Adjacent-delta ablation evaluation

## Research question

Does adjacent-step temporal supervision improve genuine
future valence/arousal change prediction, beyond changes
to pooled absolute emotion-estimation accuracy?

## Compared checkpoints

Baseline: controlled V2 B2, three-epoch training,
best checkpoint epoch 2.

Intervention: same V2 B2, same training protocol,
lambda_delta=1.0, best checkpoint epoch 1.

## Dataset

CASE Fold-1 validation, participants 1-5,
7,100 matched temporal windows.

Sealed participants 26-30 are not accessed.

## Measures

Absolute recognition/forecasting MSE and CCC.

Recognition-hold baseline comparison.

First-future-step-relative change CCC.

Adjacent-step change CCC and MSE.

Adjacent-step MSE versus zero-change prediction.

Within-horizon predicted/true trajectory SD ratio.

Per-subject and per-horizon forecast metrics.

## Evaluation principle

The same existing full-validation evaluator is used
for both frozen checkpoints.

The adjacent-step metrics are captured during its
inference pass.

Validation objective must reproduce each checkpoint's
recorded selected-epoch objective.

## Important limitations

Single development fold and seed.

GPU kernels are not guaranteed bitwise deterministic.

Overlapping windows are correlated.

Full-recording physiological normalization is noncausal.

Validation was used for checkpoint selection.

No independent final test has been conducted.

Increased trajectory variation by itself is not evidence
of correctly predicted future emotion dynamics.
