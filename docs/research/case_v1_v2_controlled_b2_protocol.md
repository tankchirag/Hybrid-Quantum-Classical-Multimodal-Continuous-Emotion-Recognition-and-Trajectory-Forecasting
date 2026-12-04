# CASE-V1/V2 — Controlled B2 representation experiment

## Experimental question

Does replacing the scalar 2 Hz physiological input
with 500-sample waveform frames improve held-out
participant emotion recognition or forecasting,
under matched training conditions?

## Fold 1

Training participants: 6–25.
Validation participants: 1–5.
Sealed test participants 26–30: excluded.

Training: 28,400 matched windows.
Validation: 7,100 matched windows.

V1 window index zero is excluded from all 200 videos.

## Initial control

- Epochs: 3
- Batch size: 8
- Seed: 42
- Dropout: 0.15
- Learning rate: 1e-4
- Weight decay: 1e-4
- Gradient clipping: 0.5
- No ground-truth emotion history
- Common global-MSE objective and checkpoint selection
- Identical subject-video grouped batch identity schedule

## Required model audit

Report trainable parameter counts separately.

Verify optimizer parameter registration for both models.

Verify same optimizer, scheduler, loss and validation
selection before scheduling full GPU training.

The two encoders have different architectures.
Consequently, this experiment controls the training
protocol but not representational capacity.

## Outcome metrics

Recognition and forecasting MSE/CCC; per-subject
performance; recognition-hold improvement; future-change
CCC; predicted/true within-horizon variation.

## Decision procedure

1. Read-only data and batch-schedule preflight.
2. Model and optimizer smoke validation.
3. Full Fold-1 paired training.
4. Frozen-checkpoint matched-window evaluation.
5. Further folds/seeds only if warranted by the evidence.

A single fold/seed is an exploratory pilot, not a
generalizable significance test.
