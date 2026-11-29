# CASE-V1 — B2 H2 Predicted-History Experimental Protocol

Status: DESIGN / NOT YET IMPLEMENTED
Dataset: Frozen CASE-V1
Evaluation: Participant-disjoint development folds
Sealed test subjects: 26–30, inaccessible

## Research question

Does a B2 history encoder improve emotion recognition and
20-step forecasting when previous VA values are model predictions
rather than oracle annotations?

## Reference experiments

H0: No emotion history.
H1: Oracle-lagged historical VA, MSE-only.
H1+Delta: Oracle-lagged VA with adjacent-step delta loss.

H1+Delta lambda=10 did not improve Fold 1 trajectory forecasting.
Retain H1 MSE-only as the primary history-enabled reference.

## Outer Fold 1

Training subjects: 6–25.
Validation subjects: 1–5.
Training windows: 28,560.
Validation windows: 7,140.

## Predicted-history protocol

1. Historical VA must be produced by a recognition teacher.
2. For every time s, teacher features must end no later than s.
3. No true historical VA may enter the H2 model at validation.
4. Use subject-disjoint inner cross-fitting for training histories.
5. Train the validation teacher exclusively on outer-training subjects.
6. Historical predictions must carry subject, recording and timestamp.
7. Use explicit context-availability masks or a documented warm-up.
8. Never fill missing predictions using ground-truth VA.
9. Fit any calibration using training subjects only.
10. Preserve input/target provenance and verify feature causality.

## Matched evaluation

Report recognition and forecast MSE, RMSE, MAE, CCC and PCC;
forecast-minus-recognition-hold and forecast-minus-persistence MSE;
within-horizon change CCC; change variability ratio; per-subject
and per-horizon metrics.

Oracle persistence is an H1 information-matched comparator, not
an H2 deployable baseline.

Use the same development folds, target definitions and forecasting
horizon wherever input-context eligibility permits.

## Implementation gate

Do not train teachers until source-time indexing, teacher input
length, window alignment and missing-context handling are verified.

## Reporting

Use experiment-specific report names. Reserve thesis_report.md
for the actual thesis document.
