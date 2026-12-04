# CASE-V1/V2 B2 — Subject-level paired analysis

## Objective

Inspect whether the matched Fold-1 validation results are
consistent across held-out participants.

## Evidence

Existing 7,100-window comparison from SLURM job 12200.
No additional model inference or data processing.

## Measures

For each of participants 1–5:

- Recognition MSE and CCC for valence and arousal
- Forecast MSE and CCC
- Recognition-hold baseline MSE and CCC
- V2 minus V1 differences

## Statistical unit

Participant, not window.

Five participants and correlated overlapping windows
limit statistical conclusions.

## Interpretation

This is a historical checkpoint comparison. Differences
cannot be attributed solely to input representation.

## Next experimental stage

Controlled V1/V2 training using aligned budgets,
selection criteria, seeds and common evaluation windows.
