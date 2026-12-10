# CASE-V1 B2 Historical Experiment Recovery

**Recovery date:** 2026-12-06

**Branch:** `archive/case-b2-v1-diagnostics-recovered-20261206`

**Base commit:** `8b0e005`

## Purpose

This branch preserves historical CASE-V1 B2 experiments conducted
while investigating poor cross-subject generalization, increasing
validation loss, and nearly flat VA forecasting trajectories.

These files were recovered from the original B2 worktree's preserved
Git stash after the branch was fast-forwarded to the CASE-V2 baseline.

## Recovered materials

- Two B2 residual-training implementations.
- Four physiological/generalization evaluation and diagnostic scripts.
- Two temporal-forecasting diagnostic tests.
- Six SLURM launchers under `slurm/`.
- Eleven historical launchers under `slurm/archive/case_b2_v1/`.
- One updated historical B2 technical research record.

Total recovered files: 26.

## Validation

- Recovered Python modules passed AST syntax parsing.
- Recovered SLURM scripts passed `bash -n`.
- No model training or scientific validation was rerun.
- Historical launchers may contain outdated paths or dependencies.

## Research interpretation

Historical CASE-V1 experiments led to the waveform-based CASE-V2
investigation.

The current CASE-V2 research reports are:

- `docs/research/CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md`
- `docs/research/case_v2_b2_controlled_ablations_20261206.md`

This archive preserves reproducibility and research provenance.
It does not establish that the historical implementations remain
compatible with the current training pipeline.

## Preservation

The original B2 state remains available at:

`backup/b2-generalisation-pre-v2-update-20261206`

The original uncommitted material remains in the preserved Git stash.

Do not remove the stash until all remaining documentation changes
and historical files have been reviewed.
