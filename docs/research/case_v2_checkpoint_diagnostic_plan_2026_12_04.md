# CASE-V2 B2 checkpoint diagnostic gate — 2026-12-04

## Scope

**Existing trained checkpoint:** `runs/case_v2/b2/fold_01/20261204_155800_999479/best.pt` (SLURM job 12162). This is an evaluation-only gate. Do not retrain, overwrite checkpoints, access participants 26–30, or evaluate with the original CASE-V1-only loader.

## Method

- Instantiate `CaseV2B2` using `protocol.json`'s saved config and restore `model_state_dict` with strict state-dict matching. Fail if best epoch or manifest SHA-256 disagrees.
- Read `CaseV2IndexedDataset` from the existing fast-storage CASE-V2 dataset root; only Fold 1 development train subjects 6–25 and validation subjects 1–5.
- Recompute inference-mode combined global MSE on all 7,100 validation windows and require agreement with the saved `summary.json` value (0.7809099244). This is the first correctness gate.
- Report model-estimated recognition-hold versus 20-step forecast (never use ground-truth recognition as baseline input); per-horizon CCC and MSE, subject-wise metrics, and within-horizon future-change CCC and predicted/true variation.
- For a generalisation-gap estimate, rerun with `DIAG_SPLITS="train validation"`. This yields train and validation scores for the **same frozen checkpoint**, eliminating the flawed comparison between online training loss and frozen-model validation loss.
- Calculate dynamic variability within each individual 20-step forecast; pooled prediction SD is not a suitable flatness measure.

## Limitations

The single Fold 1 model is not five-fold subject-generalisation evidence. The CASE-V1 baseline used 28,560/7,140 windows whereas this V2 uses 28,400/7,100. No direct improvement claim is permitted until an evaluator restricts CASE-V1 to the same eligible windows. Subject-wise metrics are descriptive and overlapping windows are correlated. Performance relative to recognition-hold is a diagnostic of incremental forecast utility, not necessarily causal future-change prediction.

## Repository layout

- Source: `tools/diagnostics/evaluate_case_v2_b2_checkpoint.py`
- Tests: `tests/test_case_v2_checkpoint_diagnostics.py`
- SLURM launcher and logs: `slurm/case_v2_b2_fold1_diagnostics.sbatch`, `slurm/case_v2_diag_<jobid>.{out,err}`
- Outputs: `runs/case_v2/diagnostics/fold01_12162_<jobid>/{diagnostics.json,by_subject.csv,by_horizon.csv}`

This patch has not been run on the live HPC dataset or checkpoint by its author; acceptance requires HPC test, SLURM completion and full-validation MSE match.
