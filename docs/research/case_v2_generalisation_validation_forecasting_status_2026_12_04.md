# CASE generalization, validation loss and forecasting — issue ledger

**Updated:** 2026-12-04 (CASE-V1 results through 2026-11-30; CASE-V2 evidence through SLURM job 12127).  
**Interpretation rule:** An engineering gate passing is **not** proof that a model learning problem has been solved. CASE-V1's 28,560/7,140 split is not exactly CASE-V2's 28,400/7,100 split. Different study populations/window indices and checkpoints MUST NOT be compared as if matched.

## Decision table

| Issue | Historical CASE-V1 evidence | CASE-V2 evidence and current decision |
|---|---|---|
| Unseen-subject generalization | **OPEN / quantified**: original B2 job 9114 (same checkpoint in inference mode) train MSE 0.051453 vs val MSE 0.499872, ratio 9.715. Matched four-method Fold 1 also showed large gaps. | **UNKNOWN / test pending**: 20 tests, manifest checks and GPU smoke demonstrate pipeline execution, not 35,500-window training or unseen-person performance. |
| Validation loss worsens while train improves | **OPEN predictive issue; checkpointing verified**: B2 job 9550 epoch 1 val 0.734507 → epoch 3 val 0.828997 despite train loss 0.2741 → 0.0510. Best checkpoint epoch 1 was selected and independently validated. | **UNKNOWN**: smoke loss (2 validation windows) is not an epoch curve or full-validation MSE. Must collect per-epoch train + full-validation metrics and select best. |
| Absolute affect level prediction | **PARTIAL**: CASE-V1 B1/B2/B3 had moderate pooled held-out CCC on Fold 1, but highly variable across subjects; QSAL lower. | **UNKNOWN** until a full best-checkpoint evaluation. |
| 10-second dynamic forecasting | **OPEN / negative result**: four-method future-change CCC approximately zero; predicted changes much flatter than targets; pooled future-level CCC is insufficient. | **UNKNOWN**, not fixed by restoring 1-kHz waveform morphology; test horizon-wise errors, within-window change CCC/SD, and matched hold/persistence baselines. |
| Temporal alignment/causality | CASE-V1 window indexing audited; raw physiology–annotation clock/latency remains unverified. | CASE-V2 waveform frame is causal and prevents cross-video borrowing; source-level delay/normalization caveats still need separate investigation. |
| Evaluation validity / leakage guard | CASE-V1 H0 primary protocol excludes privileged annotated VA history; five-fold B2 and matched four-method Fold 1 evaluated independently. | **PASS for Fold 1 contract**: subjects 6–25 vs 1–5, 26–30 sealed; `no_privileged_history=true`; first-window exclusion. More folds pending. |

## Historical CASE-V1 matched four-method Fold 1, full evaluation (30 Nov record §15)

**Protocol:** 3 epochs, 28,560 training / 7,140 validation windows, 20/5 participant-disjoint Fold 1, eight physiology channels, 120 input steps, 20 future steps, no annotation history, best full-validation checkpoint; job `9673` independent full-evaluation audit. **These are CASE-V1, not V2 model results.**

| Method | Best epoch | Train combined MSE (eval mode) | Validation combined MSE (eval mode) | Forecast-change CCC (V / A) |
|---|---:|---:|---:|---|
| B1 | 3 | 0.046124 | 0.731310 | 0.008156 / 0.001995 |
| B2 | 1 | 0.126498 | 0.734507 | -0.000322 / -0.000056 |
| B3 | 1 | 0.197332 | **0.680328** | -0.000010 / 0.000320 |
| QSAL | 1 | 0.236632 | 0.880709 | 0.000350 / -0.000252 |

- B3 has the lowest aggregate validation level-MSE in that **one short-budget fold**; that does not establish a quantum advantage, full five-fold ranking, or superior dynamic anticipation.
- The ground-truth future-change SD was V **0.069787**, A **0.098752**; CASE-V1 B2 predicted-change SD was V **0.002628**, A **0.002478**—roughly **3.77% / 2.51%** of target variation. B3 and QSAL were even flatter on this measure. Forecasting beat recognition-hold in only **3 of 8** model-by-channel MSE tests.
- The residual H0 B2 variant improved combined MSE by about **0.83%** but made trajectory amplitude worse; do not repeat it unchanged as a proposed solution. Ridge physiology-to-change probes were weak (best 10-second arousal dynamic-32: **+3.6%** delta-MSE improvement against zero-change; change CCC **0.0593**), and do not prove future changes are impossible to predict.
- Original standalone B2 grouped five-fold CV completed historically (mean best validation combined MSE **0.515988 ± 0.142375**), but the **matched four-method five-fold study remains incomplete** (only Fold 1) and must not be presented as complete.

## CASE-V2 smoke metric interpretation (SLURM job 12127)

| Measure | Observed | Interpretation |
|---|---:|---|
| Smoke train combined loss | 1.581456 | Tiny bounded optimizer check; not a trained model curve. |
| Smoke val combined loss | 1.598491 | Only two validation windows; **cannot compare** with CASE-V1 0.734507. |
| Val recognition CCC V / A | 0.0003 / 0.0001 | Two windows; no scientific inference. |
| Val forecast CCC V / A | -0.0076 / 0.0044 | 40 flattened future timepoints; still only two independent windows. |
| Model output | `SMOKE_PASS`, no checkpoints | Successful integration, **not** trained/validated comparative performance. |

## Pre-registered criteria for claiming CASE-V2 improvement

1. **Generalization:** Compare CASE-V1 vs CASE-V2 on identical held-out participants and the **same 7,100 eligible validation windows**, with per-subject/global metrics. Report training-set evaluation on identical 28,400 eligible windows; do not interpret a different dataset window count as a model effect.
2. **Validation loss:** Report train-mode loss separately from inference-mode train/validation metrics. Log per-epoch full-validation four-term MSE, recognition/forecast components, and selected checkpoint. If val rises while train falls, report as unresolved generalization deterioration, even if early stopping avoids selecting a worse checkpoint.
3. **Dynamic forecasting:** In addition to future absolute CCC/MSE, test **per-horizon errors**, `prediction[k]-prediction[0]` against true future changes, change CCC and SD ratios. Use model-recognition hold (available without oracle VA) as deployable H0 comparator; label any ground-truth persistence as **oracle diagnostic** (not deployable H0).
4. **Causal validity:** Verify waveform alignment and source-level sensor/annotation synchronization; no sealed subject access, no test-guided tuning; disclose any noncausal retrospective subject normalization if inherited.
5. **Scientific reporting:** State differences in sample-rate representation, waveform encoder parameter count/compute and any different stopping/compute budgets; use repeated grouped folds/seeds where feasible. A lower one-fold MSE alone cannot establish that the generalization or forecasting issues are solved.

## Evidence / source-of-truth

- CASE-V1 investigation record: `CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md`, especially §§4–7 and §15 (dated 29–30 Nov). Existing run artifacts: `runs/case_four_method_cv/`, `runs/case_b2_fixed_mse_stability/`, `runs/case_forecast_feasibility/` in **their corresponding CASE-V1 HPC checkout**.
- CASE-V2: archive provenance + HPC job 12127 stdout/stderr, 20 unit tests and preflight; see `docs/research/case_v2_status_2026_12_04.md`.
- Do not silently overwrite the CASE-V1 historical documentation. This file is a cross-version status companion, not an update to CASE-V1 model weights/results.
