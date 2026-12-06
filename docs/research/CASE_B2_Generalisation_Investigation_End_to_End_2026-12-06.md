# CASE B2 generalization, validation and forecasting: end-to-end investigation and evidence record

**Project:** Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting  
**Scope:** CASE Phase 1, classical B2 (concatenation fusion), with related B1/B3/QSAL controls  
**Record date:** 2026-12-06  
**Scientific status:** Completed investigations and controlled ablations; **the original generalization and trajectory-forecasting objectives are not yet solved**  
**Provenance:** Consolidated from the supplied 2026-11-25 and 2026-11-28/30 audit records and the December 2026 job logs and frozen evaluations shared in the conversation. Paths listed below are paths on the THI HPC/repository, **not files independently accessed on that HPC by the author of this consolidation**. Re-check each path and artifact hash before final thesis submission.

> **Decision in one paragraph:** We improved evaluation validity, reproducibility, input representation and selected checkpoint accuracy. On CASE-V2 Fold 1, separately optimized recognition reduced recognition MSE by **13.0%** and separately optimized forecasting reduced absolute future-level MSE by **8.64%**, relative to the original joint four-layer B2 checkpoint. However, **no completed three-epoch CASE-V2 experiment shows training and held-out validation error continuously decreasing together**; held-out validation generally improves early and then worsens. **No CASE-V2 neural model yet demonstrates meaningful prediction of future VA *changes***, even where absolute future levels have moderately strong CCC. Robust generalization across participants, folds, seeds and strictly causal online preprocessing is **not established**. Do not equate protocol correctness with a solved prediction problem.

---

## 1. Original task and why the investigation began

The original goal was not merely to obtain a low training loss. B2 was supposed to learn physiologically grounded **recognition of current valence/arousal** and **20-step (10 s) future valence/arousal trajectories** that transfer to unseen CASE participants. The original symptom set was: substantial train–validation discrepancy; validation error increasing while training loss decreased; variable performance between subjects; deceptively reasonable future-level CCC with nearly constant predicted future trajectories. Separate labels and targets remained necessary for scientific assessment of each task.

**Important distinction:** (i) *recognition* predicts current VA; (ii) *absolute future-level estimation* predicts VA values at future steps; (iii) *trajectory forecasting* predicts the direction and magnitude of changes within the future horizon. Good (ii) does **not** establish (iii).

The chronology has two materially different protocols. **CASE-V1** used a 2 Hz scalar/channel sequence with **120 historical samples, eight channels, 20 future steps**, 28,560 training / 7,140 validation windows on Fold 1. **CASE-V2** uses high-rate physiological waveform-preserving inputs and indexed windows, **28,400 training / 7,100 validation windows** on the controlled Fold 1. They are **not interchangeable**; never pool their MSE values as if they were identical dataset exports.

## 2. Bottom-line research-objective status

| Research question / goal | Outcome as of 2026-12-06 | Evidence / qualification |
|---|---|---|
| Correct grouped validation, target alignment, checkpoint selection and reproducible train schedule | **Largely implemented and verified for studied pipelines** | Participant-disjoint manifests; recognition at last observed step; four-term global full-validation MSE in joint B2; selected checkpoints reproduced by frozen inference; V2 schedule hashes recorded |
| Detect true generalization gap rather than train-mode/eval-mode mismatch | **Yes, diagnosed** | CASE-V1 job 9114 same-checkpoint inference-mode combined MSE **0.051453 train vs 0.499872 validation** (9.715×) |
| Obtain training and validation losses **both decreasing through training** | **No, not demonstrated** | Multiple three-epoch V1/V2 runs show train loss decreasing while validation error rises after epoch 1/2 |
| Improve current emotion recognition on held-out subjects | **Yes, within V2 Fold 1** | Recognition-only MSE **0.321780** vs joint recognition **0.369976**; CCC improved on both VA channels; 5/5 subjects improved on MSE (one negligibly) |
| Improve absolute future-level estimates | **Yes, within V2 Fold 1** | Forecast-only future MSE **0.338908** vs joint future MSE **0.370940**; CCC changes mixed |
| Reliable 10-second emotion-change/trajectory forecasting | **No** | V2 2/5/9.5 s skill ~0 vs zero-change, change CCC ~0, per-window predicted SD <0.4% of true SD for joint and forecast-only |
| Prove recognition/forecast optimization gradients conflict | **No** | Separate objectives improved their own MSE; epoch-choice alone cannot explain gap, but gradient cosine/conflict not yet measured |
| Strong, repeatable cross-subject generalization | **No** | Subject-disjoint Fold-1 results and historical V1 five-fold variability exist; V2 repeated folds/seeds and independent test remain outstanding |
| Correct real-time causal preprocessing and raw physiology↔annotation synchronization | **Not yet demonstrated** | Full-recording physiological normalization is noncausal; source-level latency/alignment requires separate audit |
| Finish independent sealed test | **No** | Participants **26–30** preserved as sealed in reported development experiments |

**The answer to “do we now have a training where training and validation loss both decrease, with strong recognition, forecasting and generalization?” is NO.** We have improved selected validation scores and evaluation hygiene, not persistent validation descent or demonstrated forecasting dynamics.

## 3. CASE-V1: discovery of the failure modes (November 2026)

### 3.1 Dataset and original split

- Eight channels: ECG, BVP, GSR, RSP, SKT, EMG zygomaticus, EMG corrugator, EMG trapezius.
- Original export: `X [N,120,8]`, `label_history [N,120,2]`, `y [N,20,2]`; **2 Hz** model input, not high-rate waveform segments; 60 s input and 10 s target.
- Original stable audit split: participants **1–20 training**, **21–25 validation**, **26–30 sealed**, 28,560/7,140 windows.
- All inspected participants saw the same eight videos. This tests unseen participants on **seen stimuli**, not unseen videos.
- Original audit file: `docs/research/CASE_B2_scientific_audit_2026-11-25.md` (a supplied duplicate is `CASE_B2_scientific_audit_2026-11-25(1).md`).

### 3.2 Confirmed inference-mode generalization gap — SLURM job 9114

**Checkpoint:** `runs/case_b2_fixed_mse_stability/20261122_224553_104391/best.pt` (selected epoch 2).  
**Evaluation:** `tools/diagnostics/evaluate_case_b2_subject_generalization.py`; `b2_subject_eval_9114.log`; `runs/case_b2_fixed_mse_stability/20261122_224553_104391/subject_generalization_full.json`.

| Inference-mode quantity | Training subjects | Held-out validation subjects |
|---|---:|---:|
| Sum of rec V/A and future V/A MSE | **0.051453** | **0.499872** |
| Recognition CCC, V / A | 0.9700 / 0.9643 | 0.6103 / 0.5910 |
| Future-level CCC, V / A | 0.9691 / 0.9588 | 0.6003 / 0.5649 |

Ratio = **9.715**. Because the **same checkpoint and `model.eval()`** were used for both splits, this is a genuine observed in-sample/held-out disparity for that run, not simply confusion between dropout-on training and dropout-off validation. Some heterogeneity reflected individual affect distributions (e.g. validation subject 21 valence SD ≈0.068), but no single cause was proven.

The same checkpoint produced within-horizon future-change SD **0.00260 V / 0.00206 A** against true **0.09164 / 0.06962**, and change CCC **0.00116 / 0.00162**. On arousal, forecasting RMSE **0.3580** was worse than repeating its **own** recognition output (**0.3401** RMSE).

### 3.3 Initial controlled interventions

| Experiment | Executed job / artifact | Actual finding |
|---|---|---|
| Increase dropout to **0.30** | **9115**, `runs/case_b2_dropout030/20261125_212223_866892/` | Three epochs; best val MSE **0.52598**, worse than stable **0.499872**; training fell while validation rose again after epoch 2 |
| Grouped B2 five-fold CV, historical V1 | `runs/case_b2_cv_folds/20261126/` | Fold best combined MSE **0.732212, 0.532651, 0.370377, 0.405114, 0.539588**; mean **0.515988 ± 0.142375** sample SD; marked fold variability |
| Early Δ-loss pilots on folds 3–5 | November technical audit | Fold 3 baseline **0.370377** vs delta **0.387699** (worse); Fold 4 **0.405114** vs **0.375244**; Fold 5 **0.539588** vs **0.527888**; temporal change CCC stayed small; job IDs not recovered in cited record |
| H0 no-history unified B2 | **9550**, `runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/` | Best epoch **1**, val combined **0.734507**; by epoch 3 **0.828997**, while train loss decreased |
| Unified B1 comparator | **9399**, `runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/` | Best Fold-1 validation **0.731310**, 3 epochs; insufficient for architecture ranking |

**Engineering corrections** included enforcing last-observed recognition target, making the history-disabled physiological H0 condition explicit, global full-validation MSE/CCC aggregation, correct checkpoint selection, and registered concatenation-fusion projection. `training/train_case_four_method_cv.py` implemented grouped partitions, no privileged historical VA, consistent loss/validation, and gradient checks. The corresponding records are not proof that the underlying predictive generalization improved.

### 3.4 Earlier H0/H1/H2 history experiments: useful but different scientific question

- **H0:** physiology only, no annotated VA history. Best Fold-1 validation combined MSE ~**0.734507** in the unified V1 H0 run.
- **H1:** privileged annotated historical VA, `runs/case_b2_history_h1_cv/b2/fold_01/20261128_180117_120833/`, best combined MSE ~**0.039764**. High level fidelity is **not deployment-equivalent to H0**; annotated lagged persistence already achieves forecast MSE **0.005890 V / 0.012377 A** on full V1 Fold-1 validation, and H1 did not establish future-change skill.
- **H1 + adjacent delta λ=10:** `runs/case_b2_delta_h1_cv/b2/fold_01/20261128_193611_223998/`, combined MSE ~**0.040638**, change alignment not solved.
- **H2 planned predicted-history conditioning:** strict eligibility yielded **9,937 train / 2,485 validation** cases; job **9616** generated 2,485 validation predicted histories, with teacher change CCC approximately **−0.00775 V / +0.00879 A**. The report dated Nov 28 documents a recognition-only teacher pilot, **job 9624**, as **running**, not finalized. Do **not** silently promote the pilot or claim the H2 student was trained.
- Important provenance: H1 oracle labels and H2 teacher-generated histories are different input-access protocols and cannot be compared directly with H0 without qualification.

**References:** `CASE_B2_Generalisation_Research_Status_2026-11-28.md` and `CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md` (HPC repository copy/path should be verified).

### 3.5 Related four-method B1/B2/B3/QSAL controls, plus residual and Ridge tests

The Nov 30 updated audit reports a completed **matched four-method V1 Fold-1** comparison (28,560/7,140, seed 42, three epochs, no history) with independent full-evaluation **SLURM array 9673**, script `tools/diagnostics/evaluate_case_four_method_generalization.py` and reports `runs/case_four_method_cv/generalization/`:

| Method | Best validation combined MSE | Train inference MSE | Validation/train |
|---|---:|---:|---:|
| B1 | 0.731310 | 0.046124 | 15.855 |
| B2 | 0.734507 | 0.126498 | 5.806 |
| B3 | **0.680328** | 0.197332 | 3.448 |
| QSAL | 0.880709 | 0.236632 | 3.722 |

B3 had lowest *level MSE* in this one-fold short-budget experiment but did **not** exhibit correct change forecasting. All four had future-change CCC near zero. The B3/QSAL CPU–CUDA PennyLane gradient bridge was debugged separately (smoke **9389**, bridge test **9394**, four-method smoke **9395**). These are engineering proofs, not evidence of quantum forecasting advantage.

**Residual H0 output reparameterization:** `training/case_b2_residual_h0.py`, `training/train_case_b2_residual_cv.py`, `tools/diagnostics/evaluate_case_b2_residual_generalization.py`; jobs **9728** smoke, **9729** training (`slurm/b2_res_train_9729.out`), **9735** frozen evaluation (`slurm/b2_res_eval_9735.out`); best `runs/case_b2_residual_h0/b2/fold_01/20261130_104214_011295/best.pt`. Validation combined MSE **0.728425** vs original V1 B2 **0.734507**, but validation/train ratio worsened **5.806 → 8.048**, the forecast was *even flatter*, and it lost to recognition-hold for both channels. **Not a dynamics solution.**

**Simple physiology→change Ridge feasibility:** `tools/diagnostics/probe_case_physio_future_change.py` (**9749**) and `tools/diagnostics/probe_case_physio_dynamic_ablation.py` (**9911**, `slurm/case_change_probe_9911.out`); saved `runs/case_forecast_feasibility/fold01_physio_ridge.json` and `.../fold01_physio_dynamic_ablation.json`. Stride-10 sample **2,856 train / 714 val**, α=100. Dynamic-32 features yielded **+3.6%** improvement over zero-change on *10-second arousal* with CCC **0.0593**, while valence gains were negligible and other cells mixed. This weak positive is scientifically worth retaining: it does **not** prove future changes are impossible to predict, but is not a robust forecasting model.

### 3.6 Data-representation and preprocessing limitations identified

V1 direct 2 Hz downsampling/interpolation did not reliably preserve ECG/EMG waveform morphology and lacked explicit antialias filtering at that stage. Full-recording or full-subject statistics used in normalization can introduce future information into a supposedly online feature. Internal 120/20 temporal indexing was verified, but raw physiological-versus-subjective-annotation synchronization, latency and possible response offset were not fully established. This motivated a separate, versioned **CASE-V2 waveform representation**, not silent modification of V1.

---

## 4. CASE-V2 controlled research: protocol and source ledger (December 2026)

**Working worktree:** `/hpc/home/chandrayan/projects/Thesis-CASE-V2`  
**Working branch:** `research/case-v2-hpc`  
**Pushed branch:** `origin/research/case-v2-waveforms`  
**Current documented commit:** `b852b420ac3f4c5efbcae73f2e860dc058bcf79c` (repo synchronized, worktree clean on 2026-12-06)  
**Dataset:** `/hpc/faststorage/chandrayan/thesis_case_v2/dataset`  
**V1 input provenance:** `/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/runs/case_b2_cv_folds/20261126/fold_01`  
**V2 Gate A:** `runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json`.

Protocol: train subjects **6–25**, validation **1–5**, sealed **26–30**. Exactly **28,400 training and 7,100 validation windows**, seed **42**, batch **8**, three epochs, approximately **3,620 controlled grouped training batches per epoch** and **888 validation batches**. A four-layer Transformer encoder and four-layer decoder, 20 distinct learned future-query tokens, separate recognition and forecasting heads, **no ground-truth emotion history as model input**. Original V2 model **8,123,204 trainable parameters**. Joint checkpoint objective is total recognition valence/arousal plus forecast valence/arousal MSE, computed on all validation windows.

**Training schedule SHA-256:** epoch 1 `a67b7ef17661bbd3b78b75d41e20b300d8497a86b411f38118130ce2b1ce3e69`; epoch 2 `243e5743956892fbc23d7ffe57ade966198c1a4305cf0cbf3c284227678bc720`; epoch 3 `d1253026ef771a25220917749d85b02cc1524fb34f046f6a2bb9ef50f3843b23`.

Key model/trainer/evaluation files (paths relative to V2 repo unless absolute):

| Code file | Role |
|---|---|
| `models/wrappers/case_v2_b2.py` | Waveform-input V2 B2 wrapper |
| `models/wrappers/baseline_b2.py` | Original B2 baseline wrapper |
| `models/temporal/transformer_ed.py` | Transformer encoder/decoder and horizon queries |
| `models/heads/forecasting_head.py` | Horizon-specific feature-to-VA mapping |
| `training/train_case_v1_v2_controlled_b2.py` | Matched V1/V2 training and schedule protocol |
| `training/train_case_v2_b2_delta_ablation.py` | V2 adjacent-delta training |
| `training/train_case_v2_b2_decoder_depth.py` | V2 two-decoder-layer ablation |
| `training/train_case_v2_forecast_only.py` | V2 forecasting-only loss/selection |
| `training/train_case_v2_recognition_only.py` | V2 recognition-only loss/selection |
| `tools/diagnostics/evaluate_case_v2_b2_checkpoint.py` | Frozen full-split metrics, per-subject, per-horizon, hold, trajectory variation |
| `tools/diagnostics/evaluate_case_multiscale_displacement.py` | Zero-change displacement skill at 2/5/9.5 s |
| `tools/diagnostics/evaluate_case_v2_delta_ablation.py` | Frozen delta comparison / adjacent change |
| `tools/diagnostics/audit_case_v2_decoder_collapse.py` | Feature variation at forecast decoder/head |
| `tools/diagnostics/audit_case_v2_decoder_layers.py` | Per-layer horizon feature variation |
| `tools/diagnostics/evaluate_case_v2_decoder_depth.py` | Frozen four-vs-two-layer comparison |
| `tools/diagnostics/evaluate_case_v2_forecast_only_pair.py` | Frozen joint versus forecast-only comparison |
| `tools/diagnostics/evaluate_case_v2_recognition_only_pair.py` | Frozen joint versus recognition-only comparison |
| `tools/diagnostics/audit_case_forecast_label_dynamics.py` and `tools/diagnostics/audit_case_multiscale_changes.py` | Target-only temporal diagnostics, tracked in commit `b852b42` |

**Note:** The end-to-end V2 research record already committed at `docs/research/case_v2_b2_controlled_ablations_20261206.md` (commit `83ba306`) is a companion shorter report; this document adds the **history, root issues, full job ledger, and resolution judgment**.

## 5. Controlled V1→V2 matched representation comparison

| Experiment | Run path (relative to V2 repo) | Selected epoch | Full-val combined MSE |
|---|---|---:|---:|
| V1 scalar-input matched control | `runs/case_v2/controlled_b2/training/v1/fold_01/20261204_221221_539064/` | 1 | **0.977168** |
| V2 waveform-input joint model | `runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542/` | 2 | **0.740918** |

Within this controlled comparison the V2 representation reduced combined validation MSE by **24.2%** versus the matched V1 scalar control. Do **not** compare to historical V1 MSE 0.499872 or 0.734507 and attribute the difference solely to waveforms: those were different experiments and input/export protocols.

Original V2 selected epoch-2 pooled CCC: recognition **0.5287 V / 0.5207 A**, future-level **0.5468 V / 0.5106 A**. This is moderate level agreement on Fold 1, **not high-quality trajectory forecasting**.

**Early controlled job/provenance:** the supplied conversation documents V2 frozen eval job **12258** and subsequent diagnostics; the controlled baseline training directories above were saved on 2026-12-04. Do not invent baseline training job IDs without checking original SLURM logs.

## 6. What the V2 experiments tested — consolidated run/job ledger

| Question / intervention | Run and output location | Verified SLURM job(s) | Quantitative result / decision |
|---|---|---|---|
| Original four-layer V2 full-checkpoint dynamic evaluation | `tools/diagnostics/evaluate_case_v2_b2_checkpoint.py`; original V2 baseline run above | **12258** | Validation horizon SD ratio **0.003330 V / 0.002417 A**; first-future-step-relative change CCC ~**0.000056 / 0.000039**; still almost flat |
| Adjacent delta loss λ=1, unchanged V2 architecture | `runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253/`; `training/train_case_v2_b2_delta_ablation.py` | **12262** | Best epoch 1 combined MSE **0.586653** (20.8% below V2 joint), but meaningful change forecasting still absent |
| Multiscale displacement validation for V2 vs delta | `tools/diagnostics/evaluate_case_multiscale_displacement.py` | **12270** | All 2/5/9.5 s valence/arousal skill scores close to zero; displacement CCC near zero; zero-change reference not meaningfully beaten |
| Decoder-output variation audit, joint vs delta | `tools/diagnostics/audit_case_v2_decoder_collapse.py`; `runs/case_v2/delta_ablation/decoder_audits/fold01_12272/decoder_collapse.md` | **12272** | Learned query relative variation ~**0.977**, final decoder relative variation **0.00122** joint / **0.00726** delta |
| Four-layer decoder layer-by-layer audit | `tools/diagnostics/audit_case_v2_decoder_layers.py`; `runs/case_v2/delta_ablation/decoder_layer_audits/fold01_12274/decoder_layers.md` | **12274** | Joint hidden-state horizon SD layer 1→4 **0.515933→0.078533→0.009187→0.001210**; progressive attenuation, not demonstrated cause |
| Two-layer decoder architecture, CPU tests and smoke | `training/train_case_v2_b2_decoder_depth.py`; `slurm/case_v2_decoder_depth.sbatch` | **12276** smoke | 4 unit tests pass; 6,016,324 parameters, no checkpoint created in smoke |
| Two-layer decoder full three-epoch train | `runs/case_v2/decoder_depth_2/training/fold_01/20261205_140700_864071/`; log `slurm/case_depth2_12278.out` | **12278** | Best epoch 1 combined MSE **0.713192** (3.74% below original V2) |
| Two-vs-four-layer frozen validation | `runs/case_v2/decoder_depth_2/evaluations/fold01_12281/`; `slurm/case_depth2_eval_12281.out` | **12281** | Decoder RMS horizon SD **0.00120991→0.13202157** (~109×), but **all six two-layer change skills negative** |
| Forecast-only trainer+smoke | `training/train_case_v2_forecast_only.py`; `slurm/case_v2_forecast_only.sbatch`; `slurm/case_forecast_only_12405.out` | **12403** failed (compute node lacked `git`); **12405** smoke PASS | Job 12403 never started Python; repaired launcher commit `72dfc67` |
| Forecast-only full three-epoch train | `runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771/`; `slurm/case_forecast_only_12407.out` | **12407** | Epoch-1 best **forecast-only MSE 0.338908**; later validation deteriorated |
| Forecast-only versus joint frozen evaluation | `runs/case_v2/forecast_only/evaluations/fold01_12417/`; `slurm/case_forecast_pair_12417.out` | **12417** | Joint forecast **0.370940**, forecast-only **0.338908** (8.64% improvement); change skill effectively zero |
| Recognition-only trainer and smoke | `training/train_case_v2_recognition_only.py`; `slurm/case_v2_recognition_only.sbatch` | **12420** smoke submitted | Unit tests 2/2; CPU preflight passed. **Smoke completion log not supplied in this conversation**; do not infer it from submission alone |
| Recognition-only full three-epoch train | `runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795/`; `slurm/case_rec_only_12422.out` | **12422** | Epoch-1 best **recognition MSE 0.321780**; later validation deteriorated |
| Recognition-only versus joint frozen evaluation | `runs/case_v2/recognition_only/evaluations/fold01_12435/`; `slurm/case_rec_pair_12435.out` | **12435** | Joint recognition **0.369976**, recognition-only **0.321780** (13.0% improvement); all five validation subjects improve on recognition MSE |
| Research report and tracking cleanup | `docs/research/case_v2_b2_controlled_ablations_20261206.md`, `tools/diagnostics/audit_case_forecast_label_dynamics.py`, `tools/diagnostics/audit_case_multiscale_changes.py`, `slurm/case_v2_b2_fold1_pilot.sbatch` | Git commits **83ba306**, **b852b42** | Documentation/version control complete; three temporary source extraction `.txt` files locally excluded from tracking |

**Source commits for the modern V2 interventions:** decoder training `240ae98`, decoder evaluation `904b7dd`, forecast-only trainer `3a238e2`, GPU launcher fix `72dfc67`, forecast-only paired evaluation `319c112`, recognition-only trainer `9e0463a`, recognition paired evaluation `8ca6547`. Audit layer source commit `2cff307`; decoder collapse source `d93f9eb`; multi-horizon evaluator `3e07378`. Confirm upstream availability before citing as permanent archival identifiers.

### 6.1 Four-layer joint, delta and two-layer metrics

| Full-validation quantity | Joint V2 | V2 + adjacent delta λ=1 | V2 two decoder layers |
|---|---:|---:|---:|
| Combined MSE (recognition V+A + future V+A) | **0.740918** | **0.586653** | **0.713192** |
| Recognition valence CCC | 0.5287 | 0.6137 | 0.5710 |
| Recognition arousal CCC | 0.5207 | 0.6111 | 0.5087 |
| Forecast valence CCC | 0.5468 | 0.5720 | 0.5803 |
| Forecast arousal CCC | 0.5106 | 0.6188 | 0.5446 |
| Objective | joint absolute MSE | joint absolute MSE + adjacent-Δ loss, λ=1 | joint absolute MSE |
| Selection | full-val combined MSE | full-val combined MSE | full-val combined MSE |

**Caution:** The Δ-loss model's combined-MSE number is the original held-out MSE used for checkpoint selection; its *training* objective has an additional Δ term. Never compare the *training loss* numerically as though it equals the baseline joint MSE training loss.

### 6.2 Four-vs-two decoder: absolute metrics, subject variation and dynamics

| Recognition/forecast channel | Four-layer MSE | Two-layer MSE |
|---|---:|---:|
| Recognition V | 0.206851 | **0.180135** |
| Recognition A | **0.163125** | 0.177303 |
| Future V | 0.200473 | **0.180849** |
| Future A | **0.170468** | 0.174905 |

Combined subject-wise MSE sum (all four channels) four → two: S1 **1.5554→1.3499**, S2 **0.3501→0.4423**, S3 **0.4055→0.4666**, S4 **0.7821→0.7450**, S5 **0.6116→0.5621**. Thus 3/5 improve, 2/5 worsen. This is heterogeneous generalization, not a robust win.

| Displacement skill vs zero change | Four-layer | Two-layer |
|---|---:|---:|
| V 2 s | −0.0000278 | **−0.0738727** |
| V 5 s | −0.0001045 | **−0.0260149** |
| V 9.5 s | +0.0000997 | **−0.0082525** |
| A 2 s | +0.0001179 | **−0.0380661** |
| A 5 s | +0.0000010 | **−0.0118470** |
| A 9.5 s | +0.0000634 | **−0.0131854** |

The two-layer decoder retains more horizon-dependent latent variation **without aligning predictions to true future changes**. Depth reduction also changed parameter count (~25.9% fewer), so it is not parameter-matched.

## 7. Three-way task-training ablation: complete results

Each B2 V2 model uses the same original four-layer architecture (8,123,204 parameters), split, seed 42 and three-epoch schedule. **Joint** trains both recognition and forecast heads; **recognition-only** trains current-VA recognition and leaves forecast head unsupervised; **forecast-only** trains future VA and leaves recognition head unsupervised. All still instantiate the full architecture. Do **not** interpret untrained heads or their associated recognition-hold scores.

| Task metric | Joint-selected checkpoint | Task-only selected checkpoint | Relative improvement |
|---|---:|---:|---:|
| Recognition V MSE | 0.206851 | **0.174730** | 15.5% lower |
| Recognition A MSE | 0.163125 | **0.147051** | 9.9% lower |
| **Recognition V+A MSE** | **0.369976** | **0.321780** | **13.0% lower** |
| Recognition V CCC | 0.528719 | **0.589649** | +0.06093 |
| Recognition A CCC | 0.520708 | **0.582880** | +0.06217 |
| Future V MSE | 0.200473 | **0.186492** | 7.0% lower |
| Future A MSE | 0.170467 | **0.152416** | 10.6% lower |
| **Future V+A MSE** | **0.370940** | **0.338908** | **8.64% lower** |
| Future V CCC | **0.546813** | 0.518841 | decreased |
| Future A CCC | 0.510622 | **0.536424** | increased |

### 7.1 Subject-level recognition (MSE summed over V and A)

| Held-out subject | Joint | Recognition-only | Change (only−joint) |
|---|---:|---:|---:|
| 1 | 0.774411 | 0.730046 | −0.044365 |
| 2 | 0.179250 | 0.178297 | −0.000953 |
| 3 | 0.192459 | 0.162379 | −0.030080 |
| 4 | 0.386707 | 0.255643 | −0.131064 |
| 5 | 0.317050 | 0.282537 | −0.034514 |

5/5 validation subjects improved in MSE; subject 2 change is practically negligible. The participant, not one overlapping window, is the appropriate independent generalization unit.

### 7.2 Subject-level future-level prediction (MSE summed over V and A)

| Held-out subject | Joint | Forecast-only | Change (only−joint) |
|---|---:|---:|---:|
| 1 | 0.780939 | 0.661829 | −0.119110 |
| 2 | 0.170819 | 0.170781 | −0.000039 |
| 3 | 0.213029 | 0.226847 | +0.013818 |
| 4 | 0.395394 | 0.327011 | −0.068383 |
| 5 | 0.294521 | 0.308072 | +0.013551 |

Gains concentrated in S1 and S4, little change in S2; S3 and S5 are worse. Hence forecast-only generalization is **mixed** despite lower pooled MSE.

### 7.3 Future-change forecasting remained near zero

| Channel, horizon | Joint displacement skill | Forecast-only displacement skill | Joint change CCC | Forecast-only change CCC |
|---|---:|---:|---:|---:|
| V, 2 s | −0.0000277 | +0.0000846 | +0.0000188 | +0.0001142 |
| V, 5 s | −0.0001045 | +0.0000205 | −0.0000992 | +0.0000142 |
| V, 9.5 s | +0.0000997 | −0.0000136 | +0.0000982 | −0.0000111 |
| A, 2 s | +0.0001180 | +0.0001572 | +0.0001017 | +0.0000809 |
| A, 5 s | +0.0000010 | +0.0000303 | −0.0000213 | −0.0000006 |
| A, 9.5 s | +0.0000633 | +0.0000168 | +0.0000492 | +0.0000032 |

Skill definition: `1 − MSE(predicted displacement, true displacement) / MSE(zero displacement, true displacement)`. Positive = better than no movement. All values are **negligible**, with some negative. **Within-window predicted/true SD ratios:** joint **0.003330 V, 0.002417 A**; forecast-only **0.002943 V, 0.002368 A**. In the forecast-only model, the future-level MSE gain corresponds to **no meaningful dynamic forecast gain**.

## 8. Training-vs-validation curves: explicit answer to the convergence question

**Do not claim both loss curves improved throughout training.** Training loss below is measured in train mode and validation MSE in eval mode and/or on different targets; slopes are informative, but same-epoch values are not in every case an apples-to-apples generalization-gap ratio. Use separate inference-mode evaluations of both splits to quantify a rigorous gap.

### 8.1 V2 joint selected baseline (same three epochs)

| Epoch | Recognition validation MSE | Future validation MSE | Combined validation MSE |
|---|---:|---:|---:|
| 1 | 0.373932 | 0.384694 | 0.758625 |
| **2 (best)** | **0.369977** | **0.370941** | **0.740918** |
| 3 | 0.424474 | 0.439149 | 0.863623 |

Validation improved modestly epoch 1→2, then worsened markedly epoch 3. These three measurements do not show sustained validation convergence.

### 8.2 V2 two-layer decoder

| Epoch | Training joint loss | Validation joint MSE |
|---|---:|---:|
| **1 (best)** | 0.4401 | **0.713192** |
| 2 | 0.2516 | 0.813117 |
| 3 | 0.1232 | 0.912922 |

Training decreased; validation worsened every subsequent epoch.

### 8.3 V2 forecasting-only

| Epoch | Training forecast-only loss | Validation forecast-only MSE |
|---|---:|---:|
| **1 (best)** | 0.2579 | **0.338908** |
| 2 | 0.1579 | 0.374563 |
| 3 | 0.0911 | 0.403648 |

Training decreased 65% relative to epoch 1, while validation error **increased 19.1%** by epoch 3. Optimizing only forecasting does **not** eliminate the validation deterioration.

### 8.4 V2 recognition-only

| Epoch | Training recognition-only loss | Validation recognition-only MSE |
|---|---:|---:|
| **1 (best)** | 0.2033 | **0.321780** |
| 2 | 0.1057 | 0.357237 |
| 3 | 0.0499 | 0.420498 |

Training decreased 75.5% relative to epoch 1, while validation error **increased 30.7%** by epoch 3. Optimizing only recognition does **not** eliminate the validation deterioration.

### 8.5 V2 Δ-loss λ=1

Selected epoch **1**, best original validation combined MSE **0.586653**. The saved training history and selection report should be used for exact epoch-2/3 losses if a V2-versus-delta convergence figure is prepared. Earlier discussion recorded validation worsening later. **Do not insert invented values into this report.**

### 8.6 Interpretation of the gap

Current V2 logs prove **validation deterioration under continued training**, not a quantified same-checkpoint V2 train-inference versus validation-inference ratio. The original CASE-V1 ratio **9.715** must **not** be presented as a CASE-V2 measured ratio. To establish a V2 numeric generalization gap, evaluate the selected V2 checkpoints in `model.eval()` on the complete *training* as well as *validation* split with identical metric definitions and stable hashes. Additional grouped folds and seeds are required to estimate transfer beyond the five selected validation participants.

## 9. Did task separation actually explain the failure?

**What we learned:** Joint B2 selected epoch 2; recognition-only and forecast-only selected epoch 1. We checked all three saved histories: the joint model's **best of the available three epochs for each individual task is still epoch 2**: recognition MSE **0.369977**, forecasting MSE **0.370941**. Separate runs achieve recognition **0.321780** and forecasting **0.338908**, so this advantage is **not solely an artifact of picking a different epoch among the three saved joint checkpoints**.

**What we did not learn:** That gradients conflict. Recognition-only and forecasting-only also change gradient scale, shared-feature optimization, training target distribution and selection objective; there is only one seed/fold. We have **not** computed cosine similarity or conflict frequency for shared encoders, fusion and Transformer backbone. Thus the defensible conclusion is *task-specific supervision gave better task-specific development MSE under this protocol*, not *proved negative transfer*.

A recognition-only head and a forecasting-only head from independently trained networks cannot simply be merged into one shared network without resolving incompatible learned shared parameters. Deploying two complete separately trained models is feasible in principle but requires resource/latency evaluation and multiple-fold confirmation. The forecast-only model still does not anticipate change.

## 10. Why previous attempts did not solve trajectory forecasting

The data's adjacent labels change slowly; high pooled absolute future VA CCC may be achieved using per-window future averages or almost-constant output. Decoder **learned future queries are distinct**, but deep decoder hidden states collapse in horizon variation (layer-wise joint V2 RMS SD **0.51593271 → 0.07853305 → 0.00918749 → 0.00120991**). Reducing decoder depth raises variation ~109× but gives **negative future-change skill at all six tested horizons**. Adding adjacent Δ-loss increases variation and improves absolute-level MSE but does not align direction/magnitude. Removing recognition loss improves absolute future levels but produces even slightly flatter trajectories.

These are **observed associations**, not proof of a single cause. Competing hypotheses include: direct MSE preference for low-variance forecasts, weak signal-to-future-change information at available horizon, person-specific affect labeling, noncausal global normalization, inadequate high-rate/label synchronization, difficult temporal alignment or latency, limited 25-person development cohort, loss/gradient imbalance and insufficient horizon-conditioning. None has been causally isolated.

Important: synthetic temporal decoder positive controls in the November technical record show the Transformer can learn simple changing synthetic trajectories; therefore a claim that the decoder is inherently incapable of any nonflat forecast is also unsupported.

## 11. Resolution and next-experiment decision table

| Issue | What changed | Current verdict | Next falsifiable check |
|---|---|---|---|
| Incorrect/misaligned task/eval risk | Boundary audit, history disable, full-global validation, checkpoint fidelity | Evaluation mostly improved | Raw timestamp and physiological/annotation delay audit; strict causal preprocessing |
| Severe overfit / train–validation gap | Grouped split, subject-level audit, dropout, early checkpoint selection, V2 waveforms, task separation | **Not resolved** | Same-selected-checkpoint V2 inference-mode train/val gap; grouped folds 2–5 and seeds |
| Validation loss fails to decline | Best checkpoint each run, 3-epoch controlled schedules | **Not resolved** | Better regularization/selection and adequate independent data; document learning curves rather than optimizing purely for monotonicity |
| Recognition performance | Recognition-only supervision | **Improved on Fold 1** | Multi-fold/seed repeated subject-level metrics and confidence intervals |
| Absolute forecast level MSE | V2 waveforms, delta, 2-layer, forecast-only | **Several improvements, depending on intervention** | Validate calibration, per-horizon MSE, held-out subject robustness; avoid conflating loss objectives |
| Actual future-change forecasts | Delta, residual head, reduced decoder depth, forecast-only | **Not resolved** | Explicit horizon-conditioned displacement baseline with input-matched zero-change; aligned label targets; paired validation |
| Recognition/forecast gradient interaction | Independent supervised runs | **Not measured** | Separate gradient `g_rec`, `g_fore`; per-module cosine/norm conflict over multiple grouped batches |
| Confidence in final B1/B2/B3/QSAL claims | Matched V1 Fold 1 executed | **Limited** | Additional matched folds, avoid quantum advantage claims |
| Independent test | Seal maintained | **Not executed** | Open once after design and selection fixed |

### Recommended bounded next sequence

1. **Freeze evidence and report exact completed experiments** (this document plus JSON summaries, configs, checkpoints, SLURM logs, hashes; no reruns for already-completed Fold 1 protocols).
2. **Measure same-checkpoint inference-mode V2 train/validation generalization gaps** for joint, recognition-only and forecast-only under each supervised task. Do not compare unequal objective values or untrained heads.
3. **Audit shared multitask gradient alignment** on fixed CASE-V2 train batches: sensor encoders, fusion, Transformer encoder; record task gradient cosine, signs and magnitudes. This tests the currently unverified interference hypothesis.
4. **Audit raw time/signal correspondence and strict causal normalization** before making any online forecasting claim. Fix only in a distinct versioned export/protocol, never silently change V2 dataset beneath old runs.
5. **Choose one preregistered direct future-displacement baseline** trained on train subjects only, with future label changes as targets (not inputs), 2/5/9.5 s skill vs zero-change, and participant-level reports. The earlier weak Ridge arousal result suggests that at least one limited feature formulation has nonzero though small signal; do not assert impossibility.
6. **Repeat promising conditions across subject-disjoint folds and random seeds**, then finally evaluate the sealed 26–30 subjects once.

### Stop/go criteria (proposed, not achieved)

- *Recognition*: paired Fold/subject improvements in both MSE and CCC with confidence intervals or independently replicated folds.
- *Absolute forecast*: lower future MSE on independent held-out participants and stable per-horizon metrics; keep CCC and calibration.
- *Dynamics*: positive displacement skill vs a matched zero-change baseline **at predefined horizons**, credible positive change CCC and nontrivial correspondence of predicted/true movement across subjects; merely increasing prediction SD is not enough.
- *Generalization*: same objective measured under inference mode across train/held-out participants with acceptable gap and replicated performance; numerical threshold must be specified before final selection rather than retrofit.

## 12. Thesis-ready narrative (qualified; do not upgrade claims)

> The CASE Phase-1 investigation began with a pronounced subject-generalization deficit in a physiology-only B2 baseline. Under identical inference-mode evaluation, combined MSE increased from 0.05145 for the training participants to 0.49987 for disjoint validation participants (9.72×), despite moderate pooled future-level concordance. Forecast-specific diagnostics showed that the model predicted nearly constant future valence/arousal within each 10-second horizon, with future-change CCC close to zero. We standardized temporal target boundaries, disabled privileged emotion-history inputs in the primary physiological condition, applied grouped participant splits and full-validation checkpoint selection, and compared multiple model and loss interventions. A separate waveform-preserving CASE-V2 representation improved controlled Fold-1 combined validation MSE from 0.97717 for a matched scalar-input control to 0.74092 for a waveform-input model. In subsequent CASE-V2 ablations, recognition-only optimization reduced recognition validation MSE from 0.36998 to 0.32178 (13.0%), and forecasting-only optimization reduced absolute future-level MSE from 0.37094 to 0.33891 (8.64%). However, the task-specific models still exhibited increasing validation loss after the first epoch, and forecast-only displacement skill remained practically indistinguishable from zero across 2-, 5- and 9.5-second horizons. Reducing the decoder from four to two layers markedly increased horizon-wise hidden-state variation but degraded future-change prediction relative to a zero-change baseline. Accordingly, the evidence supports improved task-specific validation accuracy and a clearer diagnosis of temporal collapse, **not** a resolution of robust subject generalization or genuine emotion-trajectory forecasting. Independent cross-fold, cross-seed, causal preprocessing, and displacement-target evaluations remain necessary.

## 13. Evidence locations and references

### Existing reports (do not overwrite)

- `docs/research/CASE_B2_scientific_audit_2026-11-25.md` — original train/val and dropout audit; supplied copy `CASE_B2_scientific_audit_2026-11-25(1).md`.
- `docs/research/CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_2026-11-28.md` — early comprehensive technical record.
- `CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md` — supplied Nov 30 technical update; repository path not confirmed by supplied terminal listing.
- `CASE_B2_Generalisation_Research_Status_2026-11-28.md` — supplied interim history/H0-H2 record; repository path not confirmed.
- `docs/research/case_v2_generalisation_validation_forecasting_status_2026_12_04.md` and `docs/research/case_v2_status_2026_12_04.md` — V2 status and protocols (filenames verified from HPC `find`, contents not separately inspected for this document).
- `docs/research/case_v1_v2_controlled_b2_protocol.md`, `docs/research/case_v1_v2_controlled_evaluation.md`, `docs/research/case_v2_b2_delta_evaluation.md` — formal targeted methods/results records (filenames verified on HPC).
- `docs/research/case_v2_b2_controlled_ablations_20261206.md` — already committed V2 ablation report, commit **83ba306**.

### Modern V2 key SLURM log pointers

```text
slurm/case_depth2_12276.out          # two-layer smoke
slurm/case_depth2_12278.out          # two-layer 3-epoch training
slurm/case_depth2_eval_12281.out     # two-layer frozen comparison
slurm/case_forecast_only_12403.err   # first forecast-only smoke failed pre-Python: missing git on worker
slurm/case_forecast_only_12405.out   # corrected forecast-only smoke
slurm/case_forecast_only_12407.out   # forecasting-only 3-epoch training
slurm/case_forecast_pair_12417.out   # joint / forecast-only frozen comparison
slurm/case_rec_only_12422.out        # recognition-only 3-epoch training
slurm/case_rec_pair_12435.out        # joint / recognition-only frozen comparison
```

### Artifact-handling instructions

- Use **relative paths in the V2 repository** unless an absolute HPC path is explicitly stated.
- Keep `best.pt`, `summary.json`, `config_used.json`, `protocol.json`, `history_final.json`, and frozen evaluation `comparison.json` as authoritative records. The Markdown text is an interpretation and index, not a replacement for raw metrics.
- Do not use any code/result artifacts in this report as evidence of test results on subjects **26–30**.
- No need to add temporary root-level `case_v2_*_sources.txt` extraction logs to Git; three such logs were locally ignored via worktree-aware `git rev-parse --git-path info/exclude`.
- Before thesis submission: export a machine-readable run ledger with SHA-256 of exact checkpoints, manifests and source revisions; double-check any job IDs whose logs were not supplied here. Avoid treating job allocations from `sbatch --test-only` as executed jobs.

---

**Final verdict (2026-12-06):** Our CASE B2 investigation is **successful as a diagnostic and controlled-ablation research effort**, but **has not yet achieved the predictive goal** of jointly decreasing training and validation errors while reliably forecasting individual emotional trajectories on unseen participants. The strongest current CASE-V2 result for recognition is recognition-only B2 on Fold 1; the best forecast-only absolute MSE is better than joint B2 but does not predict actual future changes. Further conclusions require replicated generalization and direct displacement evidence.
