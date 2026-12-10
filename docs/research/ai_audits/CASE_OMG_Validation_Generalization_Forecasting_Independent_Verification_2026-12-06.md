# Independent Verification: CASE/OMG Validation, Generalization and Forecasting

**Date:** 2026-12-06  
**Scope:** Independent verification of saved histories, numerical reports, checkpoints and implementations; no training, GPU inference, SLURM submission, dataset change or checkpoint modification.

**Latest inspected revisions**

- OMG production remediation worktree HEAD: `36632fbe1946a62db2e772f4d30bb25a0cfda15f`
- CASE causal normalization: `2f8827ce6103befd44c56886b970c76448ec79cc`
- CASE causal information/generalization: `f98a68def23b84656abc0df8849d9ffb0ebd28ee`
- OMG worktree HEAD: `36632fbe1946a62db2e772f4d30bb25a0cfda15f`
- Integrated baseline: `a3a696e17ccb831706b4e245acee4caf72c3f0d6`

## 1. Concise executive verdict

The latest engineering remedies are real: trainable parameters are now registered and measured for gradients, source-macro checkpoint selection is explicit, and multiple CASE/OMG restoration and mask contracts are tested. These fixes improve reproducibility and make invalid historical claims easier to reject.

They do not demonstrate that the original scientific problems are solved.

| Exact question | Verdict | Determination |
|---|---|---|
| Is validation loss continuously decreasing while validation loss rises solved? | **PARTIALLY** | CASE joint and task-specific curves still worsen after the best checkpoint. OMG inner-source curves improve or stabilize in the pilot, but a 3-fold repeat shows CCC training instability and not robust convergence. |
| Is recognition generalization to unseen participants/sources solved? | **PARTIALLY** | CASE shows moderate retrospective Fold-1 subject-disjoint level association. OMG ridge beats neural baselines on new inner sources. Prospective CASE evidence remains blocked. |
| Is genuine future emotional trajectory forecasting solved? | **NO** | Future-level estimation can improve, but displacement/change CCC and variance remain near zero or negative in all inspected learned models. |

The thesis should therefore report optimization and absolute-level improvements, but not a solved forecasting or quantum-fusion result.

## 2. Evidence hierarchy and controls

This verification used, in descending priority:

1. Complete or saved epoch histories.
2. Saved JSON/CSV checkpoint and evaluation results.
3. Checkpoint hashes, strict restore and source metadata.
4. Executable training/evaluation source.
5. 182 executed CPU tests.
6. Markdown as an interpretation of artifacts, not as independent evidence.

No sealed CASE subjects 26–30 or official OMG test split were opened. No GPU run or SLURM job was submitted.

## 3. Question A: has the validation-loss problem been solved?

### 3.1 Historical CASE-V1 B2

A historical fixed-MSE run preserved by the CASE-V1 worktree demonstrates the original failure pattern, although this run is not directly equivalent to the later controlled CASE-V2 three-epoch protocol.

Its saved epoch table is:

| Epoch | Train loss | Validation loss | Recognition val | Forecast val |
|---:|---:|---:|---:|---:|
| 1 | 0.458411 | 0.546291 | 0.272542 | 0.273749 |
| 2 | 0.383424 | 0.502313 | 0.244802 | 0.257511 |
| 3 | 0.392698 | 0.505110 | 0.247146 | 0.257964 |
| 4 | 0.474617 | 0.537749 | 0.265809 | 0.271939 |
| 5 | 0.529126 | 0.484312 | 0.231905 | 0.252407 |
| 6 | 0.508347 | 0.547224 | 0.268815 | 0.278409 |
| 7 | 0.452094 | 0.500188 | 0.247387 | 0.252800 |
| 8 | 0.443469 | 0.606142 | 0.302624 | 0.303519 |

Source: `/hpc/home/chandrayan/projects/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/runs/case_b2_fixed_mse_full/20261122_220107_937129/history.json`

There was not a sustained simultaneous improvement after epoch 2. Epoch 5 was a local validation best, and later validation rose again.

A separate stability run then reached NaN losses at epochs 9–10. That is not evidence of reliable convergence.

### 3.2 Controlled CASE-V2 joint B2

Source:

`/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542/history.json`

| Epoch | Train loss | Validation combined MSE | Recognition MSE | Forecast MSE |
|---:|---:|---:|---:|---:|
| 1 | 0.449266 | 0.758625 | 0.373932 | 0.384694 |
| 2 | 0.241808 | 0.740918 | 0.369977 | 0.370941 |
| 3 | 0.116643 | 0.863623 | 0.424474 | 0.439149 |

This is clear optimization success and incomplete validation success:

- Training improved continuously.
- Validation improved between epochs 1 and 2.
- Validation worsened at epoch 3.
- Epoch 2 was correctly selected.

Therefore, the engineering fix prevents selecting epoch 3, but it does not remove validation deterioration.

### 3.3 CASE-V2 task-specific and decoder/trajectory ablations

| Experiment | Train/selected curve | Best validation result | Scientific interpretation |
|---|---|---|---|
| Recognition-only | Train `0.20332→0.10568→0.04994`; recognition val `0.32178→0.35724→0.42050` | Epoch 1 | Training improves, recognition validation worsens after epoch 1 |
| Forecast-only | Train `0.25787→0.15794→0.09110`; forecast val `0.33891→0.37456→0.40365` | Epoch 1 | Training improves, forecast validation worsens after epoch 1 |
| Decoder 2-layer | Train `0.44007→0.25163→0.12317`; val `0.71319→0.81312→0.91292` | Epoch 1 | No sustained validation improvement |
| Delta loss | Train `0.44962→0.23670→0.11637`; val `0.58665→0.71200→0.89423` | Epoch 1 | Absolute MSE improves at epoch 1, then deteriorates |

Sources:

- `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795/history.json`
- `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771/history.json`
- `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/decoder_depth_2/training/fold_01/20261205_140700_864071/history.json`
- `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253/history.json`

The post-best deterioration is **not** solved. Checkpoint selection is solved to the extent that best saved validation epochs are recorded, but generalization is not.

### 3.4 Latest OMG B2 pilot and source-macro production remediation

The latest OMG pilot used 33 fit/17 inner sources and 135/74 windows. B2 direct MSE history is:

| Epoch | Train step MSE | Inner source-macro supervised MSE |
|---:|---:|---:|
| 1 | 0.326890 | 0.810486 |
| 2 | 0.221266 | 0.455862 |
| 3 | 0.204830 | 0.409427 |

The report's exact direct-arm table gives final fit/inner macro MSE `0.42406/0.40943`; inner-minus-fit is negative `-0.01463`. That can reflect distribution differences and does not establish absence of overfitting.

The latest learning curves show:

- B1 direct: fit/inner `0.42351/0.42152`, selected epoch 3.
- B2 direct: `0.42406/0.40943`, selected epoch 3.
- B2 legacy CCC: `0.44314/0.37997`, selected epoch 3.
- B3 direct: `0.43056/0.42072`, selected epoch 2.
- QSAL direct: `0.43399/0.44106`, selected epoch 2.
- QSAL inner criterion worsens at epoch 3 after the train step loss continues to fall.

Source:

`/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_generalization_forecasting_remediation_v1/selection_and_gap.csv`

### 3.5 OMG three-fold source repeat

The later repeat split direct B2 was not stable across folds:

| Fold | Direct supervised total | Legacy CCC supervised total | Ridge supervised total |
|---:|---:|---:|---:|
| 1 | 0.409427 | 0.379975 | 0.358937 |
| 2 | 0.427195 | 0.520283 | 0.329553 |
| 3 | 0.461246 | 0.801455 | 0.436798 |

Source:

`/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_final_generalization_repeat_v1/fold_summary.csv`

The 3-fold result is strong evidence against universal CCC or neural superiority. It also shows that source-macro selection improves declared checkpoint validity but does not solve generalization.

**Status for A: PARTIALLY SOLVED.**

- Engineering: source-macro/full-split selection is corrected.
- Scientific: CASE still deteriorates after best checkpoints.
- OMG: short inner folds have limited evidence and legacy CCC can catastrophically worsen on later folds.

## 4. Question B: has recognition generalization been solved?

### 4.1 CASE historical/retrospective evidence

Fold-1 physiological ridge recognition:

- Pooled recognition MSE: valence `0.21931`, arousal `0.15525`.
- Pooled recognition CCC: valence `0.4034`, arousal `0.5466`.
- Macro recognition CCC: valence `0.4417`, arousal `0.5059`.
- Worst subject recognition MSE: valence `0.4594`, arousal `0.1713`.

Controlled V2 checkpoint Fold-1 recognition:

- Valence MSE `0.206851`, CCC `0.528717`.
- Arousal MSE `0.163125`, CCC `0.520706`.

Recognition-only V2:

- Total recognition MSE `0.321780` vs joint `0.369977`, about 13% lower.
- Valence CCC `0.589650`; arousal CCC `0.582882`.
- Subject-wise improvement occurred for all five validation subjects, but one was negligible.

This is measurable retrospective subject-disjoint recognition improvement, not robust population generalization.

The CASE causal study confirms that historical inputs are retrospective. Whole-participant moments and interpolation can use information beyond the prediction cutoff. The prospective causal export is blocked: raw DAQ recordings and trusted acquisition-boundary manifests were not found.

Source:

- `/hpc/home/chandrayan/projects/Thesis-CASE-Causal-Information-V1/docs/research/CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md`
- `/hpc/home/chandrayan/projects/Thesis-CASE-Causal-Information-V1/reports/case_causal_information_v1/acquisition_boundary_audit.json`
- `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795/history.json`

The video/phase control reaches stronger recognition association, valence CCC `0.6960` and arousal CCC `0.7382`, indicating shared stimulus timing can explain part of apparent generalization.

### 4.2 OMG source-generalization evidence

Matched inner one-fold results:

| Method | Recognition MSE V/A | Forecast MSE V/A |
|---|---:|---:|
| Training mean | `0.16053 / 0.04708` | `0.14995 / 0.05089` |
| Training ridge | `0.14239 / 0.03934` | `0.11950 / 0.04747` |
| B2 direct MSE | `0.15960 / 0.04648` | `0.14671 / 0.05001` |
| B2 legacy CCC | `0.13934 / 0.04585` | `0.14201 / 0.04952` |

The ridge beats B2 direct and legacy CCC on forecast MSE in both channels. The legacy CCC arm improves some recognition association in one pilot, but the three-fold repeat shows no stable advantage.

The final OOF paired effects against ridge include:

- Legacy CCC vs ridge: valence recognition macro MSE delta `+0.01671`, with bootstrap interval `[-0.00702,+0.03960]`.
- Legacy CCC vs ridge: arousal recognition macro MSE delta `+0.03436`, interval `[+0.00849,+0.06457]`.
- Direct vs ridge: valence recognition macro MSE delta `+0.02529`, interval `[-0.00362,+0.05455]`.

These are positive model-minus-ridge MSE values, so ridge is better. Not every interval excludes the null.

Source:

`/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_final_generalization_repeat_v1/oof_paired_effects.json`

**Status for B: PARTIALLY SOLVED.**

- CASE: measurable retrospective subject-held-out recognition improvement, but restricted to one fold and offline inputs.
- OMG: ridge is currently stronger than neural models; source-macro performance is not robust across folds.
- Neither dataset has final independent test evidence.

## 5. Question C: has genuine future trajectory forecasting been solved?

### 5.1 CASE historical replay

The 240-window bounded replay reports:

| Learned model | Forecast MSE V/A | Own recognition hold V/A | First-future skill V/A |
|---|---:|---:|---:|
| Scalar B2 | `0.22943/0.24379` | `0.24179/0.23480` | `−0.00009/+0.00029` |
| Waveform B2 | `0.19501/0.18848` | `0.20369/0.18466` | `+0.00021/+0.00010` |

These skill values are effectively zero. At 10 s, V2 first-future displacement skill is `+0.00021/+0.00007`.

Physiology ridge and phase baselines show that forecast-level accuracy can exist without change skill:

| CASE probe | Future MSE V/A | First-future skill V/A |
|---|---:|---:|
| Training mean | `0.30061/0.25229` | zero |
| Physiology ridge hold | `0.22398/0.16008` | zero |
| Physiology ridge level/change | `0.22430/0.15872` | mostly negative |
| Video/phase only | `0.11323/0.09077` | `+0.0272/+0.0103` |

At 10 s, physiology ridge first-future skill is approximately `−0.0536/+0.0070` for valence/arousal. Video/phase shows `+0.0370/+0.0152`.

The video/phase result is only a shared-stimulus control and cannot establish a deployable physiology forecast.

Source:

`/hpc/home/chandrayan/projects/Thesis-CASE-Causal-Information-V1/reports/case_causal_information_v1/`

### 5.2 CASE delta, residual and forecast-only interventions

The saved delta run improved combined V2 MSE to `0.586653` from `0.740918`, but:

- Adjacent-change CCC remained approximately zero.
- Predicted trajectory SD was still far below target SD.
- First-future displacement skill remained effectively zero.

Forecast-only training reduced absolute forecast MSE by about 8.64%, but its recognition head is not trained and change skill did not materially improve.

### 5.3 OMG native and PCHIP targets

Native utterance-level targets use 10 observed steps and 10 scored future steps at 2 Hz. PCHIP targets are retrospective shape-preserving reconstructions and must not be treated as new observed annotations.

Matched B2 change skills in the production pilot:

| Arm | Current-anchor skill V/A | First-future skill V/A |
|---|---:|---:|
| Direct MSE | `−0.00395/−0.02083` | `−0.00012/−0.00007` |
| Legacy CCC | `−0.63106/−0.02600` | `−0.00722/−0.04118` |
| Delta | `−0.15696/+0.00019` | `−0.00011/−0.00004` |
| Residual | `+0.00123/+0.00010` | approximately zero |

Prediction variance ratios for forecast changes are far below target variance; B1/B2/B3/QSAL direct forecasts mostly retain prediction SD ratios near zero or a few percent.

The ridge baseline can beat neural forecast levels:

- Ridge forecast MSE: valence `0.11950`, arousal `0.04747`.
- B2 direct forecast MSE: valence `0.14671`, arousal `0.05001`.

PCHIP coverage sensitivity adds reconstructed windows, but it does not create independent ground-truth trajectories:

| Protocol | Outer windows/sources | Mean adjacent change V/A |
|---|---:|---:|
| N native | 345/14 | `0.01019/0.00519` |
| P cutoff+forecast support | 80/8 | `0.01515/0.00626` |

**Status for C: UNSOLVED.**

No inspected CASE or OMG learned model demonstrates meaningful, reproducible, baseline-beating future-change prediction.

## 6. Question D: have optimizer and engineering fixes solved their root cause?

### 6.1 Optimizer registration

Corrected or guarded:

- OMG historical B2 materializes the lazy concatenation projection before AdamW.
- OMG production gates verify 154 B2 parameter tensors match optimizer coverage.
- CASE fixed-no-history B2 materializes the projection before optimizer construction.
- CASE and OMG strict restore tests pass.

The latest OMG 3-fold repeat reports every direct/CCC/recognition arm with complete optimizer coverage and no missing or duplicate parameter references.

### 6.2 Quantum gradients

The production audit reports:

- B3 theta/phi measurable gradients and parameter updates.
- QSAL Q/K/V theta/phi measurable gradients and parameter updates.
- Circuit updates are not evidence of scientific quantum advantage.

The latest report explicitly states that B3/QSAL CPU simulation still occurs at the circuit boundary on GPU runs.

### 6.3 Masks and checkpoint restoration

Masked-input invariance checks passed for learned missing vectors and fixed zero vectors. Strict in-memory weight restoration passed.

This does not structurally improve masks: it is projector behavior, not an implemented cross-source attention mask for OMG.

### 6.4 Global metrics and checkpoint selection

Corrected:

- Full-split/source-macro MSE selection is implemented.
- Pooled and source-macro metrics are reported separately.
- Batch CCC functional differences are identified.
- Recognition-only checkpoint objectives are marked nonforecasting.

### 6.5 Engineering status

- Lazy B2 projection: **SOLVED for corrected CASE/OMG runners**.
- Quantum circuit parameter registration/backprop: **SOLVED as an engineering capability**.
- Missing-modality mask invariance: **PARTIALLY SOLVED**; current cache representation does not implement valid per-token missing-source removal.
- Strict checkpoint restoration: **SOLVED**.
- Validation degradation: **NOT SOLVED scientifically**.
- Recognition generalization: **NOT SOLVED across folds and baselines**.
- Forecast-change skill: **NOT SOLVED**.

## 7. Required final comparison

| Scientific issue | CASE-V1 | CASE-V2 | OMG latest | Classification | Evidence |
|---|---|---|---|---|---|
| Training convergence | PARTIAL | PARTIAL | PARTIAL | PARTIALLY SOLVED | CASE training falls but held-out rises; OMG step loss falls |
| Validation-loss deterioration | Demonstrated | Demonstrated | Some folds/arms | UNSOLVED | Joint V2 val `0.758625→0.740918→0.863623`; task-only and decoder curves rise |
| Recognition generalization | Moderate Fold 1 | Moderate, subject-variable | Ridge stronger than neural | PARTIALLY SOLVED | V2 recognition CCC ~0.52–0.59; OMG ridge MSE lower |
| Forecast-level accuracy | Weak/moderate | Improved over scalar | Variable; ridge wins | PARTIALLY SOLVED | V2 replay forecast MSE 0.195/0.188; ridge OMG 0.11950/0.04747 |
| Genuine trajectory-change skill | Not solved | Not solved | Not solved | UNSOLVED | V2 replay first-future skill ~0; OMG direct skills near 0 or negative |
| Optimizer correctness | Historical defect corrected | Corrected | Verified | SOLVED engineering | Missing projection guard and no missing optimizer parameters |
| Prospective data validity | Blocked | Retrospective | Native retrospective utterance labels | UNSOLVED/NOT VERIFIED | No raw CASE acquisition boundary; OMG PCHIP is retrospective |
| B1/B2/B3/QSAL benchmark readiness | Historical only | CPU/pipeline ready | Pilot ready, GPU deferred | PARTIALLY SOLVED | 182 CPU tests; no fair repeated GPU benchmark |

## 8. Original problem → attempted remedy → observed result

| Original problem | Remedy attempted | Observed result | Thesis status |
|---|---|---|---|
| Optimizer omits lazy B2 fusion projection | Materialize projection before optimizer | Parameter registration complete | Engineering solved |
| Batch-averaged/unclear checkpoint CCC | Full-split source-macro MSE selection | Correct selection and repeatable reporting | Engineering solved |
| CASE-V1 weak recognition/forecasting | CASE-V2 waveform representation | Fold-1 absolute level improvement | Partial, only retrospective |
| Joint recognition/forecast interference | Recognition-only and forecast-only runs | Corresponding task improves, validation still worsens | Not proof of conflict |
| Forecast trajectory collapse | Delta loss/residual forecasting | Better absolute MSE, little/no change skill | Forecasting remains unsolved |
| CASE generalization shift | Subject-disjoint folds and ridge baselines | High subject variability; shared stimulus shortcut | Not solved |
| OMG poor objective/generalization | CCC+MSE, ridge and source-macro selection | One pilot benefit, inconsistent 3-fold result | Partial |
| Causal/retrospective preprocessing | Causal producer and synthetic controls | Implementation exists; real export blocked | Not verified |
| Quantum comparison | Circuit gradient controls and matched production wrappers | Circuit gradients work; no quantum advantage | Benchmark not ready |

## 9. Smallest justified next research action

No new architecture or large experiment matrix is justified by the evidence.

For CASE, the next action is a **real prospective matched B2 CPU/GPU comparison only after acquisition boundaries and raw DAQ timestamps exist**. The predeclared arms are scalar/historical, waveform/historical, scalar/causal and waveform/causal, but real training must wait for the verified export. Three seeds and matched validation MSE, subject-macro metrics, horizon metrics and change/zero baselines are sufficient; no additional quantum training should precede this information gate.

For OMG, the smallest justified action is:

1. Repeat the matched B2 direct-vs-CCC-vs-ridge contrast across the three predeclared inner folds.
2. Preserve exact source-macro MSE selection and native targets.
3. Compare full pooled/source-macro recognition and forecast levels, plus current-anchor and first-future change skill.
4. Do not submit GPU comparison until all B1/B2/B3/QSAL arm metrics and baselines are frozen.

This action is already implemented by the latest 3-fold repeat and should be reported as completed CPU evidence, not as a reason to train again.

## 10. Thesis-safe wording

Supported wording:

- “We corrected parameter registration and full-split/source-macro checkpoint selection.”
- “CASE-V2 improved retrospective Fold-1 absolute VA estimation relative to matched CASE-V1 under one development protocol.”
- “Ridge baselines were competitive or superior to neural models on held-out OMG inner sources.”
- “Existing learned models did not demonstrate reliable future-change prediction beyond persistence/zero-change baselines.”
- “Quantum circuit parameters were trainable and updated, but this is not evidence of quantum advantage.”
- “CASE prospective generalization remains blocked until verified raw DAQ acquisition boundaries are available.”
- “PCHIP OMG trajectories are retrospective reconstructions, not independently observed continuous annotations.”

Unsupported wording:

- “Validation generalization is solved.”
- “Quantum fusion improves affect recognition or forecasting.”
- “The model predicts future emotional trajectories.”
- “CASE-V2 proves cross-subject generalization.”
- “OMG source-macro results establish official held-out test performance.”

## 11. Exact evidence references

### CASE source and result paths

- Controlled V2 joint history: `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542/history.json`
- Recognition-only history: `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795/history.json`
- Forecast-only history: `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771/history.json`
- Decoder-depth history: `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/decoder_depth_2/training/fold_01/20261205_140700_864071/history.json`
- Delta history: `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253/history.json`
- CASE causal report: `/hpc/home/chandrayan/projects/Thesis-CASE-Causal-Information-V1/docs/research/CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md`
- CASE information reports: `/hpc/home/chandrayan/projects/Thesis-CASE-Causal-Information-V1/reports/case_causal_information_v1/`
- Acquisition audit: `/hpc/home/chandrayan/projects/Thesis-CASE-Causal-Information-V1/reports/case_causal_information_v1/acquisition_boundary_audit.json`

### OMG source and result paths

- Remediation report: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/docs/research/OMG_Optimization_Generalization_and_Forecasting_Remediation_v1.md`
- Learning curves: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_generalization_forecasting_remediation_v1/learning_curves.json`
- Selection gaps: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_generalization_forecasting_remediation_v1/selection_and_gap.csv`
- Selected metrics: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_generalization_forecasting_remediation_v1/selected_metrics.csv`
- Transition strata: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_generalization_forecasting_remediation_v1/transition_strata.csv`
- Three-fold repeat summary: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_final_generalization_repeat_v1/fold_summary.csv`
- Paired effects: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/reports/omg_final_generalization_repeat_v1/oof_paired_effects.json`
- Training implementation: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/training/omg_production_remediation.py`
- Review-only SLURM script: `/hpc/home/chandrayan/projects/Thesis-OMG-Expressive-Information-V1/slurm/omg_production_remediation_review_v1.sbatch`

No listed GPU or SLURM job was executed during this verification.
