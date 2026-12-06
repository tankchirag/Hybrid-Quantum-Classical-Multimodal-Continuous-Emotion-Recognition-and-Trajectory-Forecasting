# CASE-V2 B2: Controlled Ablations, Generalization and Forecasting Diagnostics

**Project:** Hybrid Quantum–Classical Multimodal Emotion Recognition and Trajectory Forecasting
**Research phase:** CASE physiological-domain benchmark, V2
**Document date:** 2026-12-06
**Scope:** Controlled Fold-1 experiments, seed 42
**Status:** Completed experiments and scientific findings; further generalization testing required

---

## 1. Executive Summary

This report consolidates controlled CASE-V2 B2 experiments examining:

1. Original scalar-input CASE-V1 versus waveform-input CASE-V2.
2. Adjacent-step delta-loss intervention.
3. Transformer decoder-depth reduction (4 to 2 layers).
4. Forecasting-only versus joint multitask training.
5. Recognition-only versus joint multitask training.
6. Cross-subject generalization and emotional-displacement prediction.

### Principal findings

- CASE-V2 improves combined validation MSE relative to the matched CASE-V1 baseline.
- Recognition-only training achieves 13.0% lower recognition MSE than joint training.
- Forecasting-only training achieves 8.64% lower absolute forecasting MSE than joint training.
- Recognition-only training improves recognition MSE across all five validation subjects, although one improvement is negligible.
- The two-layer decoder retains substantially more horizon-dependent representation variation but does not improve actual future-change prediction.
- Forecasting-only training does not resolve nearly flat predicted emotional trajectories.
- None of the evaluated interventions establishes meaningful emotional-displacement forecasting skill.
- All scientific conclusions remain limited to one development fold and one random seed.

**Central conclusion:** Absolute VA estimation and genuine emotion-trajectory prediction must be evaluated separately. Better pooled MSE/CCC does not establish correct future emotional dynamics.

---

## 2. Controlled Experimental Protocol

| Property | Controlled setting |
|---|---|
| Dataset | CASE |
| Input representation | CASE-V2 physiological waveforms |
| Architecture | B2 classical baseline |
| Training subjects | 6–25 |
| Validation subjects | 1–5 |
| Sealed subjects | 26–30 |
| Training windows | 28,400 |
| Validation windows | 7,100 |
| Random seed | 42 |
| Batch size | 8 |
| Training epochs | 3 |
| Validation coverage | Complete validation split each epoch |
| Checkpoint | Minimum configured validation objective |
| Recognition target | Continuous valence and arousal |
| Forecast target | 20 future VA samples |
| Horizon sampling | 2 Hz |
| History-label input | Disabled |

The sealed test subjects were not accessed in these experiments.

### Controlled epoch schedule hashes

| Epoch | SHA-256 |
|---|---|
| 1 | `a67b7ef17661bbd3b78b75d41e20b300d8497a86b411f38118130ce2b1ce3e69` |
| 2 | `243e5743956892fbc23d7ffe57ade966198c1a4305cf0cbf3c284227678bc720` |
| 3 | `d1253026ef771a25220917749d85b02cc1524fb34f046f6a2bb9ef50f3843b23` |

These hashes were verified in the completed controlled training logs.

### Generalization caveats

- Validation subjects are disjoint from training subjects.
- Validation windows overlap and are statistically correlated.
- Results represent one fold and one initialization seed.
- Validation also determines the selected checkpoint.
- Full-recording physiological normalization is not strictly causal.
- No independent sealed-test estimate is reported.
- Some GPU operations are nondeterministic.

---

## 3. Controlled CASE-V1 versus CASE-V2

| Metric | CASE-V1 B2 | CASE-V2 B2 |
|---|---:|---:|
| Combined validation MSE | 0.977168 | 0.740918 |
| Recognition valence CCC | 0.1624 | 0.5287 |
| Recognition arousal CCC | 0.1791 | 0.5207 |
| Forecast valence CCC | 0.2957 | 0.5468 |
| Forecast arousal CCC | 0.2687 | 0.5106 |

The matched CASE-V2 experiment reduces combined validation MSE by approximately 24.2%.

This is a result under the controlled Fold-1 training protocol, not a universal model-superiority claim.

Original V2 run:

`runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542`

Selected baseline checkpoint: epoch 2.

Original four-layer model parameter count: 8,123,204.

---

## 4. Adjacent-Delta-Loss Ablation

The adjacent-delta intervention adds a temporal difference objective:

\[
\mathcal{L} =
\mathcal{L}_{rec} +
\mathcal{L}_{fore} +
\lambda_{\Delta}\mathcal{L}_{adjacent\Delta},
\qquad \lambda_{\Delta}=1.
\]

| Metric | Original V2 | V2 + Delta Loss |
|---|---:|---:|
| Combined validation MSE | 0.740918 | 0.586653 |
| Selected epoch | 2 | 1 |

The absolute validation objective improves by approximately 20.8%.

However:

- Adjacent-change CCC remains approximately zero.
- Predicted trajectory variation remains far below ground-truth variation.
- Multihorizon displacement skill remains approximately zero.
- Improved absolute MSE does not imply useful future-change prediction.

Delta-loss run:

`runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253`

---

## 5. Decoder-Depth Ablation

### Hypothesis

The original four-layer Transformer decoder progressively suppresses distinct future-horizon representations.

### Controlled architectural change

| Property | Original B2 | Decoder-depth ablation |
|---|---:|---:|
| Transformer encoder layers | 4 | 4 |
| Transformer decoder layers | 4 | 2 |
| Parameters | 8,123,204 | 6,016,324 |
| Training objective | Joint MSE | Joint MSE |

The two-layer architecture uses approximately 25.9% fewer parameters. Therefore, the ablation is not parameter-matched.

### Absolute prediction

| Metric | Four layers | Two layers |
|---|---:|---:|
| Combined validation MSE | 0.740918 | 0.713192 |
| Recognition valence CCC | 0.5287 | 0.5710 |
| Recognition arousal CCC | 0.5207 | 0.5087 |
| Forecast valence CCC | 0.5468 | 0.5803 |
| Forecast arousal CCC | 0.5106 | 0.5446 |

Combined MSE improves by approximately 3.74%.

### Decoder representation variation

| Metric | Four layers | Two layers |
|---|---:|---:|
| RMS horizon SD | 0.00120991 | 0.13202157 |
| Relative variation | 0.00122035 | 0.13269928 |

The two-layer decoder retains approximately 109 times more measured horizon variation.

However, this variation does not establish correct emotional dynamics.

### Multihorizon displacement skill

| Channel | Horizon | Four layers | Two layers |
|---|---|---:|---:|
| Valence | 2 s | -0.000028 | -0.073873 |
| Valence | 5 s | -0.000104 | -0.026015 |
| Valence | 9.5 s | +0.000100 | -0.008253 |
| Arousal | 2 s | +0.000118 | -0.038066 |
| Arousal | 5 s | +0.000001 | -0.011847 |
| Arousal | 9.5 s | +0.000063 | -0.013185 |

All six two-layer displacement skill scores are negative.

**Interpretation:** Reducing decoder depth preserves representation variation but does not recover useful future-change prediction.

Training run:

`runs/case_v2/decoder_depth_2/training/fold_01/20261205_140700_864071`

Frozen evaluation:

`runs/case_v2/decoder_depth_2/evaluations/fold01_12281`

---

## 6. Three-Way Multitask Training Ablation

### Research hypothesis

Recognition and forecasting supervision may compete during optimization of the shared physiological, fusion and temporal representations.

The standard joint objective is:

\[
\mathcal{L}_{joint}
=
\mathcal{L}_{recognition}
+
\mathcal{L}_{forecasting}.
\]

The two task-specific interventions are:

\[
\mathcal{L}_{recognition-only}
=
\mathcal{L}_{recognition}
\]

and

\[
\mathcal{L}_{forecast-only}
=
\mathcal{L}_{forecasting}.
\]

The original four-layer B2 architecture and 8,123,204 model parameters are retained.

### 6.1 Recognition results

| Metric | Joint B2 | Recognition Only |
|---|---:|---:|
| Valence MSE | 0.206851 | 0.174730 |
| Arousal MSE | 0.163125 | 0.147051 |
| Total recognition MSE | 0.369976 | 0.321780 |
| Valence CCC | 0.528719 | 0.589649 |
| Arousal CCC | 0.520708 | 0.582880 |

Recognition-only training reduces pooled recognition MSE by approximately 13.0%.

Both channel MSE and CCC improve.

Recognition-only training run:

`runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795`

Frozen paired evaluation:

`runs/case_v2/recognition_only/evaluations/fold01_12435`

### 6.2 Subject-wise recognition generalization

MSE is the sum of valence and arousal recognition MSE.

| Validation subject | Joint | Recognition Only | Difference |
|---|---:|---:|---:|
| 1 | 0.774411 | 0.730046 | -0.044365 |
| 2 | 0.179250 | 0.178297 | -0.000953 |
| 3 | 0.192459 | 0.162379 | -0.030080 |
| 4 | 0.386707 | 0.255643 | -0.131064 |
| 5 | 0.317050 | 0.282537 | -0.034514 |

Recognition-only MSE improves for all five unseen validation subjects, with a negligible improvement for Subject 2.

This is evidence of improved validation recognition under the task-specific protocol, not proof of population-wide generalization.

### 6.3 Forecasting results

| Metric | Joint B2 | Forecast Only |
|---|---:|---:|
| Valence MSE | 0.200473 | 0.186492 |
| Arousal MSE | 0.170467 | 0.152416 |
| Total forecast MSE | 0.370940 | 0.338908 |
| Valence CCC | 0.546813 | 0.518841 |
| Arousal CCC | 0.510622 | 0.536424 |

Forecast-only training reduces pooled absolute forecast MSE by approximately 8.64%.

CCC changes are mixed between channels.

Forecast-only training run:

`runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771`

Frozen paired evaluation:

`runs/case_v2/forecast_only/evaluations/fold01_12417`

### 6.4 Subject-wise forecasting generalization

MSE is the sum of valence and arousal forecasting MSE.

| Validation subject | Joint | Forecast Only | Difference |
|---|---:|---:|---:|
| 1 | 0.780939 | 0.661829 | -0.119110 |
| 2 | 0.170819 | 0.170781 | -0.000039 |
| 3 | 0.213029 | 0.226847 | +0.013818 |
| 4 | 0.395394 | 0.327011 | -0.068383 |
| 5 | 0.294521 | 0.308072 | +0.013551 |

Forecast-only training gives substantial gains on Subjects 1 and 4, negligible change on Subject 2, and worse results on Subjects 3 and 5.

### 6.5 Forecast trajectory variation

| Channel | Joint SD Ratio | Forecast-only SD Ratio |
|---|---:|---:|
| Valence | 0.003330 | 0.002943 |
| Arousal | 0.002417 | 0.002368 |

Both models predict nearly flat future trajectories.

The forecast-only model has no scientifically meaningful improvement in displacement skill or change CCC.

### 6.6 Multihorizon displacement comparison

| Channel | Horizon | Joint Skill | Forecast-only Skill |
|---|---|---:|---:|
| Valence | 2 s | -0.0000277 | +0.0000846 |
| Valence | 5 s | -0.0001045 | +0.0000205 |
| Valence | 9.5 s | +0.0000997 | -0.0000136 |
| Arousal | 2 s | +0.0001180 | +0.0001572 |
| Arousal | 5 s | +0.0000010 | +0.0000303 |
| Arousal | 9.5 s | +0.0000633 | +0.0000168 |

All values are effectively zero in terms of practical forecasting skill.

Thus, removing recognition supervision does not solve emotional trajectory collapse.

### 6.7 Important interpretation constraint

For task-specific runs:

- Recognition-only trains the recognition head, not the forecasting head.
- Forecast-only trains the forecasting head, not the recognition head.
- Outputs from untrained task heads must not be interpreted as valid predictions.
- Task-specific runs use task-specific checkpoint-selection objectives.
- The joint run selects checkpoints using combined validation MSE.

Consequently, a task-specific performance improvement is not sufficient to conclude that recognition and forecasting gradients conflict.

---

## 7. Checkpoint-Selection Audit

We compared all saved validation epochs to determine whether the task-specific advantage was solely due to choosing different epochs.

### Joint training

| Epoch | Recognition MSE | Forecast MSE | Combined |
|---|---:|---:|---:|
| 1 | 0.373932 | 0.384694 | 0.758625 |
| 2 | 0.369977 | 0.370941 | 0.740918 |
| 3 | 0.424474 | 0.439149 | 0.863623 |

Selected epoch: 2.

### Recognition-only training

| Epoch | Recognition MSE |
|---|---:|
| 1 | 0.321780 |
| 2 | 0.357237 |
| 3 | 0.420498 |

Selected epoch: 1.

### Forecast-only training

| Epoch | Forecast MSE |
|---|---:|
| 1 | 0.338908 |
| 2 | 0.374563 |
| 3 | 0.403648 |

Selected epoch: 1.

The task-specific runs outperform the joint run's best available epoch for the respective task.

Therefore, the differences cannot be explained solely by choosing a different epoch from the existing three joint-training checkpoints.

Nevertheless, the study does not independently establish gradient conflict or distinguish all optimization effects.

---

## 8. Scientific Conclusions

### Supported

1. CASE-V2 improves controlled validation performance over the matched V1 baseline.
2. Recognition-only training improves recognition MSE and CCC on Fold 1.
3. Recognition-only training improves recognition MSE for all five validation subjects.
4. Forecast-only training reduces pooled absolute forecast MSE.
5. Decoder-depth reduction increases horizon-dependent feature variation.
6. Full-validation performance tends to deteriorate after early epochs despite decreasing training loss.

### Not established

1. Useful future-emotional-displacement prediction.
2. Strong cross-fold or cross-seed generalization.
3. Causal proof of recognition/forecasting gradient conflict.
4. Reliable online forecasting under strictly causal preprocessing.
5. Independent sealed-test performance.
6. Quantum advantage in emotion trajectory forecasting.

### Central interpretation

The observations are consistent with limitations in multitask optimization and temporal forecasting objectives.

However, they do not prove that the shared multitask architecture is fundamentally unsuitable.

Explicit future-displacement prediction and gradient-interaction measurements are needed to distinguish these explanations.

---

## 9. Recommended Next Experiments

### Priority A: Gradient interaction diagnostic

Measure recognition and forecasting gradients separately on shared:

- Physiological encoders.
- Fusion module.
- Transformer encoder.

Measure gradient cosine similarity, gradient norm ratios and the fraction of opposing gradient directions across multiple training batches.

Use the existing trained joint model or a controlled training-state checkpoint, with careful documentation of which checkpoint is probed.

### Priority B: Explicit future-displacement learning

Train a horizon-conditioned displacement predictor with targets:

\[
\Delta y_{t,h} = y_{t+h} - y_{t+0.5}.
\]

No future ground-truth labels should enter model inputs.

Evaluate changes against a zero-change predictor, at 2, 5 and 9.5 seconds, and across subjects.

Retain absolute forecasting metrics to detect excessive trajectory fluctuation or level drift.

### Priority C: Generalization

Repeat selected experiments across:

- Multiple subject-disjoint folds.
- Multiple random seeds.
- Per-subject metrics.
- Consistent checkpoint-selection protocols.

Maintain sealed-test isolation until final model selection.

---

## 10. Reproducibility and Experiment Index

### Controlled baseline

- Run: `runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542`
- Gate A: `runs/case_v2/controlled_b2/preflight_fold01_seed42_v1/preflight.json`

### Delta loss

- Run: `runs/case_v2/delta_ablation/lambda_1/fold_01/20261205_122957_680253`

### Decoder depth

- Training: `runs/case_v2/decoder_depth_2/training/fold_01/20261205_140700_864071`
- Evaluation: `runs/case_v2/decoder_depth_2/evaluations/fold01_12281`
- Training commit: `240ae98`
- Evaluation commit: `904b7dd`

### Forecasting only

- Training: `runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771`
- Evaluation: `runs/case_v2/forecast_only/evaluations/fold01_12417`
- Training source commit: `3a238e2`
- Launcher correction: `72dfc67`
- Evaluation commit: `319c112`

### Recognition only

- Training: `runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795`
- Evaluation: `runs/case_v2/recognition_only/evaluations/fold01_12435`
- Training commit: `9e0463a`
- Evaluation commit: `8ca6547`

### Source and artifacts

Relevant implementations reside in:

- `training/`
- `models/wrappers/`
- `models/temporal/`
- `tools/diagnostics/`
- `slurm/`

Numerical results in this report were transcribed from completed run summaries, history logs and frozen evaluation outputs. The original JSON reports remain the authoritative machine-readable records.

---

## 11. Research Status

| Research component | Status |
|---|---|
| CASE-V2 controlled baseline | Complete |
| Delta-loss ablation | Complete |
| Decoder-depth ablation | Complete |
| Forecasting-only ablation | Complete |
| Recognition-only ablation | Complete |
| Checkpoint-selection audit | Complete |
| Subject-disjoint Fold-1 validation | Complete |
| Gradient conflict analysis | Planned |
| Explicit displacement forecasting | Planned |
| Multi-fold / multi-seed generalization | Pending |
| Sealed final test | Not performed |

**Final research position:** Task-specific training provides better development-fold performance on its corresponding objective. Nevertheless, genuine multi-step emotion-trajectory forecasting remains unresolved, and robust generalization requires additional independent experiments.
