# Independent Scientific Root-Cause Investigation

**Project:** Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting  
**Institution:** Technische Hochschule Ingolstadt (THI)  
**Audit date:** 2026-12-06  
**Integrated baseline:** `a3a696e17ccb831706b4e245acee4caf72c3f0d6`  
**Branch:** `integration/shared-framework`  
**Scope:** Read-only implementation and artifact investigation; no source edits, training, checkpoint changes, commits, or GPU jobs were performed.

## 1. Executive summary

The most defensible conclusion is that the project has improved its **software and evaluation discipline**, but has not established a reliable, deployable, multi-step emotion forecasting system. This is especially clear for genuine within-trajectory displacement: CASE-V2 and OMG models can sometimes estimate future absolute VA levels, yet their future differences remain weak or nearly flat.

The strongest verified findings are:

1. **CASE-V2 Fold 1 recognition and absolute forecasting improve over matched CASE-V1 inputs.** The saved controlled CASE-V2 B2 checkpoint reports combined validation MSE `0.740918`, with recognition CCC approximately `0.529`/`0.521` and pooled forecast CCC approximately `0.547`/`0.511` for valence/arousal. The corresponding controlled CASE-V1 comparison is weaker. These results are useful but limited to one development fold and one seed.

2. **The full CASE joint objective exhibits overfitting or generalization deterioration.** For the controlled Fold-1 V2 joint run, training loss decreases from `0.449266` to `0.116643` across epochs while validation loss rises from `0.758625` to `0.863623` after epoch 2. Epoch 2 is the selected checkpoint, not evidence of successful continued learning through epoch 3.

3. **Current future predictions are not meaningful displacement forecasts.** Saved CASE-V2 delta and trajectory analyses report adjacent-change CCC near zero, future-change variance far below target variation, and multihorizon displacement skill effectively zero. Pooled future-level CCC is not valid evidence for actual trajectory forecasting.

4. **Task-specific CASE-V2 training can improve each corresponding absolute-estimation task.** Recognition-only MSE is `0.321780` versus joint `0.369977` (about 13% lower), and forecast-only MSE is `0.338908` versus joint `0.370941` (about 8.64% lower). This does not establish multitask gradient conflict; the task-specific runs use task-specific heads, losses and checkpoint objectives and are not matched to a joint diagnostic.

5. **OMG development validation does not support a quantum advantage.** The saved four-method validation reports show B2 as the strongest B2-like CCC in several terms, while QSAL has slightly lower forecast RMSE than B3/B1 for some dimensions. Every OMG neural method was worse than a leakage-free training-mean RMSE baseline. The experiment was a 345-window, single-seed development split, not a held-out scientific benchmark.

Confirmed implementation defects distinguish from probable optimization and data limitations:

- **Confirmed:** the original `UnifiedConcatFusion` creates `to_transformer` lazily during the first forward pass (`models/fusion/unified_concat_fusion.py:75-99,165-185`). If a baseline B2 runner builds the optimizer before materializing this layer, the projection is absent from the optimizer. CASE has a corrective subclass and OMG has an explicit materialization helper, but ordinary baseline B2 use may remain vulnerable.
- **Confirmed in the OMG bridge:** modality masks are deliberately not consumed by the CASE-derived baseline forward contracts (`datasets/adapters/omg_to_case_batch.py:1-74`; `datasets/adapters/omg_training_batch.py:1-86`). The adapter blocks mask-blind OMG training rather than silently training on an unverified mask contract.
- **Probable:** overlapping CASE/OMG windows and pooled window-level metrics underestimate independent subject/sequence dependence and yield optimistic confidence.
- **Probable:** the 20- or 10-step objectives reward absolute future levels more strongly than dynamics and therefore encourage mean/level regression.
- **Probable and dataset-dependent:** unobserved annotation delay, physiological subject specificity and slow affect dynamics explain much of the weak individual displacement forecasting.

The three most valuable next diagnostics are:

1. A CPU/no-GPU, subject-stratified CASE label/feature information audit with strong persistence, recognition-hold and mean baselines.
2. A gradient-interference and task-head ablation with shared batches, per-task gradients and one consistent joint checkpoint objective.
3. A multi-fold/multi-seed CASE B2 comparison plus a source-macro OMG evaluation, both reporting displacement/change CCC and prediction/target standard-deviation ratios.

## 2. Research objective alignment

### RQ1 — Quantum fusion

The implementations exist and include trainable PennyLane circuits, but current evidence does not isolate quantum-fusion benefit.

- B3 mean-aggregates source embeddings, angle-encodes 64 features into a qubit vector and applies a `UnifiedPQC` with 4/6/8-qubit support (`models/fusion/pqc_fusion.py:398-499`; `quantum/unified_pqc.py:59-167`).
- QSAL creates quantum Q/K/V representations and applies Gaussian rather than dot-product attention (`models/fusion/qsal_fusion.py:220-265,328-520`; `models/attention/gaussian_attention.py:112-155`).
- RQ1 cannot be answered by runtime, trainability or parameter count alone. A defensible result requires capacity-matched, single-seed and multi-seed comparisons against B1/B2, matched input encoders, matched optimizer budgets and matched checkpoint objectives.
- OMG only reports the four methods on a source-disjoint development split. CASE matched four-method Fold-1 training is partly preflight/smoke-based or was not completed across every fold. It is therefore insufficient for a quantum generalization claim.

### RQ2 — Recognition

CASE-V2 has a demonstrated within-fold recognition improvement versus V1 under a controlled 28,400/7,100-window setup. OMG recognition is weak and several dimensions under the training mean. The evidence supports a narrower conclusion: **some representation changes improve absolute recognition on matched CASE development subjects**, not that a quantum component improves recognition.

The recognition head predicts from the final encoder state (`models/heads/recognition_head.py:72-94`). It is a valid current-label prediction contract for the final observed timestep, but it must be distinguished from online deployment with noisy or missing inputs.

### RQ3 — Forecasting

The decoder has 20 CASE or 10 OMG forecast queries and returns per-horizon outputs (`models/temporal/transformer_ed.py:278-304,350-390`; `models/heads/forecasting_head.py:88-120`). CASE and OMG can learn absolute future levels to varying degrees. Neither dataset currently provides a verified demonstration of genuine dynamic trajectory skill.

### Dataset substitution

CASE and OMG do not answer the same scientific question:

- CASE supplies synchronized physiology and 20 Hz-style annotations down to a 2 Hz window contract, with 60 s history and 10 s future.
- OMG supplies facial, audio and linguistic features in a native utterance sequence, with 10-time-step history and 10-time-step forecast and source-disjoint partitions.
- CASE is within-person physiology and can test subject-independent transfer. OMG is expressive/multimodal and is currently a candidate development dataset, not a final approved benchmark.
- Cross-dataset numerical CCC/MSE comparisons are not meaningful without source distributions, sequence dependence and target construction taken into account.

## 3. Reconstructed executable architecture

### CASE-V2

Raw data flow:

1. `CaseV2IndexedDataset` loads a development Fold-1 CSV manifest and resolves V2 waveforms plus V1 targets by filename.
2. Each item is 120 frames by 8 channels by 500 waveform samples: `(120,8,500)`.
3. V1 supervision is reused: `label_history` `(120,2)` and future `y` `(20,2)`.
4. `CaseTrainingAdapter` defines recognition as the final history value and forecasts as the 20 future values.
5. Every channel becomes `(B,120,500)`, then `WaveformFrameEncoder` maps the 500-sample frames to embeddings. The CASE-V2 wrapper replaces only the encoders and retains B2 temporal/heads/losses.
6. B2 projects each 128-D embedding token to 64-D, concatenates modalities, projects to transformer dimension 256, then runs a 4-layer encoder/decoder shared by recognition and forecasting.
7. Recognition uses only `encoder_outputs[:,-1]`; forecasting uses 20 decoder query outputs.

Relevant source:

- `datasets/wrappers/case_v2_indexed_dataset.py:1-102`
- `datasets/adapters/case_training_adapter.py:28-91`
- `models/wrappers/case_v2_b2.py:1-31`
- `models/heads/recognition_head.py:72-94`
- `models/heads/forecasting_head.py:88-120`
- `models/temporal/transformer_ed.py:278-304,350-390`

### OMG

1. `OMGNativeVAWindowDataset` loads immutable NPZ windows only in development train/validation partitions. It verifies window/horizon shape, contiguous timestamps, source-disjoint partition, target provenance and NPZ hashes.
2. Inputs are video/audio/text history `(B,T,D)` plus modality masks `(B,T)`, with `T=10` and `H=10`.
3. The CASE-to-OMG adapter converts native targets to recognition/forecast dictionaries and retains masks separately.
4. The shared training batch contract prohibits ground-truth VA history and enforces exact modality names and shapes.
5. Saved four-method runners use pretrained/frozen multimodal feature caches and `AdamW` on the CASE-derived model interface.

Relevant source:

- `datasets/loaders/omg_native_va_window_dataset.py:37-145`
- `datasets/adapters/omg_to_case_batch.py:1-74`
- `datasets/adapters/omg_training_batch.py:1-86`
- `evaluation/evaluate_omg_checkpoints.py:250-360`
- `evaluation/analyze_omg_validation.py:90-210`

## 4. Data and target audit

### CASE splits and leakage

The CASE Fold-1 contract uses participants 6–25 for training and 1–5 for validation. Subjects 26–30 are sealed and are rejected from the V2 development dataset. The V2 manifest contract explicitly requires 28,400 training and 7,100 validation windows.

Potential leakage and dependence:

- The windows slide one step and overlap heavily, so 28,400 and 7,100 are **not** independent observations.
- Train/validation subject disjointness is verified, but within-subject autocorrelation means effective sample size is much smaller.
- The pooled metrics concatenate all overlapping windows and horizon positions and do not macro-average participants or sequences.
- The V2 data is matched to the V1 manifest by subject/video/window identity, supporting the controlled representation comparison.
- V2 retains V1 label targets rather than creating independent V2 annotation targets. This is scientifically appropriate for representation ablation but cannot test a different annotation/preprocessing process.

### CASE normalization

CASE configuration uses subject-level z-score normalization and 2 Hz harmonization; labels are scaled to `[-1,1]` (`configs/datasets/case.yaml:36-100,220-260`). `SubjectNormalizer` computes each subject's full dataframe mean and standard deviation. For held-out subjects this is retrospective only within a subject, but in current processed artifacts it may use the entire subject recording rather than a strictly online prefix.

This is a **probable methodological limitation**, not a confirmed label leak: it is more restrictive than online z-score normalization and can change attributions near distribution boundaries.

### CASE target alignment

The config specifies 120 history steps and 20 forecast steps at 2 Hz, corresponding to 60 s and 10 s. The V2 loader confirms `offset == start-1`, so the waveform slice is aligned to the V1 window convention. It also rejects nonfinite targets and sealed subjects.

The remaining unverified issue is source-level sensor/annotation clock delay. The 1 kHz waveform frame and 20 Hz/2 Hz annotation contract do not by themselves prove that the annotation represents affect during the waveform's exact interval.

### OMG target and data provenance

OMG is source-disjoint and no ground-truth VA history enters the predictor. The native loader requires future timestamps strictly after cutoff and contiguous 0.5 s grids. However, targets are reconstructed from utterance-span annotations, and the report itself calls the source status pilot/candidate rather than final benchmark approval.

Other limitations:

- 345 validation windows from 1517 training windows is small.
- Only one seed and one development split are in the saved report.
- There is no official held-out test access.
- Overlapping validation windows are explicitly counted as dependent samples.
- No subject/source macro metric or utterance-level deduplication is reported.

## 5. Recognition failure investigation

### What is verified

CASE joint recognition reaches moderate held-out Fold-1 CCC and recognition-only training improves pooled valence/arousal MSE. Subject-wise recognition improves for all five Fold-1 subjects, although one improvement is nearly negligible. It remains highly variable: the saved delta comparison shows Subject 1 much weaker than Subjects 2–5.

### Probable causes ranked

1. **Subject-dependent physiology and normalization shift.** CASE physiology differs strongly between people; per-subject z-score normalization removes absolute scale but cannot remove response-pattern shifts.
2. **Low effective signal content.** Physiological affect correlations are noisy and may be indirect, especially without a large multi-subject calibration set.
3. **Capacity mismatch and regularization.** CASE encoders and a 256-D temporal model are substantially larger than the small 30-participant dataset. Training loss decreases rapidly and validation loss reverses after epoch 2.
4. **Poor temporal abstraction.** The recognition head uses only the final encoder state and not an explicit pooled or uncertainty-aware recognition estimate.
5. **Autocorrelation and overcounting.** Pooled window metrics can exaggerate precision and hide strong subject-level variability.
6. **Weak encoders.** CASE-V2 waveform encoders improve matched V1 performance, but the remaining representation may lose long-range low-frequency affect information or optimize frame-level MSE rather than subject-general features.

The OMG saved recognition results are even weaker: valence CCC reaches only `0.198` for B2, arousal CCC is positive only in B2 at `0.097`; B1, B3 and QSAL have negative/near-zero arousal CCC. All four models have worse RMSE than the training mean.

## 6. Forecasting failure investigation

### Absolute forecasting versus dynamics

CASE absolute forecasting CCC is approximately `0.5` for valence/arousal in the joint V2 checkpoint, but this does not imply forecasting movement. It is possible for a model to predict the subject/window mean accurately while remaining nearly constant across future horizons.

Saved evidence confirms this concern:

- The prediction/target SD ratios are substantially below 1 for the trajectory dimensions.
- Change/adjacent-difference CCC is approximately zero.
- Recognition hold is competitive with or better than the same model in several CASE comparisons.
- Forecast-only B2 is nearly flat, and the recognition-only forecasting diagnostic has negative or near-zero forecast CCC because the forecast head was not trained.
- Delta loss modestly improves absolute MSE but does not produce meaningful change correlation or displacement.

### Why MSE permits collapse

The base objective is an average of four MSE terms. Forecasting error is flattened across `B×H×2`, so a constant or slowly varying trajectory can obtain low error when target variance is mostly between subjects/windows. Adjacent-delta loss was added, but it is a scalar penalty and does not test probability calibration or horizon-specific dynamics. The delta weight can therefore trade absolute level accuracy for unstable fluctuation without reliably improving held-out change correlation.

### Forecast decoder causality

The query tokens are learned fixed vectors and the decoder attends to encoded context. For CASE, the no-history configuration removes privileged VA history and forces future prediction from physiology. For OMG, the native loader also supplies no VA history. This is scientifically better than an oracle-VA model, but it makes forecasting intrinsically harder and may exceed information available in the cache.

### Information-content uncertainty

The present evidence does not prove that CASE or OMG targets contain enough independent future-affect signal at the evaluated horizons. Before claiming model failure, the following baselines are required:

- Training-label mean
- Latest-observation persistence
- Recognition-hold
- Linear autoregressive VA baseline, if legitimately deployable
- Pooled and subject-macro metrics

The OMG mean baseline already shows that the present neural forecasts do not beat it in RMSE.

## 7. Generalization and validation-gap analysis

The CASE epoch trajectory is the strongest evidence of a validation gap:

| Epoch | Joint CASE-V2 train loss | Joint CASE-V2 validation loss |
|---|---:|---:|
| 1 | 0.449266 | 0.758625 |
| 2 | 0.241808 | 0.740918 |
| 3 | 0.116643 | 0.863623 |

This pattern is evidence of overfitting or validation-distribution mismatch. It is not proof of implementation leakage because subject splits are disjoint and manifests are hash/identity checked. Likely contributors are model capacity, short 3-epoch optimization, participant shift, overlapping windows and target noise.

Cross-subject differences are substantial. In the saved CASE delta evaluation, Subject 1 recognition/forecast CCC is low while Subjects 2–5 are much stronger. Thus pooled Fold-1 conclusions depend on subject composition and are not population estimates.

For OMG, saved validation loss also plateaus/increases after best epochs and no official test or repeated-seed uncertainty is available. The report is explicit that it is development-only.

## 8. B1/B2/B3/QSAL architecture comparison

| Family | Actual fusion difference | Shared components | What is supported |
|---|---|---|---|
| B1 | Classical multihead attention across modality tokens, mean pooling and a 64→256 projection | Same encoders where applicable, transformer temporal model, heads | Classical token interaction baseline |
| B2 | 64-D modality projections concatenated, then a linear 64×N→256 transform | Transformer temporal model and heads | Simple classical fusion baseline |
| B3 | Mean source aggregation, 64→4/6/8 angle encoding, trainable PQC and 4/6/8→256 projection | Transformer temporal model and heads | Trainable pure-PQC fusion |
| QSAL | Quantum Q/K/V circuits with Gaussian kernel attention and source pooling | Transformer temporal model and heads | Hybrid quantum–classical attention |

### Capacity fairness

The nominal 4-layer B2 CASE checkpoint is 8,123,204 parameters. V1/V2 controlled comparisons use the same window identities and training schedule but different encoders. The parameter count is not matched to B1/B3/QSAL unless parameter budgets are explicitly tabulated.

The V2 controlled B2 retains a 4-layer decoder in the joint checkpoint. The 2-layer decoder has 6,016,324 parameters and is therefore a capacity ablation, not a parameter-matched decoder-depth comparison. It improves horizon-dependent variation, but not a displacement claim.

### Quantum gradient behavior

`UnifiedPQC.forward` moves flat angles and parameters to CPU for the configured simulator while restoring the result to the angle tensor device. The code explicitly preserves differentiability rather than detaching. Quantum Q/K/V gradients can therefore flow in QSAL, and B3 has trainable `theta`/`phi`.

Nevertheless, gradient presence does not prove scientific contribution:

- The circuit output dimension is small (4–8 qubits).
- Quantum output is immediately followed by classical projection.
- A B2 classical concatenation baseline may have much larger parameter capacity.
- Quantum runtimes are reported separately from controlled scientific performance.
- There is no established ablation replacing quantum circuits with random, frozen or classical controls matched to parameter budget.

## 9. Code-level defects and risks

### Definite/confirmed

1. **B2 lazy projection registration**

   - Files: `models/fusion/unified_concat_fusion.py:75-99,165-185`
   - The projection is `None` at initialization and is allocated in `forward`.
   - Risk: optimizer construction before first forward omits `to_transformer` parameters.
   - Mitigation in CASE: `FixedNoHistoryB2` materializes it before optimizer construction (`training/train_case_b2_fixed_no_history.py:28-43`).
   - Mitigation in OMG B2: `initialize_model_parameters` is called before optimizer creation (`training/train_omg_b2_full.py:135-145`).
   - Residual risk: ordinary base B2 runners or external calls that build optimizer before forward are not protected.

2. **B2 projection registration in CASE four-method runner**

   - The four-method runner materializes B2 before optimizer construction and verifies registration. It is a controlled mitigation, not evidence that historical uncorrected runs were scientifically valid.
   - Historical CASE experiments must be mapped to exact commits/runners before interpreting them.

### Probable defects requiring confirmation

1. **Metric aggregation by overlapping windows**

   - CASE saved histories and evaluation count 142,000 forecast points by pooling 7,100×20 windows. OMG explicitly acknowledges 345×10 pairs and overlapping windows.
   - This may reduce uncertainty and inflate apparent effective evidence. It does not invalidate mean absolute metrics but does weaken confidence and statistical comparisons.

2. **Validation and test distributions**

   - CASE uses fixed contiguous subjects and OMG uses source-disjoint utterances. The project has not yet established multi-fold subject uncertainty or official OMG test performance.

3. **Label history and no-history mismatch**

   - `BaselineB2` can enable history injection, but the controlled CASE and OMG runs explicitly disable it. Historical docs/configs must not be used to interpret no-history runs unless the runner is verified.
   - Recognition-only and forecast-only runs leave the untrained head random/untrained and must never be reported as valid joint predictions.

4. **Mean-batch pooled loss**

   - Subject imbalance is avoided in CASE by grouped batch scheduling, but window counts still differ by subject. The training objective treats each window equally rather than weighting subjects equally.
   - OMG 1517/345 train/validation windows are not adjusted for source count or utterance dependence.

## 10. Previous experiment evidence table

| Experiment | Hypothesis | Verified evidence | Limitation/conclusion |
|---|---|---|---|
| CASE-V1 matched V1/V2 B2 | Raw waveforms improve recognition/forecasting versus scalar features | V2 combined MSE `0.740918` vs V1 `0.977168`; CCC improves substantially | One fold/seed; representation and parameter budget differ; no quantum claim |
| CASE-V2 joint B2 | Joint objective learns recognition and future trajectories | Epoch 2 selected at combined MSE `0.740918`; epoch 3 deteriorates to `0.863623` | Strong absolute model but limited generalization evidence |
| CASE-V2 recognition-only | Removing forecast supervision improves current recognition | Recognition MSE `0.321780` vs joint `0.369977`; all five subjects improve | Task-specific objective, untrained forecast head; no gradient-conflict proof |
| CASE-V2 forecast-only | Removing recognition supervision improves future absolute forecasting | Forecast MSE `0.338908` vs joint `0.370941`; change skill remains absent | Mixed CCC changes; untrained recognition head |
| CASE-V2 delta loss | Adjacent-difference loss reduces trajectory collapse | Combined MSE `0.586653`; change CCC remains ~0 and SD ratio remains low | Not a successful trajectory-forecasting intervention |
| CASE-V2 decoder-depth | Fewer decoder layers improve efficiency and horizon variation | 2-layer model 6.016M vs 8.123M; combined MSE `0.713192` | Not parameter-matched; no change skill conclusion |
| CASE four-method Fold-1 | B1/B2/B3/QSAL can be compared in a controlled setting | Fold-1 protocols, checkpointing and smoke/forward guards | Full multiseed and more folds remain required |
| OMG four-method development | Four modalities/models beat simple baselines | Four methods trained and evaluated; B2 strongest global CCC, QSAL smallest forecast RMSE | Mean baseline beats every model; 345-window dev split; one seed |

All metrics above are from saved or source-verified artifact/report evidence where stated. Documentation-only claims are not represented as primary evidence.

## 11. Ranked root causes

| Rank | Root cause | Confidence | Scientific impact | Diagnostic cost |
|---|---|---|---|---|
| 1 | Target dynamics and signal-to-noise limit | High probability | High | Low CPU |
| 2 | Subject distribution shift/limited 30-subject CASE sample | High | High | Low-to-medium |
| 3 | Objective collapses toward absolute levels/means | Verified in current experiments | High | Low |
| 4 | Overlapping-window/window-level metrics inflate effective evidence | Confirmed methodology risk | High | Low |
| 5 | Model capacity/early-epoch overfitting | Confirmed in CASE epoch curves | Medium–high | Medium |
| 6 | B2 lazy projection registration outside fixed runners | Confirmed defect | Medium for affected historical runs | Low |
| 7 | Shared task gradient conflict | Unresolved | Medium | Medium CPU/GPU |
| 8 | Quantum circuit/fusion not adding information | Probable | High for RQ1 | Medium–high |
| 9 | OMG cache modality quality/missing modality semantics | Probable | High for OMG RQ2/RQ3 | Medium |
| 10 | Incorrect label or source clock alignment | Unconfirmed, severe if present | High | Low-to-medium |

## 12. Proposed solutions and falsifiable experiments

### A. Information-content baseline audit

- Hypothesis: weak dynamics are intrinsic because CASE/OMG targets contain little predictable displacement beyond persistence/mean.
- Evidence: almost-flat CASE trajectories and OMG mean baseline superiority.
- Files: `evaluation/case_trajectory_metrics.py`, `evaluation/analyze_omg_validation.py`, CASE/OMG datasets.
- Smallest experiment: compute latest-observation, mean, autoregressive and recognition-hold baselines on Fold-1 and OMG validation.
- Correct: neural model improves displacement CCC/MSE over autoregressive or hold baselines and is stable across horizons.
- Falsifies: no deployable baseline is exceeded and change predictions remain below target SD.
- Risks: baselines must use only legal information; no future labels or validation fit.
- Resources: CPU, small.
- Impact: RQ2/RQ3.

### B. Multitask gradient interference

- Hypothesis: recognition and forecasting gradients compete in shared encoders/fusion.
- Evidence: task-specific CASE runs improve their own task; no direct gradient cosine/orthogonality evidence exists.
- Files: `training/trainer.py`, `training/losses.py`, `training/train_case_v2_*`.
- Smallest experiment: log recognition/forecast gradient cosine and gradient-norm ratio on the same Fold-1 batches; then test task weights `0.25/0.5/1/2/4` with a consistent selection objective.
- Correct: a weight setting improves both tasks on held-out subjects over the joint baseline.
- Falsifies: task improvement only follows task-specific data/checkpoint and no shared gradient conflict is observed.
- Risks: many runs and checkpoint reuse; use 3 seeds.
- Resources: 1–3 GPU folds.
- Impact: RQ2/RQ3.

### C. Subject-stratified model selection

- Hypothesis: pooled validation MSE selects models that favor easy subjects.
- Evidence: CASE Subject 1 errors are much larger than Subjects 2–5.
- Files: `training/trainer.py`, `tools/diagnostics/`.
- Smallest experiment: macro-average subject MSE/CCC and worst-subject metrics during selection.
- Correct: subject-macro and pooled gains improve together.
- Falsifies: pooled gain comes only from 1–2 subjects.
- Resources: low; existing checkpoints.
- Impact: RQ2/RQ3 generalization.

### D. Quantum vs classical frozen controls

- Hypothesis: QSAL/B3 performance exceeds B1/B2 due to quantum interactions.
- Evidence: OMG shows no mean-baseline improvement and mixed model rankings.
- Files: `models/fusion/*`, `quantum/unified_pqc.py`, `training/train_case_four_method_cv.py`.
- Smallest experiment: B1/B2/B3/QSAL capacity-matched controls, plus frozen/random PQC and same parameter budget.
- Correct: quantum model surpasses random/frozen and parameter-matched classical controls over folds/seeds.
- Falsifies: quantum and random circuits perform similarly or B2 wins consistently.
- Resources: several GPU retrains.
- Impact: RQ1.

### E. Forecast objective and horizon ablations

- Hypothesis: absolute MSE is the primary cause of trajectory collapse.
- Evidence: delta loss improves MSE but not displacement.
- Files: `training/case_trajectory_objective.py`, CASE dataloader, forecasting head.
- Smallest experiment: evaluate current residual/persistence targets, first-difference loss and direct-horizon heads against zero/hold baselines.
- Correct: displacement CCC and SD ratio improve without worse absolute MSE.
- Falsifies: only absolute MSE moves; changes remain zero/flat.
- Risks: avoid oracle future history and preserve causal inputs.
- Resources: medium GPU.
- Impact: RQ3.

### F. Label synchronization and sampling audit

- Hypothesis: annotation timing or resampling introduces lag.
- Evidence: source clock alignment is inferred rather than independently proved.
- Files: CASE metadata/synchronization and V2 frame-offset code.
- Smallest experiment: correlate physiology/labels across lag shifts; test 0/±250/±500 ms shifts in window construction before retraining.
- Correct: a consistent lag improves baselines and model validation.
- Falsifies: no stable best lag or model improvement.
- Resources: CPU.
- Impact: RQ2/RQ3.

## 13. Recommended experimental roadmap

**Priority 0 — no retraining**

1. Reconstruct exact run/source/checkpoint manifest hashes.
2. Add subject-macro, per-sequence, change-CCC and prediction/target SD reporting to all existing CASE/OMG evaluations.
3. Run persistence, mean and recognition-hold baselines.
4. Verify that every historical run used the corrected B2 projection and no-history/no-label-history policy.

**Priority 1 — low-cost**

1. CASE lag and correlation audit.
2. OMG source-macro and utterance-deduplicated validation.
3. Per-epoch subject-level CASE performance and uncertainty.

**Priority 2 — controlled small retraining**

1. Three independent seeds on CASE Fold 1.
2. One 5-fold CASE subject-disjoint run with B2 task weights and 2/4 decoder depths.
3. Quantum versus capacity-matched classical controls if CASE sample yields nontrivial dynamics.

**Priority 3 — only after a positive information-content and baseline test**

1. Multi-seed CASE four-method comparison.
2. OMG source-disjoint repeated seeds.
3. Final held-out test only after all model selection is frozen.

## 14. Scientific limitations and thesis implications

This project can reliably establish:

- CASE-V2 is a valid, safer, subject-disjoint development representation than the original V1 scalar features under its controlled Fold-1 protocol.
- B2 and task-specific optimization improve some absolute VA estimation metrics.
- Pooled absolute future MSE/CCC can be achieved without useful future-change prediction.
- OMG current development evidence is not enough to establish domain generalization or a quantum advantage.

This project cannot yet establish:

- That hybrid quantum fusion improves cross-modal representation.
- That recognition transfers to CASE subjects 26–30.
- That either CASE or OMG forecasts genuine future emotion displacement.
- That model improvements are statistically robust across seeds/folds.
- That a lower MSE or higher CCC is clinically or behaviorally meaningful.

Negative RQ1/RQ3 findings would remain scientifically important if replicated. A negative quantum advantage result should be reported as evidence against H1 in the tested 4–8 qubit simulator regime, not as evidence that quantum models have no potential in general.

## 15. Evidence and reproducibility appendix

### Primary inspected source

- CASE V2 dataset: `datasets/wrappers/case_v2_indexed_dataset.py`
- CASE target adapter: `datasets/adapters/case_training_adapter.py`
- CASE subject split: `datasets/splits/subject_splitter.py`
- CASE temporal config: `configs/datasets/case.yaml`
- CASE trainer: `training/trainer.py`
- CASE recognition-only: `training/train_case_v2_recognition_only.py`
- CASE forecast-only: `training/train_case_v2_forecast_only.py`
- CASE delta objective: `training/case_trajectory_objective.py`
- CASE trajectory metrics: `evaluation/case_trajectory_metrics.py`
- Temporal backbone: `models/temporal/transformer_ed.py`
- Recognition head: `models/heads/recognition_head.py`
- Forecast head: `models/heads/forecasting_head.py`
- B2 wrapper/fusion: `models/wrappers/baseline_b2.py`, `models/fusion/unified_concat_fusion.py`
- B1/B3/QSAL wrappers/fusions/PQCs
- OMG native window loader and adapter
- OMG checkpoint evaluation and mean-baseline analysis

### Saved CASE artifacts inspected

- V2 joint checkpoint/history:
  `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/controlled_b2/training/v2/fold_01/20261204_221223_151542/`
- CASE recognition-only history:
  `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/recognition_only/training/fold_01/20261205_225703_153795/history.json`
- CASE forecast-only history:
  `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/forecast_only/training/fold_01/20261205_222027_049771/history.json`
- CASE delta comparison:
  `/hpc/home/chandrayan/projects/Thesis-CASE-V2/runs/case_v2/delta_ablation/evaluations/fold01_12268/comparison.json`

These artifacts verify training curves and frozen evaluation metrics. They do not establish multiple folds or independent seeds.

### Saved OMG artifacts

- Four-method horizon CSV:
  `reports/omg_validation_v1/four_model_comparison.csv`
- Mean-baseline comparison:
  `reports/omg_validation_v1/model_vs_mean_baseline.csv`
- Per-method and baseline artifacts exist under both the integrated and `thesis-omg-phase2` worktrees.

### Git evidence

- Integrated baseline: `a3a696e17ccb831706b4e245acee4caf72c3f0d6`
- Git worktrees were inspected, confirming historical CASE-V1, CASE-V2 and OMG implementations are separate from the integrated checkout.
- No sealed CASE subjects 26–30 were accessed.

### Missing or unconfirmed evidence

- No independent five-fold CASE result for all four methods in the integrated checkout.
- No multi-seed uncertainty for any CASE or OMG result.
- No official OMG held-out test metrics.
- No direct gradient-cosine/gradient-conflict diagnostic.
- No verified source-level CASE sensor/annotation latency calibration.
- No parameter-matched B1/B2/B3/QSAL CASE or OMG ablation.
- No deployable persistence or autoregressive baseline beyond existing mean/persistence/recognition-hold diagnostics.

### Metrics and aggregation

The unified training metrics use MSE, RMSE, MAE, Pearson and CCC. CCC is pooled across flattened values and can mask subject-level or target-mean shifts. CASE and OMG analyses count overlapping window/horizon pairs and do not macro-average sequences or subjects. Predictions and targets must retain their SD ratios and change CCC as mandatory scientific indicators.
