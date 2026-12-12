# EPiC training authenticity, adequacy and recognition dynamics

**12 December 2026**

## Evidence and scope

The historical three-epoch benchmark is frozen at integration revision `8f03587bd3b65b1752677c44b31d5cff9e3c0e8f`. This study reopens its checkpoints and official release manifests read-only. Authenticity is assessed from epoch weight tensors, training traces, selected checkpoint hashes, reconstructed initialization, gradient probes, full prediction replay, and the recovered organizer scorer. The new development experiment uses only official fold 1 fit and inner participants. All five official test folds were historically exposed. This study generated no new model selection on official tests. Replaying a frozen checkpoint on those keys is a reproducibility check. [Frozen benchmark](CASE_EPIC_Five_Fold_Four_Method_Recognition_v1.md) · [Original cohort authorization](CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md)

The original archive uses two seconds of all eight released physiological streams per example, cut into four 500 ms waveform chunks. With 20 fit people, eight videos each, and 18 eligible anchors per video at nominal 5 s spacing, each run fit on 2,880 windows and validated on 576 inner windows from four people. At batch size 24 that is 120 optimizer steps per epoch, 360 per fit, and 7,200 across the original 20 runs. Full official evaluation separately uses 601 keys per clip from six participants in each fold. The historical GPU training job ran 9 min 19 s on one NVIDIA A100 80 GB PCIe. Explanations for that short runtime are the small number of updates, short four-token temporal input, and native PyTorch execution on the GPU. The four-method median per-fit training times were approximately 11 s B1, 11 s B2, 18 s B3, and 45 s QSAL. These wall times include each worker’s inner scoring. The circuit code moves batched input, theta and phi to the PennyLane CPU simulator with differentiable tensor transfers, then sends expectation values back to the model device. GPU allocation therefore does not imply GPU simulation or physical quantum execution. [Training loop](../../training/case_epic_official.py#L194) · [Simulator device transfers](../../quantum/unified_pqc.py#L202) [Historical source and artifact provenance](../../reports/case_epic_four_method_v1/reproduction.md)

The forensic audit reconstructs seed-42 initialization in the same software, checks all 60 epoch file schemas against their production wrapper, checks finiteness, and computes layer-wise weight displacements. Sequential differences for epochs 2 and 3 use the previous on-disk checkpoint. Epoch 1 difference uses reconstructed initialization. Training stored model state, loss curves, selection and the selected weight hash, so original optimizer moments and per-step gradient traces are unavailable. A live gradient probe on one fold-1 fit minibatch checks the historical selected checkpoint today. A gradient probe alone does not reconstruct the original optimizer trajectory. [Forensic audit](../../tools/diagnostics/case_epic_authenticity.py)

## Fairness and attribution

The methods use the same eight input streams and shared waveform encoder, temporal and recognition-head architectures, loss, batch schedule, optimizer hyperparameters and training-only normalization policy. In the actual construction paths, a shared seed yields different initial numerical weights for all three shared blocks. B1/B2 use the generic tokenizer interface; B3/QSAL implement modality/token handling within their production pathways. The full model parameter counts are 8,025,284, 8,123,204, 7,837,920 and 7,886,417 for B1, B2, B3 and QSAL. Fusion-module parameter counts are 41,664, 139,584, 19,164 and 67,661. B3 uses one trainable UnifiedPQC and QSAL uses three for Q, K and V. Shared architecture and matched update opportunities support a comparison of production configurations. Different initialization, tokenization, capacities and computational work confound a causal claim about the fusion mechanism alone. [Historical parameter/interface audit](../../tools/diagnostics/audit_case_epic_four_interfaces.py)

The new dense frozen-circuit controls keep the same production wrapper and quantum simulation and fix the circuit tensors at initialization. Their paired dense seed-42 runs allow the circuit tensors to train. This comparison tests the contribution of circuit *trainability* under this setup, while other parameters can still respond to the circuit's outputs. A matched classical function with identical input/output space, controlled shared initialization, parameter/compute budgets and seed replication would be needed for stronger quantum attribution. These runs do not measure quantum hardware speed or advantage.

## Training-side protocol

The study keeps fold 1's original split to minimize the factors changing from the historical reference. Fit participants are original IDs 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 21, 23, 24, 25, 26, 27, 28, 29 and 30. Inner validation uses IDs 1, 2, 4 and 5. Preparation reads only the archive's selected training split data and verifies each materialized waveform hash against the original. Every fifth dense anchor matches exactly the previous 5 s sampling keys and labels. All arms use the common inner grid at 1 s. The dense and frozen arms fit at nominal 1 s, while the sparse control retains 5 s. Adjacent two-second windows on the 1 s grid overlap. More windows provide more update opportunities and temporal coverage, while the number of independent people and clips stays fixed. Dense versus sparse at a common epoch therefore varies both exposure density and optimizer-step budget.

The initial epoch-0 score is diagnostic. Selection uses the first noninitial minimum of summed participant-macro valence and arousal MSE. All arms train at least six epochs, then stop after three epochs without a better inner score, with a ten-epoch cap. The test data do not determine the rule, and there is no learning-rate search. Each original method has dense runs at seeds 42 and 43 plus a sparse run at seed 42. B3 and QSAL have an additional frozen-circuit dense run at seed 42. This is a bounded convergence and temporal-coverage probe. With one inner split and two dense seeds, it cannot establish a stable population ranking. The study distinguishes selecting a checkpoint within these observations from estimating generalization to an untouched cohort. [Frozen matrix](../../configs/case_epic_adequacy_v1.json) · [Development trainer](../../training/case_epic_adequacy.py)

## External comparison and original thesis objectives

The official score first computes clip-level RMSE, then averages files within folds and averages folds. The recovered bundle was verified against its SHA-256 `f7f65dd35b420e78217aeac38aca89a2aa6b906261f16599d134ea0b68ac10df`. Archived VSL Attempt 3 scored 1.345390 valence and 1.335920 arousal, archived LinyingJi Attempt 3 scored 0.873499 and 0.872101, and archived ZHANG Attempt 2 scored 1.082919 and 0.946114. The recovered organizer scorer permits a common metric comparison for official Scenario 2. External feature construction, training recipe, data context and model selection are distinct. VSL's original training remains unreproduced. [Official release](https://github.com/Emognition/EPiC-2023-competition) · [Public scoring archive](https://osf.io/download/pwtbz/) · [VSL Table I](https://arxiv.org/pdf/2305.00769)

The release-clock window is trailing. This offline experiment does not establish timeliness of upstream acquisition, transformations used to construct the release, or realistic guarded CASE-V2 recognition. Forecasting needs evidence from genuinely available predictors and future target evaluation under its own data contract. No causal CASE-V2, forecasting or historical OMG experiment was modified or rerun here.

## Historical weight and checkpoint reproduction results

| Method | Minimum fusion L2 change, epochs 2–3 | Minimum circuit L2 change, epochs 2–3 | Fold 1 circuit probe gradient norms |
|---|---:|---:|---|
| B1 | 0.20681 | — | — |
| B2 | 0.28242 | — | — |
| B3 | 0.14232 | 0.003203 | 2.61e-05–0.00127 |
| QSAL | 0.17826 | 0.013327 | 0.000694–0.0383 |

All 60 epoch files existed and were finite. All 20 selected hashes matched the original training locks, scoring receipts and archival provenance. New predictions reproduced 20/20 historical arrays bit-for-bit. The maximum absolute prediction difference was 0 original EPiC units, the largest local pooled RMSE change was 0 and the largest organizer RMSE change was 0. Target arrays, native keys, participant rows and baseline predictions matched exactly. The archived VSL reference was reproduced again. [Checkpoint file inventory and replay deltas](../../reports/case_epic_training_adequacy_v1/reproduction.md)

In the original fits, epoch 1/2/3 was selected for 2/9/9 runs. Training loss fell from epoch 1 to 3 in 20/20. The nine last-epoch selections were right-censored by the historical budget, while earlier minima already showed a risk of deterioration on the inner split.

## How much of the recorded emotion dynamics were followed?

The following statistics describe the already exposed original official folds. Within-clip correlation subtracts each clip’s own prediction and annotation mean before correlating. One-second delta correlation evaluates changes over 20 native 50 ms intervals. Clip-level MSE decomposition gives exact squared-error contributions from clip-mean bias and errors around those means. The last column is the expected increase in MSE if predictions are permuted uniformly within each clip, preserving predicted clip means and variance. It is an alignment statistic, with no causal interpretation.

| Method | Predicted within-clip SD V/A | Within-clip r V/A | 1 s change r V/A | Expected shuffle MSE increase V/A |
|---|---:|---:|---:|---:|
| MEAN | 0.000 / 0.000 | — / — | — / — | -0.000 / -0.000 |
| EDA_RIDGE | 0.144 / 0.161 | 0.106 / -0.040 | -0.088 / -0.127 | 0.010 / 0.012 |
| ALL_RIDGE | 0.436 / 0.271 | 0.093 / 0.060 | 0.096 / 0.029 | 0.033 / 0.025 |
| B1 | 0.168 / 0.102 | 0.090 / 0.038 | 0.079 / -0.014 | 0.009 / 0.017 |
| B2 | 0.351 / 0.240 | 0.035 / 0.076 | -0.000 / 0.044 | 0.007 / 0.025 |
| B3 | 0.168 / 0.132 | 0.163 / 0.180 | 0.154 / 0.209 | 0.005 / 0.021 |
| QSAL | 0.072 / 0.082 | 0.095 / 0.058 | 0.070 / 0.060 | 0.002 / 0.002 |

Fold-mean target SD was 1.679/1.666 for valence/arousal and 0.364/0.396 after within-clip centering. For the fit mean, clip-mean bias accounts for approximately 95% of squared error for each channel. Predicting near the population center can therefore score well without following a trajectory. EDA ridge’s mean arousal clip-level bias MSE fell from 2.712 for the fit mean to 2.577, while its within-clip MSE rose from 0.158 to 0.179. It changed its predictions within clips, but its arousal RMSE advantage came from reducing clip-level error. Its one-second timing correlations were weak or negative. The B3 predictions had the highest within-clip and one-second change correlations of the four methods in this historical sample, despite weak pooled CCC and middling organizer RMSE. Even its correlations were modest. QSAL’s within-clip output SD was around one fifth of the target SD. These findings support distinguishing level calibration and temporal tracking. They do not establish that the models capture physiological causes of emotion.

### Participant sensitivity on the original predictions

| Method | People with positive within-clip r V/A | People with lower native-key RMSE than the fit mean V/A |
|---|---:|---:|
| EDA_RIDGE | 17/30 / 14/30 | 14/30 / 23/30 |
| ALL_RIDGE | 17/30 / 18/30 | 12/30 / 19/30 |
| B1 | 23/30 / 19/30 | 18/30 / 20/30 |
| B2 | 20/30 / 21/30 | 18/30 / 20/30 |
| B3 | 19/30 / 19/30 | 15/30 / 21/30 |
| QSAL | 15/30 / 15/30 | 12/30 / 14/30 |

Person-level contrasts are descriptive. A positive timing association can coexist with higher absolute error than the fit mean. The full participant aggregates preserve the range of errors and median centered correlation.

## Training-side convergence and controls

Dense and frozen fits used 14,200 anchors, giving 592 optimizer updates per full epoch. Sparse fits used 2,880 anchors and 120 updates. The common validation grid has 2,840 windows from the same four participants. The table reports joint participant-macro inner MSE at initialization, epoch 3 and the chosen epoch. Training loss is normalized model-space MSE and is on a different scale.

| Method | Arm | Seed | Epochs | Selected | Initial inner | Epoch 3 inner | Best inner | Fit loss first → final | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | dense | 42 | 6 | 1 | 7.491 | 6.966 | 5.992 | 0.0728 → 0.0372 | 119.1 |
| B1 | dense | 43 | 6 | 2 | 9.079 | 7.651 | 5.910 | 0.0720 → 0.0380 | 116.5 |
| B1 | sparse | 42 | 7 | 4 | 7.489 | 5.868 | 5.181 | 0.0842 → 0.0581 | 36.9 |
| B2 | dense | 42 | 6 | 1 | 8.718 | 7.904 | 5.475 | 0.0706 → 0.0231 | 116.1 |
| B2 | dense | 43 | 6 | 1 | 7.156 | 7.181 | 5.712 | 0.0711 → 0.0225 | 119.5 |
| B2 | sparse | 42 | 6 | 2 | 8.716 | 5.441 | 5.078 | 0.0832 → 0.0545 | 31.7 |
| B3 | dense | 42 | 6 | 3 | 6.075 | 5.533 | 5.533 | 0.0785 → 0.0455 | 192.7 |
| B3 | dense | 43 | 6 | 1 | 6.134 | 9.934 | 6.740 | 0.0723 → 0.0443 | 187.3 |
| B3 | sparse | 42 | 6 | 2 | 6.075 | 6.883 | 6.051 | 0.0859 → 0.0663 | 50.4 |
| B3 | frozen | 42 | 6 | 1 | 6.075 | 10.112 | 7.285 | 0.0786 → 0.0469 | 174.2 |
| QSAL | dense | 42 | 6 | 1 | 6.755 | 6.991 | 5.949 | 0.0765 → 0.0491 | 473.6 |
| QSAL | dense | 43 | 6 | 1 | 6.880 | 7.094 | 6.118 | 0.0736 → 0.0510 | 459.2 |
| QSAL | sparse | 42 | 7 | 4 | 6.754 | 7.625 | 5.718 | 0.0847 → 0.0652 | 142.4 |
| QSAL | frozen | 42 | 6 | 2 | 6.755 | 10.663 | 5.925 | 0.0763 → 0.0545 | 410.1 |

Among eight dense runs, 0 selected an epoch later than 3 and 7 selected an earlier one. 0 selected the final recorded epoch. Sparse runs selecting later than epoch 3 were B1, QSAL. Per-run loss curves and first-step circuit gradients are preserved.
The dense versus sparse comparison below combines sampling and update budget. The frozen versus trainable comparison holds dense sampling and seed fixed within each circuit architecture.

| Method | Dense best − sparse best (seed 42) | Dense epoch 1 − sparse epoch 5 (seed 42) | Dense 43 − dense 42 best | Frozen 42 − dense 42 best |
|---|---:|---:|---:|---:|
| B1 | +0.811 | +0.136 | -0.082 | — |
| B2 | +0.397 | -0.111 | +0.237 | — |
| B3 | -0.518 | -0.497 | +1.207 | +1.753 |
| QSAL | +0.231 | -1.024 | +0.169 | -0.025 |

Positive values favor the second condition. Dense epoch 1 and sparse epoch 5 nearly match optimizer updates (592 versus 600). They still differ in unique windows, order, and fit-only normalization statistics. These four validation participants also chose checkpoints, so the magnitudes are exploratory selection evidence.

### Common-grid inner replay and timing control

The historical selected weights were played on the same dense inner timeline. For the new dense seed-42 checkpoint, the shift control rotates the mapping from physiological windows to targets by ten anchors within each clip, leaving the prediction distribution and clip-level means intact. The beginning of each clip receives wrapped predictions. This checks sensitivity to alignment within a clip. It does not create a prospective input stream.

| Method | Historical RMSE V/A | Aligned RMSE V/A | Shifted RMSE V/A | Aligned CCC V/A |
|---|---:|---:|---:|---:|
| B1 | 1.726 / 1.476 | 1.956 / 1.472 | 2.036 / 1.523 | 0.372 / 0.348 |
| B2 | 1.671 / 1.496 | 1.793 / 1.503 | 1.848 / 1.538 | 0.327 / 0.331 |
| B3 | 1.867 / 1.616 | 1.822 / 1.487 | 1.877 / 1.532 | 0.298 / 0.367 |
| QSAL | 1.797 / 1.550 | 1.793 / 1.654 | 1.832 / 1.684 | 0.200 / 0.115 |
| MEAN | — | 1.878 / 1.613 | — | 0.000 / -0.000 |
| ALL_RIDGE | — | 2.144 / 1.766 | — | 0.122 / 0.134 |
| EDA_RIDGE | — | 1.823 / 1.587 | — | 0.082 / 0.097 |

Preserving the original timing lowered inner RMSE versus the 10-anchor shift in all eight method-by-dimension comparisons. This shows some sensitivity to physiology timing on this validation group. The result uses the same group that selected the checkpoints, and the wrapped shift can also break clip-phase associations.

The denser seed-42 recipe yielded a lower selected inner error for B3. B3’s dense best rose from 5.533 at seed 42 to 6.740 at seed 43, above that seed’s initial 6.134. B2 recorded the lowest joint inner MSE at both dense seeds and in the sparse seed-42 comparison on this one split.

B3 started at the same measured error in its paired arms. Training its circuit weights lowered selected joint inner MSE by 1.753 versus freezing. This comparison fixes model implementation and data within the method but uses one seed and one inner group.

QSAL started at the same measured error in its paired arms. Training its circuit weights raised selected joint inner MSE by 0.025 versus freezing. This comparison fixes model implementation and data within the method but uses one seed and one inner group.

### Evidence for the thesis

The original results represent trained production networks and a reproducible fixed-recipe benchmark. Their training budget cannot establish convergence. A dense epoch already has 592 updates, more than the entire original 360-update fit. An early dense checkpoint therefore does not imply that the original schedule used enough updates. The development curves, held-group sensitivity, initialization check and mixed metrics show why extending the budget alone does not establish a stable fusion ranking. Selection and seed variability should be reported together, and any stronger claim needs a new, independently held cohort or an explicitly sequestered protocol. The frozen-circuit arm tests a narrower question than quantum superiority. The external predictions use a common score on the same task and remain complete-system comparisons.

[Artifact inventory, failure ledger and reproduction commands](../../reports/case_epic_training_adequacy_v1/reproduction.md)
