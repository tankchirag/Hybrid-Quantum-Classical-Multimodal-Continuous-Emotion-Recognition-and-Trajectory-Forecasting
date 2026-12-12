# Cross-participant continuous affect recognition on EPiC Scenario 2

**Thesis synthesis · 12 December 2026**

## Contribution and research questions

This study evaluates four production fusion architectures for estimating concurrent self-reported valence and arousal from physiology of participants excluded from fitting and checkpoint selection. It contributes a fixed-budget, five-fold comparison against simple train-side estimators, a verified connection to the original EPiC scoring implementation, and separate evidence on trajectory agreement, reproducibility and circuit trainability. The principal result is metric-dependent. QSAL led neural organizer RMSE on valence and B1 on arousal, while simple baselines led both dimensions overall. B2 led neural concordance and B3 led the descriptive within-clip timing measures. The low concordance and sensitivity to aggregation make the distinction between predicting affect level and tracking affect trajectories central to interpreting this benchmark.

The benchmark addresses three questions. First, do any of the four production systems improve on a training mean or a simple physiological regression for held participants? Second, does a low official RMSE correspond to better tracking of within-clip changes? Third, do wider exposure, a longer training opportunity or trainable quantum circuits improve training-side generalization under otherwise matched conditions? The five-fold benchmark addresses the first two as comparisons of frozen systems. The third is investigated on one training-side development split. The all-fold organizer-scale intervals presented below are a post hoc sensitivity analysis of historical predictions.

## Data and methods

CASE contains physiological recordings and concurrent affect self-reports while participants watch selected stimuli. The official EPiC Scenario 2 release evaluates cross-participant transfer under a common stimulus set. The five official held groups each contain six participants, with all 30 participants held once. Each model trains on 20 participants and selects its checkpoint on four further participants from the official training split. Fold 0 retains the pilot's inner split. Folds 1–4 use the four lowest original IDs available in the respective training split under the frozen rule. The official scope authorized CASE participants 26–30 for this benchmark. The design supports held-person comparisons on these stimulus identities and leaves novel-stimulus and cross-domain performance open. Fold 0 B2 and ridge scores were available from the pilot before the matrix was run. After the frozen matrix, all five official folds became historically exposed. [EPiC protocol](https://github.com/Emognition/EPiC-2023-competition) · [Cohort amendment](CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md) · [Frozen benchmark](CASE_EPIC_Five_Fold_Four_Method_Recognition_v1.md)

The input comprises ECG, blood volume pulse, skin conductance, respiration, skin temperature and three EMG streams. Each prediction uses a trailing two-second waveform at 1 kHz, divided into four 500 ms frames. Targets are concurrent released valence and arousal. The 48 test clips per fold each contribute 601 timestamps on the native 50 ms annotation grid, 28,848 keys per fold and 144,240 distinct keys overall. Fit and inner grids use 5 s nominal spacing and contain 2,880 and 576 windows per fold, respectively. Channel means and standard deviations use frame-endpoint samples from fit windows only. Training uses current valence/arousal MSE with the fixed transform `(y − 5) / 4.5`, inverted for scoring. The AdamW learning rate and weight decay are both 0.0001, with batch size 24 and gradient clipping at 0.5. Seed 42 and three epochs define the historical budget. Checkpoint selection uses the earliest minimum of summed valence/arousal participant-macro inner MSE. All checkpoint choices were locked before final scoring of the matrix. [Training implementation](../../training/case_epic_official.py) · [Historical execution and data provenance](../../reports/case_epic_four_method_v1/reproduction.md)

| Production configuration | Fusion mechanism | Full model parameters | Fusion parameters |
|---|---|---:|---:|
| B1 | Classical attention fusion | 8,025,284 | 41,664 |
| B2 | Projected concatenation | 8,123,204 | 139,584 |
| B3 | One parameterized quantum circuit in the fusion path | 7,837,920 | 19,164 |
| QSAL | Quantum self-attention with separate query, key and value circuits | 7,886,417 | 67,661 |

The four systems share waveform encoder, temporal backbone and recognition-head architectures. They consume the same channels, windows and targets and receive matched optimizer updates. Production tokenization and fusion parameterizations differ. Reconstructed seed-42 initialization also yielded different numerical weights in the common encoder, temporal and head blocks across methods. Equal seeds therefore do not control the starting weights of all shared blocks. The comparison estimates the performance of complete production configurations under the specified recipe. The quantum blocks use PennyLane CPU simulation with differentiable transfers from and back to the model device. GPU wall time measures this hybrid software implementation. [Interface audit](../../tools/diagnostics/audit_case_epic_four_interfaces.py) · [Simulator path](../../quantum/unified_pqc.py#L202)

The baselines are fit-label means, fixed-penalty ridge on skin conductance (EDA), and equivalent ridge using eight channels. Ridge sees waveform means, standard deviations, final values and differences between the first and last 500 ms means. Feature scaling and fitting use fit participants and fixed regularization. The organizer computes RMSE for each clip and dimension, averages clips within each fold and then averages the five folds. The local sensitivity score instead pools squared errors within each fold before taking the square root and averaging fold RMSE. MAE pools native keys. CCC is the mean of per-fold pooled Lin concordance, sensitive to both association and calibration. These metrics answer different questions and are reported separately. [Organizer scoring bundle](https://osf.io/download/pwtbz/) · [Replay implementation](../../tools/diagnostics/case_epic_organizer_replay.py)

## Results

| Method | Organizer RMSE V / A ↓ | Local RMSE V / A ↓ | CCC V / A ↑ | MAE V / A ↓ |
|---|---:|---:|---:|---:|
| B1 | 1.3346 / **1.3073** | **1.7099** / 1.6472 | 0.0740 / 0.0621 | 1.2784 / 1.2610 |
| B2 | 1.3662 / 1.3099 | 1.7647 / **1.6278** | **0.1125 / 0.1541** | 1.2920 / **1.2508** |
| B3 | 1.3639 / 1.3207 | 1.7644 / 1.6499 | 0.0385 / 0.0645 | 1.3088 / 1.2721 |
| QSAL | **1.2999** / 1.3331 | 1.7117 / 1.6689 | −0.0028 / 0.0245 | **1.2512** / 1.2866 |
| Fit mean | 1.2857 / 1.3191 | 1.6944 / 1.6726 | 0.0000 / 0.0000 | 1.2420 / 1.2738 |
| EDA ridge | 1.2999 / 1.3039 | 1.6900 / 1.6428 | 0.0287 / 0.0605 | 1.2496 / 1.2496 |
| Eight-channel ridge | 1.5090 / 1.3624 | 2.0078 / 1.6532 | 0.1353 / 0.1102 | 1.4366 / 1.2988 |

*Table 1. Five-fold original-scale results. V denotes valence and A arousal. Bold indicates the best score among the four neural methods. EDA ridge and QSAL round to the same organizer valence RMSE at four decimals. Fit mean led valence and EDA ridge led arousal on organizer RMSE and pooled MAE; local RMSE favored EDA ridge on valence and B2 on arousal. Across all methods, eight-channel ridge led valence CCC and B2 led arousal CCC. The eight-channel ridge's valence error was unstable, including out-of-range estimates on fold 2. [Full local metrics](../../reports/case_epic_four_method_v1/aggregate_metrics.csv) · [Official-score table](../../reports/case_epic_four_method_v1/organizer_metrics.csv)*

### External systems

| Archived final attempt | Valence organizer RMSE | Arousal organizer RMSE |
|---|---:|---:|
| LinyingJi 3 | 0.8735 | 0.8721 |
| ZHANG 2 | 1.0829 | 0.9461 |
| Northeastern 1 | 1.1111 | 1.0289 |
| CARElab 1 | 1.1824 | 0.9993 |
| VSL 3 | 1.3454 | 1.3359 |

*Table 2. Selected archived Scenario 2 attempts. VSL's archived predictions were re-scored locally with the organizer executable. Other rows come from archived organizer score records. [Archive record](../../reports/case_epic_training_adequacy_v1/organizer_reference.json)*

The best thesis neural scores were 0.0455 below VSL for valence and 0.0286 below for arousal, using different thesis systems for the two dimensions. The fit mean itself was below VSL on both dimensions, illustrating the limits of interpreting that comparison alone. LinyingJi was substantially ahead of the best thesis neural values in both dimensions, with ZHANG, Northeastern and CARElab also ahead. Common organizer scoring permits a system-level comparison while feature engineering, context, training and selection differ. VSL predictions were replayed against organizer keys and reproduced all archived fold and dimension scores within 10⁻¹². The VSL training pipeline was neither retrained nor independently reproduced. The comparison concerns Scenario 2 only. The organizers' subsequent mixed-effects analysis addresses a different estimand. [VSL Table I](https://arxiv.org/pdf/2305.00769) · [Organizer scoring archive](https://osf.io/download/pwtbz/) · [Organizer analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC12187420/)

![Organizer RMSE by method and dimension](../../reports/case_epic_thesis_synthesis_v1/scenario2_rmse.png)

*Figure 1. Organizer RMSE for the thesis systems, simple baselines and selected external references. Circles denote thesis conditions and diamonds archived external attempts. Lower values are better. This figure reports levels and makes no ranking claim about dynamics. [Vector PDF](../../reports/case_epic_thesis_synthesis_v1/scenario2_rmse.pdf)*

### Paired uncertainty and sensitivity

| Contrast | Dimension | All folds Δ organizer RMSE [95% interval] | Folds 1–4 Δ [95% interval] |
|---|---|---:|---:|
| QSAL − fit mean | V | +0.014 [−0.005, +0.033] | +0.021 [−0.004, +0.045] |
| B1 − EDA ridge | A | +0.003 [−0.041, +0.051] | −0.006 [−0.061, +0.053] |
| QSAL − B1 | V | −0.035 [−0.104, +0.029] | −0.057 [−0.143, +0.021] |
| B1 − B2 | A | −0.003 [−0.037, +0.027] | −0.008 [−0.052, +0.030] |

*Table 3. Negative values favor the first listed method. This synthesis recomputed clip RMSE for the seven thesis conditions from frozen arrays and verified all organizer fold and aggregate point estimates at tolerance 10⁻¹². With eight clips per participant and six participants per fold, averaging each participant's clip RMSE reproduces the organizer estimand. The stratified paired percentile bootstrap resamples six participants with replacement within each fold, retaining each participant's eight clips and matching methods. It uses 10,000 resamples and seed 42. The 30-person and 24-person analyses condition on the trained checkpoints and realized folds. They do not measure optimization variance, cross-fold model dependence, or new-stimulus transfer. These retrospective intervals are descriptive without multiplicity adjustment. [All paired contrasts](../../reports/case_epic_thesis_synthesis_v1/paired_organizer_rmse.json)*

Excluding fold 0 leaves QSAL and B1 as the neural organizer-RMSE leaders in their respective dimensions and changes the overall arousal leader to B1. The uncertainty intervals for the leading neural comparisons and their strongest simple benchmarks include zero. Rankings also change under local pooled RMSE. These observations support a metric- and split-dependent engineering comparison and provide insufficient evidence of stable superiority over strong simple references.

## Affect level and trajectory agreement

Valence/arousal total target SD averaged 1.679/1.666 across folds, compared with 0.364/0.396 after within-clip centering. With a constant estimate, approximately 95% of squared error was attributable to discrepancies in clip means. For arousal, EDA ridge reduced mean clip-level bias MSE from 2.712 to 2.577, while its within-clip MSE rose from 0.158 to 0.179. Low error can therefore arise from better estimates of clip-level affect without better temporal tracking. The organizer gives equal weight to clip RMSEs. The local scorer pools squared residuals, giving large errors greater influence before the square root. This helps explain why the same prediction systems rank differently across those estimands.

| Model | Within-clip prediction SD V / A | Within-clip Pearson r V / A | One-second change Pearson r V / A |
|---|---:|---:|---:|
| B1 | 0.168 / 0.102 | 0.090 / 0.038 | 0.079 / −0.014 |
| B2 | 0.351 / 0.240 | 0.036 / 0.076 | approximately 0 / 0.044 |
| B3 | 0.168 / 0.132 | 0.163 / 0.180 | 0.154 / 0.209 |
| QSAL | 0.072 / 0.082 | 0.095 / 0.058 | 0.070 / 0.060 |
| EDA ridge | 0.144 / 0.161 | 0.106 / −0.040 | −0.088 / −0.127 |

*Table 4. Fold-mean retrospective trajectory diagnostics. Within-clip Pearson removes each prediction's and label's own clip mean. One-second change correlations use paired increments at 20 native steps. Between-clip calibration, CCC and within-clip tracking are distinct. [Dynamics and participant sensitivity](CASE_EPIC_Training_Authenticity_Adequacy_Dynamics_v1.md)*

B2's stronger neural CCC indicates better overall concordance under that definition. B3 displayed the strongest tracking under centered and increment correlations, but the associations were modest. Its centered correlations were positive on 19 of 30 participants in each channel. QSAL's low output variability, about one fifth of the within-clip target SD, is consistent with center-oriented estimates even when RMSE is favorable. On the fold-1 inner group, rotating a selected dense model's outputs by ten one-second anchors within each clip increased RMSE for all four methods in both dimensions. This preserves within-clip output distributions, indicating some sensitivity to alignment. It can also disrupt stimulus phase, and the same four participants served checkpoint selection. Together these results support limited, heterogeneous temporal information and leave reliable moment-to-moment tracking and physiology-specific causal explanations unestablished.

## Training adequacy and circuit controls

The original model checkpoints each reflect 120 updates per epoch, 360 per fit, and 7,200 across the 20 fits. The short four-frame context and small optimizer budget help explain 9m 19s for the historical training job on an A100. Model training time medians were approximately 11 s B1, 11 s B2, 18 s B3 and 45 s QSAL. The fit loss declined from epoch 1 to 3 in all 20 fits. Inner selection chose epochs 1, 2 and 3 in 2, 9 and 9 cases respectively. Last-epoch selections were bounded by the three-epoch budget. Decreasing fit error accompanied by inner rebound is evidence of a generalization gap under these recipes. Repeated overlapping windows per participant and just four inner participants constrain the independent information and can make selection sensitive to participant composition. The observed curves do not isolate a unique cause of the gap.

The 14 follow-up fits reused only fold 1 fit and inner participants. They compared 2,880 sparse or 14,200 dense anchors, with 120 or 592 updates per epoch, on the same 2,840-window inner grid. Dense conditions used seeds 42 and 43. The sparse controls and matched frozen B3/QSAL controls used seed 42. The first minimum on the inner split was selected with patience three after a six-epoch minimum and a ten-epoch cap. Seven of eight dense runs selected epochs 1–2 and one selected epoch 3. Sparse B1 and QSAL selected epoch 4. In dense seed 42 versus sparse seed 42, only B3 improved at the selected minimum (joint inner MSE 5.533 versus 6.051). B3's dense best changed to 6.740 at seed 43. B2 led joint inner MSE at both dense seeds on this split. More anchors increase exposure but do not add people or clips. Dense epoch 1 already exceeds the entire historical 360-update budget. Comparing dense epoch 1 with sparse epoch 5 nearly matches updates but still varies uniqueness of exposure, order and fit statistics. Neither epoch count nor training loss alone is a sufficient adequacy criterion. [Follow-up design and results](CASE_EPIC_Training_Authenticity_Adequacy_Dynamics_v1.md)

![Fit and inner convergence across development arms](../../reports/case_epic_thesis_synthesis_v1/training_adequacy.png)

*Figure 2. Joint participant-macro inner MSE on top and normalized training MSE below. Diamonds indicate selected inner checkpoints. Epoch 0 appears only for inner evaluation. The row scales differ by loss definition. Dense and sparse epochs contain different numbers of updates. Curves are from the training-side follow-up only. [Vector PDF](../../reports/case_epic_thesis_synthesis_v1/training_adequacy.pdf)*

The B3 and QSAL checkpoint tensors changed in each fitted epoch, and a fresh gradient probe on real fit inputs found finite nonzero circuit gradients. In the follow-up, frozen and trainable versions started from the same measured inner error within method. Training the B3 circuit lowered selected joint inner MSE by 1.753 relative to freezing, whereas training QSAL's increased it by 0.025. This tests whether learning circuit parameters helped a particular production configuration on a single validation group. The evidence cannot establish a replicated trainability benefit across architectures, superiority to a matched classical replacement, or quantum computational advantage. A stronger mechanism study would require shared initialization, a matched classical functional control, and independent replication with parameter and compute budgets recorded.

## Reproducibility and evidential boundaries

All 60 historical epoch files were present and finite with expected parameter schemas. Selected SHA-256 values matched the original training and scoring receipts. Replaying all 20 selected checkpoints reproduced every prediction array bit-for-bit and the organizer scores exactly. Optimizer moments and original per-minibatch gradient traces were unavailable. Tensor transitions and a new fit-side gradient probe support authenticity, while reproducing inference cannot establish bitwise retraining of the optimizer path. The historical benchmark, separate follow-up and synthesis statistical recomputation have distinct roles. This synthesis runs no optimizer and creates no newly selected official-test results. [Original replay and forensic evidence](../../reports/case_epic_training_adequacy_v1/reproduction.md) · [Synthesis commands and verification](../../reports/case_epic_thesis_synthesis_v1/reproduction.md)

Offline recognition on a trailing release-clock window establishes what these models predicted at released annotation times. A real-time claim needs the upstream sensor-processing and clock contracts, and measured end-to-end availability. The benchmark estimates current affect, whereas forecasting needs evidence of incremental prediction of future changes using only information available at the cutoff. The CASE stimulus and participant population also delimit cross-domain inference. These results inform experimental controls for guarded CASE-V2 and OMG, without replacing their separate protocols.

## Highest-value next milestone

Run **one prospectively locked guarded CASE-V2 forecast-increment study** on an independently authorized, previously unexposed evaluation cohort with synchronized signal and stimulus timing. Before any held outcomes are inspected, freeze the causal preprocessing contract, cutoff support, latency measurement, participant and stimulus split, one B2 waveform representation, horizon grid, checkpoint policy and a participant-level precision target. Compare a future-change head against persistence from the **same model's predicted current affect** on identical origins, together with a strong fit-only EDA ridge persistence control. Select with training-side group splits. Prespecify horizon-wise valence and arousal displacement error as the main target and report concurrent recognition CCC, future-level error and direction agreement as supporting outputs. Promotion requires a practically meaningful, consistent paired participant benefit over persistence. If a truly independent cohort and verified clock are unavailable, freeze and verify the protocol on authorized development data and keep external confirmation pending. Prior EPiC-only authorization provides no independent causal holdout.

This study addresses a concrete unresolved question. In the existing guarded B2 convergence record, selected forecast-minus-own-persistence MSE was +0.01292 for valence and +0.00245 for arousal on the historical confirmation cohort, with participant intervals spanning zero. Strong simple level baselines also remained competitive. Testing the incremental contribution of a future-change head under one locked architecture gives a clearer answer than another sweep over fusion variants or additional epochs on exposed cohorts. [Guarded CASE-V2 convergence and paired results](CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md)
