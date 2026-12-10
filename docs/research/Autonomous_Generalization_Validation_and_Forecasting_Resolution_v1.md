# Autonomous Generalization, Validation and Forecasting Resolution v1

10 December 2026 · Master's thesis · Development evidence

## Research questions and protocol

The original questions concern predictive contribution from quantum fusion (RQ1), transferable continuous VA recognition (RQ2), and forecasting future VA levels and meaningful changes from past-only information (RQ3). The production references retain B1 attention, B2 projected concatenation, B3 PQC fusion and QSAL quantum Q/K/V with Gaussian attention, with the original joint learning setup. This milestone tests B2 under fixed joint supervision. No result from another topology or dataset is pooled into these effects.

Historical CASE-V1 and V2 retain their retrospective scalar and waveform identities. The raw development diagnostic uses the existing 5 s nominal guard, past-only physiology lookup, eight calibrated channels and a 60 s history. Targets are latest eligible joystick and 20 future steps at 2 Hz. Independent playback markers and sensor/annotation latency remain unavailable. Latest external EDA regression work reports a LOSO result on its own traditional and graph features. The publicly linked graph implementation concerns the related 2024 graph-feature work and explicitly uses zero-phase filtering. It does not by itself reproduce the 2026 regression pipeline or establish past-only input support. Only its documentation was reviewed. [2026 CASE EDA regression](https://pmc.ncbi.nlm.nih.gov/articles/PMC13048779/) · [Related graph feature implementation](https://github.com/jouninLRMD/EDA-graph)

OMG retains native utterance-assigned labels and its source-exclusive cache contract. Recognition-first transfer to levels on some native held sources cannot confirm CASE motion, and PCHIP remains secondary reconstruction. The current runs open no OMG files or sealed CASE recordings. The archived native OMG circuit comparison remains the relevant within-topology attribution evidence. [Native recognition-first study](Recognition_First_Generalization_and_Forecasting_Research_v1.md) · [Circuit attribution](Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md)

## Prior evidence and ranked explanations

| Question | Existing evidence | Test here |
|---|---|---|
| Can low sample size and short exposure explain the EDA gap? | Prior guarded B2 used only 240 fit windows, 15 people and three epochs. Historical full-window runs fit substantially better but their retrospective protocol and cohorts cannot identify a causal exposure effect. | Extend matched joint training to nine epochs with the same keys and compare fixed epochs three and nine and earliest inner selection. |
| Is held-group physiology shift undermining full-channel fits? | Crossed stimuli and people produced an extreme diagnostic feature with a 182 fit-SD departure in an earlier sample. Previous Gaussian-offset augmentation hurt held levels. | Fit-only input clipping keeps capacity, update budget and modalities identical to the joint B2 reference. Reference and winsor ridge comparisons separately isolate the linear readout's feature sensitivity. |
| Can the neural model exploit the same EDA source as ridge? | EDA ridge beat neural models on the previous exact keys. A richer waveform did not yield convincing motion gains. The ridge's engineered temporal statistics differ from B2's representation. | Keep the B2 architecture and joint objective and zero non-EDA standardized inputs. Compare EDA-only B2 with all-channel B2 and the same EDA time support summarized for ridge. |
| Is there genuine change information? | Joint CASE helped recognition versus recognition-only; forecast-only improved levels versus joint while losing to EDA persistence. Native OMG likewise separated current state from movement. | Fit first-future displacement directly in a simple control, preserve the current-state mean, evaluate against zero change, then change which clips enter fit to test transfer. |

Earlier four-method CASE scores were retrospective on 28,560 fit and 7,140 held windows. Historical B2 averaged 0.73861 joint MSE over three seeds, below its own historical ridge. This does not imply the smaller guarded study should rank methods the same way. Earlier interventions included capacity reduction, dropout, GRU, source balancing, state offsets, increment, residual, temporal-order and task weighting. Their negative or conditional findings constrain which explanations deserve further work. [Four-method study](Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) · [Convergence analysis](End_to_End_Training_Convergence_and_Generalization_Remediation_v1.md) · [Crossed CASE transfer](Autonomous_Performance_Bottleneck_Investigation_v1.md) · [Latest matched CASE objectives and EDA benchmark](CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md)

## Experimental design

The masks, exact keys and raw SHA-256 values were checked against the prior CASE benchmark before fitting. Participants 11–25 supply 240 fit windows, 6–10 supply 80 inner windows and 1–5 supply 80 confirmation windows. Two windows per clip use the same guarded selection recipe. Previously studied development participants are disjoint within this run but provide no new independent final cohort.

All arms share a capacity-matched endpoint interface with the four-block B2 decoder, 120 history values, matched seeds 42/43 and 30 batches per epoch. They retain AdamW learning rate and weight decay 0.0001, clipping at 0.5 and the established plateau scheduler. Each receives 270 updates over nine epochs. Selection is the first noninitial minimum of summed recognition and forecast inner VA MSE at fixed post-epoch weights. The fit scaler is trained on the same permitted history endpoints for every arm. Winsorization clips each standardized channel to quantiles derived from fit observations only. EDA-only retains the GSR stream and supplies zeros to the other seven standardized histories, preserving the nominal tensor and parameter count. This measures a constrained-input training effect, without claiming equivalent functional capacity when seven channels are suppressed.

The ridge controls use the same keys, group weighting and predictor-time support. They compare EDA and eight-channel features, with raw and fit-quantile versions of eight-channel inputs. Recognition hold, direct ridge and a mean-preserving learned shape are evaluated separately. For the latter, fit regression targets are future minus first-future VA. At inference, its output is mean-centered before addition to the predicted current VA. Centering preserves all within-future differences and holds the predicted level fixed. No observed current or future labels enter deployment features.

The primary neural comparison requires favorable direction against unchanged B2 on both held partitions and seeds, a favorable paired confirmation interval and forecast-level improvement over EDA hold before promoting. The first-future and terminal motion criterion separately requires positive skill in both channels and cohorts, with a favorable paired change interval. We compute 20,000 percentile bootstrap draws by participant, averaging seed effects within person before sampling. The five-person intervals describe these participants. [Frozen plan](../../configs/autonomous_case_resolution_v1.json)

## Results. Generalization and validation stability

| B2 arm | Seed | Selected epoch | Inner at selection | Confirmation recognition | Confirmation forecast | Confirmation joint | Final inner |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight-channel reference | 42 | 6 | 0.74879 | 0.53269 | 0.56172 | 1.09441 | 0.91643 |
| Fit-quantile clipping | 42 | 3 | 0.74982 | 0.60659 | 0.60385 | 1.21044 | 0.90460 |
| EDA-only | 42 | 6 | 0.72686 | 0.52260 | 0.54192 | 1.06452 | 0.74020 |
| Eight-channel reference | 43 | 5 | 0.71740 | 0.55242 | 0.57792 | 1.13034 | 1.10474 |
| Fit-quantile clipping | 43 | 5 | 0.71688 | 0.55358 | 0.57662 | 1.13020 | 1.05526 |
| EDA-only | 43 | 5 | 0.72588 | 0.50569 | 0.53544 | 1.04113 | 0.74971 |

The numbers are subject-macro sums of VA MSE. Longer exposure benefited the reference's best inner selections relative to epoch three. Confirmation changed from 1.21070 to 1.09441 in seed 42 and from 1.11334 to 1.13034 in seed 43. The latter is a reminder that inner improvement need not transfer. Reference fit joint error at selected versus final epochs fell 0.48591→0.37341 and 0.51928→0.39221, while inner error rose 0.74879→0.91643 and 0.71740→1.10474. Insufficient exposure alone does not explain weak generalization. Clipping alone failed the level gate and seed-averaged confirmation worsened **+0.05794** [0.01878, 0.08903]. This does not support a neural intervention based solely on extreme-input cutoffs.

EDA-only showed much less late-epoch rebound in both seeds. Its selected-to-final inner rise was 0.01334 and 0.02383, compared with 0.16764 and 0.38734 in the reference. Its seed-averaged selected confirmation effect was **−0.05955** [−0.17720, +0.04294]. Recognition and forecast point effects were −0.02841 and −0.03114, with both paired intervals crossing zero. Inner selected error worsened slightly in seed 43. This is evidence that restricting inputs can change validation stability. It does not establish a held-person improvement over the reference and the simple controls under the preregistered gate. The best-looking fixed terminal recognition of 0.45233 for EDA-only seed 43 is a one-seed sensitivity result. Confirmation was not used for checkpoint selection.

On confirmation EDA-only seed 42 recognition valence/arousal MSE was 0.27036/0.25224, CCC 0.00622/0.05257, Pearson 0.40330/0.30699, and worst-person MSE 0.40497/0.43954. The EDA ridge had MSE 0.23654/0.23163 and CCC 0.11649/0.23128. This distinction between association and calibration helps explain why correlation alone is insufficient to identify an improvement. The complete held, fit, group and horizon tables preserve both channels and all evaluation regimes. [Training curves](../../reports/autonomous_generalization_resolution_v1/training_curves.svg) · [Experiment matrix](../../reports/autonomous_generalization_resolution_v1/experiment_matrix.csv) · [Per-person metrics](../../reports/autonomous_generalization_resolution_v1/subject_metrics.csv)

## Why EDA ridge was strong

| Simple signal and readout | Inner recognition | Inner forecast levels | Confirmation recognition | Confirmation forecast levels |
|---|---:|---:|---:|---:|
| Fit mean | 0.35630 | 0.37096 | 0.52724 | 0.53637 |
| Eight-channel ridge hold | 2.37611 | 2.41693 | 1.45455 | 1.45934 |
| Fit-clipped eight-channel ridge hold | 0.52900 | 0.55022 | 0.46900 | 0.47838 |
| EDA ridge hold | 0.31162 | 0.32191 | 0.46817 | 0.46936 |
| EDA direct ridge | 0.31162 | 0.32070 | 0.46817 | 0.46827 |

The controlled clipping contrast explains much of the original full-channel linear failure. On these confirmation keys the bounded eight-channel recognition is almost equal to EDA ridge. Its inner error remains much higher. This is evidence of extrapolation and cohort dependence, with separate unresolved effects of dimensionality and feature quality. It is not evidence that the extra channels have no affective information. The neural input ablation shows a parallel pattern only for stability: EDA-only B2 rebounds less yet fails to match the summarized EDA ridge at either reference-selected confirmation seed. Even its final forecasts of 0.52779 and 0.51403 remain worse than EDA hold. The comparison controls temporal information access but still differs in engineered summaries, estimator capacity and objective. It cannot identify which one alone explains the remaining gap. [Matched simple controls](../../reports/autonomous_generalization_resolution_v1/controls.json)

## Motion prediction and the held-clip follow-up

The main motion probe yielded EDA ridge valence first-future skill of **0.0747 inner and 0.0746 confirmation**. Paired first-future MSE differences against zero were −0.000279 [−0.000473, −0.000085] inner and −0.000297 [−0.000952, +0.000112] confirmation. Arousal was +0.0015 skill inner and −0.0331 confirmation. EDA-only neural forecast displacement improved on the neural reference on confirmation (summed first-future difference −0.0000945 [−0.0001498, −0.0000496]). Against zero, its arousal difference was −0.0000980 [−0.0001768, −0.0000191] on confirmation, but its valence point effect was slightly worse and the arousal effect was uncertain on inner. These are narrow positive diagnostic observations, with no joint channel/cohort motion gate passed.

The secondary fixed-alpha analysis asked whether the selected EDA valence signal survives unfamiliar clip transfer. Each cell has the same 40 held windows regardless of clip familiarity and 120 fit windows from the 15 predefined fit participants. Familiar fit uses the same four clips. Crossed fit uses the other four clips of the same families. The fit people are disjoint from the evaluated people in both cells.

| Held cohort and clips | EDA valence skill with familiar clips | Crossed valence skill | Crossed arousal skill |
|---|---:|---:|---:|
| Inner · suffix 1 | +0.1104 | +0.0664 | −0.2127 |
| Inner · suffix 2 | −0.0493 | +0.0483 | +0.0007 |
| Confirmation · suffix 1 | +0.1923 | +0.1301 | −0.3125 |
| Confirmation · suffix 2 | +0.0126 | −0.0560 | −0.0222 |

One crossed inner cell had a favorable valence interval. The corresponding crossed confirmation interval included zero, and suffix 2 reversed. The EDA signal is therefore worth documenting, including where it survives clip holdout, without claiming repeatable future-change prediction across stimuli. This follow-up was chosen after observing the main probe results and reused the study groups. Its uncertainty is conditional on these clips, and the task does not measure acquisition-certified changes relative to true playback time. [Motion gates](../../reports/autonomous_generalization_resolution_v1/decision_gates.json) · [Crossed-clip results](../../reports/autonomous_generalization_resolution_v1/eda_crossed_clip_motion.json)

## Reproducibility audit and recovery

The tracked registry covers 15 named experiment families. It links hypotheses and RQs to implementation, configuration, evaluation scripts, launchers, tests, reports, dataset/split records, metrics and weight manifests where available. The audit checks each listed path in the current Git index and at the recorded reference. For older entries the reference proves file availability at that revision. It does not automatically prove the exact training checkout. Public manifests for full multiseed, focused OMG depth and guarded CASE waveform indexed selected SHA-256 digests but did not expose absolute weight paths. The original Slurm submission records identified their private roots. The CPU recovery route verified bytes for **32** checkpoints (12 historical CASE, 12 native OMG, four waveform and four decoder-depth). Recorded submission lines give original argument values; inherited environment variables and original package versions still require their own provenance. Use fresh output roots when reproducing.

Recent studies have reusable Python modules and configured worker routes. The raw-root-cause study has a reusable CPU module but had no dedicated historical launcher. Legacy grouped B2, historical V1/V2 and retrospective task-isolation have model and evaluation code, with incomplete consolidated invocation or checkpoint/environment metadata. The automated audit reports actual path coverage and identifies these gaps without claiming exact reconstruction. The current environment record captures Python, installed distributions and worker PyTorch/NumPy/CUDA information. It is an environment snapshot for this milestone. Historical weights remain in private storage and no data or binary weights are copied into Git. [Experiment registry](../../configs/research_experiment_registry_v1.json) · [Tracked-path audit](../../reports/autonomous_generalization_resolution_v1/experiment_registry_audit.json) · [Recovered weight paths and hashes](../../reports/autonomous_generalization_resolution_v1/recovered_checkpoint_manifest.json) · [Original Slurm submission arguments](../../reports/autonomous_generalization_resolution_v1/recovered_historical_commands.psv) · [Current environment](../../reports/autonomous_generalization_resolution_v1/environment.json)

## Scientific and integration decision

The strongest demonstrated explanation is cross-group shift interacting with representation and model capacity at limited independent sample size. More updates can improve inner-selected checkpoints, but alone they leave validation rebound and fail to close the EDA gap. Restricting B2 to EDA improved stability and yielded favorable confirmation point estimates without passing the paired and simple-baseline gates. No production loss, preprocessing or architecture change is justified. The lightweight EDA and fit-clipped readouts, explicit zero-change tests and common held-key checks are suitable diagnostic additions. B1, B3 and QSAL were not re-trained in this milestone. Earlier method-specific task effects and the three-seed quantum negative result retain their original scope.

For the thesis, consolidate guarded CASE and native OMG evidence around matched level and motion baselines. RQ2 has evidence of useful but conditional recognition, with no established production gain here. RQ3 has small channel-specific signals and no reliable multichannel change forecast. RQ1 remains unsupported for the tested circuit comparisons. Any next expensive study should first secure new participant or stimulus coverage and verify the information cutoff. The simplest high-value follow-up would preregister channel-specific EDA motion on new groups and verify sensor/playback support. No speculative neural or circuit sweep is warranted by the current results.

## Reproduction and resource record

Six B2 fits and their 18 diagnostic checkpoint entries are recorded with exact selections and hashes. The smoke and matched study ran as jobs **13839** and **13840** (54 and 283 s on GPU worker 4). Crossed-clip and historical checksum jobs **13841** and **13842** used 48 and 6 s of CPU worker wall time. Aggregate GPU allocation was **337 s (5 min 37 s)** with 30 minutes requested and at most one active GPU allocation. **73 focused tests passed.** The experimental base was `88c8bc51938d1803f0be1ff625618c92b71efd4d` and the stable integration reference was `9dfc6569f1968ed1ccaaf987ee87d2d7b1048446`.

Use the existing thesis virtual environment and fresh private outputs. Submit the full run after the smoke succeeds. The crossed CPU probe can start after full-run provenance exists. The historical checksum job reads only the allowlisted private checkpoint paths.

```bash
sbatch --time=00:06:00 slurm/autonomous_case_resolution.sbatch "$PWD" "$PROJECT_PYTHON" "$CASE_RAW" "$PRIVATE/smoke" --smoke
sbatch --time=00:24:00 slurm/autonomous_case_resolution.sbatch "$PWD" "$PROJECT_PYTHON" "$CASE_RAW" "$PRIVATE/study"
sbatch slurm/case_eda_motion_transfer.sbatch "$PWD" "$PROJECT_PYTHON" "$CASE_RAW" "$PRIVATE/study/provenance.json" "$PRIVATE/transfer.json"
sbatch slurm/research_checkpoint_recovery.sbatch "$PWD" "$PROJECT_PYTHON" "$PRIVATE/recovered_checkpoints.json"
sacct -j "$JOB_IDS" -P --format=JobID,Partition,State,ElapsedRaw,TimelimitRaw,ExitCode,NodeList,AllocTRES,MaxRSS > "$PRIVATE/scheduler.psv"
"$PROJECT_PYTHON" -B -m tools.diagnostics.assemble_autonomous_case_resolution "$PRIVATE/study" "$FRESH_REPORT" --transfer "$PRIVATE/transfer.json" --recovered "$PRIVATE/recovered_checkpoints.json" --scheduler "$PRIVATE/scheduler.psv"
"$PROJECT_PYTHON" -B -m tools.diagnostics.audit_research_registry --registry configs/research_experiment_registry_v1.json --out "$FRESH_REPORT/experiment_registry_audit.json"
```

[Decision log](../../reports/autonomous_generalization_resolution_v1/decision_log.json) · [Checkpoint manifest](../../reports/autonomous_generalization_resolution_v1/checkpoint_manifest.json) · [Source and split provenance](../../reports/autonomous_generalization_resolution_v1/provenance.json) · [Worker accounting](../../reports/autonomous_generalization_resolution_v1/resource_usage.json)
