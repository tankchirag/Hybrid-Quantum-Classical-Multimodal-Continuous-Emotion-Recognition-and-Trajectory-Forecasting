# Guarded CASE width and forecast lead study

## Experiment identity

GCA-10 is a participant-disjoint exploratory study on an already inspected development cohort. The GitHub integration tip was verified as a3f4443d69974a19dc0b0f633683c73a1f78ec0f. The [execution contract](CASE_Guarded_Factorial_Ablation_Research_Plan_v1.md) and [frozen gate](CASE_Guarded_Ablation_Decisions_v1.md) specify the comparisons.

The ten labels in [the benchmark](../../tests/benchmark_all_models.py) describe configuration and preflight. The [matrix tests](../../tests/test_benchmark_matrix.py) exercise aliases, target lengths and ordering. The training-time equivalents below preserve the guarded H0 information condition. The benchmark adapter explicitly enables the label-history encoder when given a ratio. Therefore even the four verified family anchors differ from the literal benchmark configuration. Historical runtime, retrospective CASE, OMG and official recognition runs provide no interchangeable guarded width measurements.

| Benchmark candidate | Real guarded training and reusable evidence | Same-key performance in this study |
|---|---|---|
| B1_DEFAULT | Historical B1 H0, three seeds | F20 recognition and all leads |
| B2_DEFAULT | Historical B2 H0, three seeds | Same |
| B3_4Q_DEFAULT | Historical B3 H0, three seeds | Same |
| QSAL_4Q_R4_F20 | Historical QSAL 4Q H0, three seeds. Seed 42 selected epoch one | Same and fixed-exposure width anchor |
| QSAL_6Q_R4_F20 | New guarded H0 6Q pilot, one seed | Matched width comparison |
| QSAL_8Q_R4_F20 | Forward/backward and capacity measurement | No trained checkpoint verified |
| QSAL_4Q_R2_F20 | H0 disables intervention | No distinct performance estimate |
| QSAL_4Q_R8_F20 | H0 disables intervention | No distinct performance estimate |
| QSAL_4Q_R4_F10 | Short-head preflight; comparable fit unverified | +5 s F20 predictions available |
| QSAL_4Q_R4_F5 | Short-head preflight; comparable fit unverified | +2.5 s F20 predictions available |

Source recovery used Git history (matrix introduction e9ef78f), the worktree and HPC inventories, saved configurations and selected files. [All 12 checkpoint hashes, worker revisions and paths](../../reports/guarded_width_v1/reused_h0.json) were checked. No comparable historical locked 6Q, 8Q, R2, R8 or short-head result was recovered. Archived training includes four CASE and OMG families and 20 official EPiC recognition fits under other contracts. Negative inventory findings apply to identifiable records only.

## Information and controls

Eight calibrated physiology streams contribute 500 past-only waveform samples per 500 ms frame; a 120-frame prefix supplies 60 seconds of H0 input. Participant 11–25 endpoints fit scaling; 6–10 supply 160 held-development cutoffs across eight familiar clips. The five-second stimulus guard uses nominal timing. Maximum sensor age is 10 ms and joystick target age is bounded by 250 ms. Divide raw joystick units by 26,225. Future supervision has 20 ticks from +0.5 through +10 s. Prepared waveform and supervision digests were recomputed, with unique keys and disjoint membership verified. Six historical real-cutoff perturbations changed 5,000 future samples each and yielded zero waveform differences. Independent sensor/stimulus clock alignment and live latency remain unverified. [Guarded protocol, replay and acquisition evidence](CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md)

The [benchmark adapter](../../training/benchmark_adapter.py) enables auto-scale. The [QSAL wrapper](../../models/wrappers/qsal.py) derives history latent dimension as max(8, transformer dimension divided by ratio, rounded down) when enabled and without an explicit hidden dimension or positive preset. With model dimension 256 the nominal widths are 128, 64 and 32. The [guarded configuration](../../training/train_case_four_method_cv.py) disables this encoder and the [H0 view](../../training/case_v2_causal_h0_h2.py) sends a fixed zero pair through the ECG history projection. History duration stays 60 s for every candidate. Investigating the latent ratio requires an explicitly causal, separately validated history representation with usable information. The historical H2 waveform projection is a different mechanism.

The new worker retained eight-channel waveform encoders, four decoder layers, joint recognition/forecast MSE, AdamW learning rate and weight decay 0.0001, clipping 0.5, batch 8, seed 42, all 480 fit keys in the historical shuffle and 60 updates. Only QSAL width was configured differently. Extra projection weights and width-dependent initialization accompany this intervention. The historical anchors selected the strongest noninitial inner epoch of nine; only the 4Q/6Q epoch-one comparison fixes training opportunity. Baseline rankings at their selected epochs serve a separate descriptive purpose. All 16 focused tests passed in Slurm 15224, and 4/6/8Q smoke checks verified device wire counts, optimizer registration and nonzero finite theta/phi gradients in Q, K and V. [Pilot](../../tools/diagnostics/guarded_width_pilot.py)

## Three-seed historical reference

Each cell gives normalized RMSE / CCC averaged across three selected seeds on the same 160 inner keys. Columns show current recognition followed by individual leads. The [all-lead table](../../reports/guarded_width_v1/historical_seed_summary.csv) includes seed ranges. A range across initializations describes model variation on one cohort.

| Method | Channel | Current | +2.5 s | +5 s | +10 s |
|---|---|---:|---:|---:|---:|
| b1 | valence | 0.4050 / 0.0274 | 0.4087 / 0.0017 | 0.4143 / 0.0017 | 0.4195 / 0.0017 |
| b1 | arousal | 0.4100 / 0.0059 | 0.4121 / 0.0005 | 0.4213 / 0.0005 | 0.4299 / 0.0006 |
| b2 | valence | 0.4174 / 0.0503 | 0.4201 / 0.0325 | 0.4248 / 0.0339 | 0.4298 / 0.0322 |
| b2 | arousal | 0.4164 / 0.0438 | 0.4165 / 0.0288 | 0.4259 / 0.0259 | 0.4336 / 0.0265 |
| b3 | valence | 0.3929 / 0.0759 | 0.4035 / 0.0615 | 0.4088 / 0.0610 | 0.4136 / 0.0594 |
| b3 | arousal | 0.4129 / 0.0358 | 0.4111 / 0.0162 | 0.4201 / 0.0149 | 0.4292 / 0.0138 |
| qsal | valence | 0.4025 / 0.0262 | 0.4037 / 0.0206 | 0.4093 / 0.0204 | 0.4145 / 0.0199 |
| qsal | arousal | 0.4067 / 0.0070 | 0.4121 / 0.0001 | 0.4208 / 0.0002 | 0.4295 / 0.0006 |
| eda_persistence | valence | 0.3871 / 0.0954 | 0.3889 / 0.0982 | 0.3930 / 0.1020 | 0.3976 / 0.1031 |
| eda_persistence | arousal | 0.3801 / 0.1986 | 0.3837 / 0.1980 | 0.3912 / 0.1990 | 0.4002 / 0.1922 |
| eda_direct_ridge | valence | 0.3871 / 0.0954 | 0.3885 / 0.1014 | 0.3926 / 0.1081 | 0.3959 / 0.1177 |
| eda_direct_ridge | arousal | 0.3801 / 0.1986 | 0.3839 / 0.2006 | 0.3913 / 0.2055 | 0.4008 / 0.1931 |

The fit-only EDA references have lower mean RMSE than each selected neural family for both channels at all three listed leads. From +2.5 to +10 s the QSAL three-seed mean RMSE rises by 0.0108 for valence and 0.0174 for arousal. The CCC trajectories differ by channel and method; the 4Q arousal forecasts track little between-window variation. Each lead reuses the same 160 prefixes. This answers evaluation-horizon sensitivity without short-head training. It leaves the optimal training horizon open.

## Capacity and execution cost

One synthetic, batch-one 120-frame forward on a single CPU thread. Executed Linear and Conv1d hooks count output elements times dot-product width. Values omit attention products, fused kernels, activations, normalizations, pooling and statevector operations. Twice the listed MAC count approximates FLOPs for the counted multiply-adds only. Single cold-call times include implementation overhead and lack repeated-run calibration. Full training or compute equivalence within the exposé's ±5% target is unverified. [Capacity record](../../reports/guarded_width_v1/capacity.json) · [Measurement source](../../tools/diagnostics/guarded_width_capacity.py)

| Method | Extractors | Tokenizer | Fusion | Temporal | Each VA head | Total parameters | Partial GMAC | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b1 | 308992 | 164864 | 41664 | 7377920 | 66050 | 8025540 | 1.089279 | 0.207 |
| b2 | 308992 | 164864 | 139584 | 7377920 | 66050 | 8123460 | 1.103042 | 0.110 |
| b3 | 308992 | 0 | 19164 | 7377920 | 66050 | 7838176 | 1.065963 | 0.134 |
| 4 | 308992 | 0 | 67661 | 7377920 | 66050 | 7886673 | 1.072199 | 0.157 |
| 6 | 308992 | 0 | 68467 | 7377920 | 66050 | 7887479 | 1.072506 | 0.199 |
| 8 | 308992 | 0 | 69273 | 7377920 | 66050 | 7888285 | 1.072813 | 0.398 |

Each source token passes three independent analytic default.qubit Q/K/V circuits with backpropagation on CPU, even during GPU training. With eight modalities and 120 frames this gives 2,880 logical circuit instances per window, broadcast in the implementation. For width q, each circuit applies q input rotations and three layers of 3q rotations plus q ring CNOTs per layer, then q Pauli-Z expectations. Thus 4/6/8Q imply 40/60/80 rotations and 12/18/24 CNOTs per instance. The statevector has 16/64/256 complex amplitudes, or 256/1,024/4,096 bytes at complex128 before batching and autodiff. Counts describe logical layers and gates; physical transpiled depth and hardware timings are unavailable. Classical-to-quantum and output projections also widen. The 6Q model adds 806 trainable parameters to 4Q. [Active circuit](../../quantum/unified_pqc.py) · [Production fusion](../../models/fusion/qsal_fusion.py)


## Width result and stopping decision

After 60 updates, 6Q minus 4Q joint error was **+0.00140**; the paired participant-bootstrap 95% interval was **−0.00212 to +0.00520**. Positive means worse. Three participants had higher joint error with 6Q and two had lower error. The interval uses 10,000 resamples of the five participants, seed 42. The joint criterion sums valence and arousal recognition MSE and both all-lead forecast MSEs. Fit/inner joint scores before → after one traversal were 0.80177 → 0.56024 / 0.91685 → 0.67531 for 4Q and 0.69605 → 0.56055 / 0.78001 → 0.67671 for 6Q. Distinct initial scores illustrate width-dependent starts. Across all leads 6Q valence MSE decreased from 0.17152 to 0.16936 and arousal MSE increased from 0.17543 to 0.17558. Both stopping criteria applied. The pilot measures early training on one seed; wider models could behave differently after convergence.

| Width | Channel | Current RMSE / CCC | +2.5 s | +5 s | +10 s |
|---|---|---:|---:|---:|---:|
| qsal | valence | 0.40454 / 0.00016 | 0.40901 / -0.00038 | 0.41449 / -0.00034 | 0.42010 / -0.00031 |
| qsal | arousal | 0.40582 / 0.01032 | 0.41125 / 0.00114 | 0.42002 / 0.00114 | 0.42891 / 0.00145 |
| qsal6 | valence | 0.40359 / 0.00032 | 0.40654 / -0.00005 | 0.41243 / -0.00004 | 0.41770 / -0.00000 |
| qsal6 | arousal | 0.41096 / 0.00354 | 0.41128 / 0.00015 | 0.42022 / 0.00009 | 0.42943 / 0.00011 |

The [portable width tables](../../reports/guarded_width_v1/width_lead_results.md) include all twenty leads in the AI-readable archive. The [210 paired lead and recognition rows](../../reports/guarded_width_v1/lead_uncertainty.csv) give normalized RMSE, CCC, percentile intervals, future-level MSE minus the same model's predicted-current hold and displacement skill versus zero change. Equal numbers of keys per participant make the pooled MSE and participant-macro MSE coincide. RMSE is its square root; CCC uses pooled moments with entire participants resampled. Intervals describe five exposed participants conditional on one seed and are pointwise across leads. The [raw-unit conversion](../../reports/guarded_width_v1/inner_leads.csv) multiplies normalized RMSE by 26,225. Slurm replay reproduced the historical seed-42 recognition and 20 lead RMSEs within 0.0001 for all four methods.

At +10 s, 6Q level MSE minus own hold was −0.00076 for valence and −0.00219 for arousal. Displacement skill, computed from forecast minus predicted current against observed future minus observed current, was +0.022 and −0.630 respectively. Near-zero 6Q CCC shows that improved average levels can coexist with poor temporal discrimination. Stronger EDA results, prior multiseed variability and this width contrast provide no basis for a general quantum superiority claim. RQ1 gains a functioning width intervention, RQ2 gains a conditional recognition contrast and RQ3 gains all-lead error, tracking and motion estimates. Independent subject generalization and a benefit from training a shorter head remain open.

## Trajectories

![Recognition, forecast and observed VA on prespecified median- and maximum-motion inner keys](../../reports/guarded_width_v1/inner_trajectories.png)

The plotted intervals share the same cutoff and target timestamps across the five real models. The dotted horizontal line holds the 4Q current estimate. The left panels use participant 8, scary-2, cutoff 2,255,500 ms; the right use participant 7, scary-2, cutoff 2,029,000 ms. Selection used the lower median and maximum measured future RMS movement irrespective of errors or method ranking. Both clips share a stimulus identity. Ground truth before cutoff is unnecessary for H0 inference. Consent-sensitive source media and private arrays stay on the cluster.

## Execution and limitations

HPC root `/hpc/faststorage/chandrayan/experiments/guarded_width_v1.JQypRUe2`. The independent Slurm worker used a Git archive of 74c1f1b, with reusable preparation at `case_v2_causal_h0_h2_v1.AABz5zXs/prepared_v2` under the same experiments parent. Run the pilot module with --prepared and a new --out on a GPU worker, then run the summary, capacity and uncertainty modules. The new checkpoint is `pilot/6q/best.pt`, SHA-256 `f8818f618098614993a5c2271aceae435abe15d3571bc0fc6260d9462eab991f`. It registered 247 of 247 trainable tensors and used 1,305,167,360 peak GPU bytes. The first 6Q Q-circuit update had gradient norm 0.001434 and update/weight norm 0.000946. [Selection receipt](../../reports/guarded_width_v1/selection_6q.json) · [Paired results and inference times](../../reports/guarded_width_v1/paired_width.json)

Slurm 15224 completed in 4m37s with one A100 allocation, four CPUs and 18 GB. The 6Q epoch including train and inner scoring took 139.87 s versus 37.37 s in the historical 4Q job. Same-job batched replay of 160 inner windows took 2.62 s for 4Q and 9.66 s for 6Q, including data preparation. B1/B2/B3 took 0.76/0.44/0.71 s. CPU summary 15226 completed in 5 s; capacity 15227 completed in 13 s. Allocated and measured times differ from pure kernel latency.

The initial sandbox SSH call failed because its UID lacked a user entry. Host Git verified the remote. Moving the worktree from temporary to shared storage failed across mount points. Exporting the committed worker tree to fresh shared storage resolved this. Slurm warned that the submitter's temporary working directory was absent on the worker; the launcher explicitly changed into the shared snapshot before executing tests. The default system Python lacked NumPy; the research virtual environment supplied dependencies. All three jobs exited zero. The [protocol](CASE_Guarded_Ablation_Decisions_v1.md) stopped 8Q training and additional seeds on the measured pilot result. Longer matched exposure would address convergence; separately authorized independent participants and verified acquisition timing would address deployment generalization. Neither is inferred from this cohort.
