# End-to-end training convergence and generalization remediation

7 December 2026 · Technische Hochschule Ingolstadt · Research branch `research/omg-expressive-information-v1` · Model and data-contract base `792450b33cf552d67aa9d9d505b88e42a9541f3d`

## What was failing

The original runs demonstrate training convergence in the practical sense of falling training objectives. In both domains, the more persistent problem was held-group performance after the early validation minimum. Historical four-method CASE used 28,560/7,140 windows from 20/5 subjects. Historical OMG used 1,517/345 windows from 50/14 sources. The rows overlap in time. The subject or source counts describe independent groups more faithfully than the window counts.

| Historical experiment | Epochs | Training first → last | Held first → minimum → last | Selected epoch | SLURM runtime |
|---|---:|---:|---:|---:|---:|
| OMG B1 | 10 | 3.48495 → 0.37437 | 4.24577 → 4.13317 → 4.14241 | 4 | 3m07s |
| OMG B2 | 9 | 3.38132 → 0.38390 | 4.11359 → 4.06404 → 4.23495 | 3 | 2m39s |
| OMG B3 | 16 | 3.56155 → 0.79241 | 4.17702 → 4.11270 → 4.20844 | 10 | 6m36s |
| OMG QSAL | 8 | 3.09632 → 1.18788 | 4.13653 → 4.09587 → 4.25642 | 2 | 4m49s |
| CASE-V1 B1 | 3 | 0.30886 → 0.09193 | 0.85161 → 0.73131 → 0.73131 | 3 | 15m51s |
| CASE-V1 B2 | 3 | 0.27406 → 0.05099 | 0.73451 → 0.73451 → 0.82900 | 1 | 24m39s |
| CASE-V1 B3 | 3 | 0.32377 → 0.16091 | 0.68033 → 0.68033 → 0.85061 | 1 | 22m13s |
| CASE-V1 QSAL | 3 | 0.38149 → 0.21376 | 0.88071 → 0.88071 → 0.91765 | 1 | 70m42s |
| CASE-V2 B2 | 1 | 0.35215 | 0.78091 | 1 | 12m05s |

Historical OMG columns use batch-aggregated CCC+0.2 MSE. Historical CASE uses sums of four channel MSEs, with online batch training aggregation and pooled held evaluation. Interpret trends within rows. Individual train MSE/CCC series for legacy OMG and training CCC and actual LR per epoch for legacy CASE are unavailable. The reconstruction retains every archived epoch, available task components, full held CASE metrics, frozen OMG evaluation metrics, settings, runtimes where identifiable, and checkpoint digests. Native OMG history previously had a target-limited shape endpoint. The published CPU replay showed 204 of 345 held native futures were constant, and 185 windows remained in the cutoff utterance.

## Engineering changes and experimental controls

B1 uses classical attention fusion, B2 uses projected concatenation, B3 compresses projected features into a PQC fusion map, and QSAL applies separate PQC query, key and value transforms before Gaussian attention. The production wrappers and temporal recognition/forecast paths are unchanged. CASE uses the existing fixed H0 B2 wrapper that registers the concatenation projection before optimizer creation. All arms use history-only observation tensors. OMG uses modality masks on cached 10/10 sequences at 2 Hz. CASE-V1 uses eight scalar physiological channels, 120/20 at 2 Hz. CASE-V2 uses waveform frames and a B2-specific encoder and is an explicit representation ablation.

The confirmed evaluation defect was comparability. The legacy OMG checkpoint selector used a nonlinear CCC averaged over minibatches, and the historical learning curves gave on-update training losses versus frozen validation metrics. The new pilot evaluates both partitions using the same fixed post-epoch weights in evaluation mode and the same pooled CCC, pooled MSE and equal-group MSE logic. It retains online losses separately and uses validation group-macro MSE for joint OMG selection. Historical CASE retains pooled four-term MSE selection. OMG retains the previously frozen direct-MSE correction and arm-specific production weight decay. This comparison changes the selector and objective relative to the legacy run and uses a different held split. The historical-versus-new values therefore establish convergence behaviors and are unsuitable for causal attribution. The earlier paired three-fold B2 test isolates the CCC-to-MSE change and found CCC+MSE increased joint source-macro MSE by 0.13050 [0.05664, 0.21445].

The pilot added finite-gradient failure handling and durable epoch records, fixed group window identity hashes, per-step losses and pre-clip gradient norms, first-update component gradient/update statistics and activation variance. Prediction variance, task-specific CCC/MSE, horizon MSE, and zero-change skill under two anchors and adjacent differences are recorded. The B2 shared fusion gradient cosine is measured on the first update of an epoch only. This is a local task interaction diagnostic and can change with minibatch composition. First-update component statistics measure magnitude and update balance, with explicit missing-gradient denominators. A small or missing gradient is interpretable only in context of which arm supervises that path. CUDA was seeded with fixed minibatch permutations. Bitwise equivalence across repeat training allocations was outside the measured scope.

The sustained pilot uses the original 50 OMG training sources only. Split seed 42 identifies 33/17 sources, with 954/539 windows after the frozen cap of 128 per source. It uses 12 epochs, batch 8, AdamW LR 0.0003 and clipping at 1. The separate 32-window fit probe uses 64 updates per method over 16 epochs, with the same observations scored in evaluation mode. CASE-V1 uses historical Fold 1, four evenly spaced windows per subject/video, and the original three-epoch LR 0.0001, weight decay 0.0001 and clipping 0.5. This bounded subset probes convergence and generalization behavior. The historical full-fold histories above remain the evidence at full CASE window coverage. Neither domain uses official test payloads. Prospective CASE remains blocked on the original DAQ and acquisition timing, and no retrospective data was converted into a prospective export.

The train-only mean and ridge use the exact same split, with pre-cutoff modality pooling for ridge, train-only fitting and training-group weights. The model's recognition hold uses its own predicted current VA. The true-current hold is evaluation-only. Within-future displacement uses the first forecast step as an anchor. Current-anchor displacement compares the predicted forecast minus the predicted current with the equivalent true-label difference. Absolute changes in forecast level can affect current-anchor error even when the path is flat. Successful forecasting calls for useful level error and a repeatable gain over zero change in path shape.


## Confirmed data-loader throughput defect

The native OMG loader retained one decoded NPZ at a time. With shuffled batches, visits to different sources repeatedly evicted the prior shard. The allocation showed repeated large reads and shared-storage waits while fit was still progressing. I implemented opt-in bounded LRU caching of decoded native shards and exposed it as `decoded_cache_shards` in the existing OMG production-remediation recipe. The default remains one. Each returned tensor is still copied from storage-backed NumPy arrays before use, and manifests, masks, order and sample identity are unchanged.

On the same ordered 160 development windows, the one-shard cache decoded 152 shards per pass. The 64-shard capacity decoded 35 on the first pass and zero on the repeat. Times were 1.163/1.151 s versus 0.209/0.015 s. All four outputs had identical hashes over inputs, labels and metadata. The 64-shard run retained 90.1 MiB of NumPy arrays for these windows. These are CPU loader timings with manifests already validated, and filesystem caching can affect wall-clock comparisons. The decode counts directly establish the corrected behavior. The GPU pilot used the original loader because it was already running. A future throughput check can opt in while preserving the sample order. The timing comparison applies to CPU data loading. Held-group metrics were measured with the original loader.


## Label support and group shift on the exact pilot keys

The repeated-read check produced identical collated metadata, input tensors, masks and targets for the first eight selected windows in each partition. The held CASE recognition target SD rises from 0.376/0.368 in fit to 0.486/0.494 in validation. Its held valence mean moves from +0.055 to −0.023, and arousal rises from +0.036 to +0.104. These are direct distribution differences for the sampled subjects. They leave open how much of the error gap comes from target shift, physiology or stimulus response. CASE held arousal current-anchor zero-change MSE is 0.01811 versus 0.00571 in fit, so comparing raw change error across partitions without its baseline can mislead.

Native OMG has 554/954 constant VA futures in fit and 286/539 in held validation. The cutoff and all forecast steps belong to one utterance in 506/954 and 258/539 windows, respectively. Mean adjacent VA changes on the held set are 0.00810/0.00469. Changes are therefore concentrated in part of the window distribution. These measured restrictions help explain why success on future level MSE can coexist with weak within-future movement. The amount of latent predictive information in the available media remains unidentified.

## Sustained fits and held-group performance

The model scores are sums over recognition and forecast VA MSE. Each row uses the same metric in train and evaluation within its domain. Epoch 0 measures the initialized model. The best held epoch excludes epoch 0.

| Domain/method | Fit epoch 0 → final | Held epoch 0 → selected → final | Selected epoch | Held minus fit at selected epoch | Median epoch seconds |
|---|---:|---:|---:|---:|---:|
| OMG B1 | 0.68781 → 0.06708 | 0.79026 → 0.35099 → 0.48605 | 4 | +0.08561 | 9.80 |
| OMG B2 | 0.63274 → 0.07959 | 0.79305 → 0.31563 → 0.36198 | 7 | +0.12950 | 9.61 |
| OMG B3 | 0.99659 → 0.13483 | 1.17080 → 0.35264 → 0.50132 | 3 | +0.05378 | 13.50 |
| OMG QSAL | 0.88331 → 0.13795 | 1.10491 → 0.43814 → 0.58347 | 1 | -0.09777 | 22.47 |
| CASE-V1 B1 | 0.76273 → 0.42158 | 1.19195 → 0.83062 → 0.83062 | 3 | +0.40904 | 5.67 |
| CASE-V1 B2 | 0.91473 → 0.39735 | 1.38891 → 0.87275 → 0.87275 | 3 | +0.47540 | 5.54 |
| CASE-V1 B3 | 0.91909 → 0.44904 | 1.29079 → 0.78438 → 0.78438 | 3 | +0.33534 | 9.75 |
| CASE-V1 QSAL | 0.79874 → 0.48245 | 1.22215 → 0.90205 → 0.90205 | 3 | +0.41960 | 43.76 |

![Joint sustained fit curves](../../reports/convergence_remediation_v1/learning_curves.svg)

| OMG 32-window fit | Initialized → final | Best in-sample epoch and MSE |
|---|---:|---:|
| B1 | 0.64751 → 0.38434 | 16, 0.38434 |
| B2 | 0.51402 → 0.39076 | 10, 0.38927 |
| B3 | 0.90346 → 0.37789 | 16, 0.37789 |
| QSAL | 0.74764 → 0.39850 | 15, 0.28092 |


### Held-group generalization

All four 12-epoch OMG arms improved held MSE over epoch 0 and later regressed from their selected minimum. The clearest case is QSAL, which selected epoch 1 at 0.43814 and ended at 0.58347 even as fit MSE fell to 0.13795. The small-fit probes establish substantial reductions over 64 updates, with visible plateaus or rebounds in several arms. Those probes used fewer updates than the full runs and are insufficient to establish a capacity limit.

On the exact native OMG keys, train mean and ridge yielded joint source-macro MSE of 0.40354 and 0.38204. B1, B2 and B3 beat both on this metric. QSAL lost to both. The paired source-bootstrap differences versus ridge were B1 −0.03105 [−0.13775, +0.08916], B2 −0.06641 [−0.21336, +0.07793], B3 −0.02940 [−0.12760, +0.07524], and QSAL +0.05610 [−0.12260, +0.25410]. The pooled ridge MSE is 0.29353, which illustrates the different influence of heavily sampled sources. The intervals resample paired held groups with the fitted and selected models fixed. They exclude training-seed and selection uncertainty.

The bounded 640/160-window CASE-V1 runs all selected epoch 3. B3 had the lowest held pooled joint MSE, 0.78438, versus mean 1.00042 and ridge 0.89147. B1 and B2 also beat these pooled references. QSAL beat the mean and lost to ridge. B3's paired equal-subject MSE difference versus ridge was −0.10710 with a descriptive five-subject interval [−0.21700, −0.00036], favoring B3 in four of five people. This result is conditional on one undersampled retrospective fold. The historical full-window CASE results show earlier overfit for several methods and use far more updates per epoch. Three epochs in the bounded run therefore leave saturation and later generalization behavior undetermined.

## Forecast levels, hold and path shape

Forecast MSE is reported in the domain's selection aggregation. Forecast-minus-own-hold is pooled, with negative values favoring the changing forecast. Zero-change skills use pooled MSE and positive values favor the learned changes.

| Domain/method | Recognition MSE V/A | Forecast MSE V/A | Forecast minus own hold V/A | Current-anchor skill V/A | First-future skill V/A |
|---|---:|---:|---:|---:|---:|
| OMG B1 | +0.11781/+0.05783 | +0.11401/+0.06134 | -0.00252/-0.00277 | -0.10691/-0.74181 | -0.00016/+0.00011 |
| OMG B2 | +0.10728/+0.04805 | +0.11239/+0.04791 | +0.00195/-0.00166 | -0.04202/-0.11698 | +0.00009/-0.00007 |
| OMG B3 | +0.11457/+0.06306 | +0.11001/+0.06500 | +0.00042/-0.00072 | -0.02367/-0.01566 | +0.00052/+0.00022 |
| OMG QSAL | +0.15826/+0.06283 | +0.15160/+0.06545 | +0.00083/-0.00025 | -0.01787/-0.00299 | +0.00041/-0.00055 |
| CASE-V1 B1 | +0.21198/+0.20131 | +0.20994/+0.20740 | -0.01522/+0.00117 | -0.39074/-0.49220 | -0.00797/-0.00422 |
| CASE-V1 B2 | +0.23721/+0.19807 | +0.22777/+0.20970 | -0.02199/+0.00912 | -1.62777/-0.35620 | -0.01025/+0.00716 |
| CASE-V1 B3 | +0.18755/+0.20756 | +0.18817/+0.20110 | -0.01207/-0.00759 | -0.80482/-0.69178 | -0.01000/+0.00179 |
| CASE-V1 QSAL | +0.20715/+0.22588 | +0.22763/+0.24139 | +0.00791/+0.01087 | -8.45562/-3.07583 | -0.00308/-0.00170 |

| Reference, exact same held observations | Recognition MSE V/A | Forecast MSE V/A |
|---|---:|---:|
| OMG mean | +0.14318/+0.06136 | +0.13533/+0.06367 |
| OMG ridge | +0.14437/+0.04832 | +0.13408/+0.05528 |
| OMG ridge hold | +0.14437/+0.04832 | +0.13709/+0.05507 |
| OMG privileged evaluation oracle | — | +0.01810/+0.00753 |
| CASE mean | +0.24211/+0.24860 | +0.25600/+0.25371 |
| CASE ridge | +0.22867/+0.20859 | +0.24176/+0.21245 |
| CASE ridge hold | +0.22867/+0.20859 | +0.24158/+0.21238 |
| CASE privileged evaluation oracle | — | +0.00715/+0.01811 |

### Forecast baselines and genuine change

On the pilot's pooled forecast metric, OMG B1 and retrospective CASE B3 improved against their own predicted recognition hold in both channels. B2 and B3 had mixed-channel hold comparisons on native OMG, and CASE QSAL lost in both channels. No production arm had a positive current-anchor skill in both channels. The largest positive first-future skill among the eight primary arms was +0.00716 for CASE-V1 B2 arousal, where the model lost to its own hold on forecast-level error. For native OMG, first-future skill was within ±0.00055 across all eight method/channel scores. These magnitudes and the intervention results support separating improved level estimates from learned trajectory movement.

### B2 forecast interventions on the fixed OMG split

Arm-specific criteria select the checkpoint on supervised tasks. Recognition-only has no trained forecast head. Forecast-only has no supervised current anchor. The residual versus delta comparison shares displacement supervision and changes the head parameterization and initialization together.

| B2 arm | Epoch | Recognition MSE V/A | Forecast MSE V/A | First-future skill V/A |
|---|---:|---:|---:|---:|
| delta 42 | 4 | +0.10680/+0.07482 | +0.11021/+0.08050 | +0.00064/-0.00072 |
| direct 42 | 7 | +0.10728/+0.04805 | +0.11239/+0.04791 | +0.00009/-0.00007 |
| direct 43 | 4 | +0.12713/+0.05770 | +0.12552/+0.06120 | +0.00108/+0.00001 |
| forecast only 42 | 6 | — | +0.13553/+0.06019 | -0.00010/+0.00003 |
| half forecast 42 | 11 | +0.10455/+0.03687 | +0.11379/+0.04174 | +0.00046/+0.00007 |
| recognition 42 | 4 | +0.11899/+0.05629 | — | — |
| residual 42 | 9 | +0.12535/+0.06970 | +0.12512/+0.07540 | -0.00000/-0.00000 |


At seed 42, B2's direct objective reached 0.31563 held joint source-macro MSE at epoch 7 and 0.36198 at epoch 12 while fit MSE decreased to 0.07959. With the same windows and seed 43 for initialization and minibatches, B2 selected 0.37155 at epoch 4 and ended at 0.51797. This spread cautions against ranking methods from seed 42 alone. The 12-epoch experiment uses more windows and updates than the earlier five-per-source CPU pilot. Their difference cannot identify a budget-only effect.

Adding current-anchor delta loss to the otherwise unchanged B2 lowered fit joint level MSE to 0.03866 but selected held joint MSE increased to 0.37233. The residual head plus the same delta term selected 0.39557, with held within-future movement numerically near zero. The only positive first-future skill of the seed-42 direct run was +0.00009 in valence. Its arousal change skill was −0.00007. With residual coupling, current-anchor valence skill was +0.00821, but the within-future displacement skill and forecast lift over hold were negligible. Better anchoring can prevent a recognition/forecast offset from masquerading as learning trajectories.

The sampled direct B2 shared-fusion gradient cosines were negative in 3/12 epoch probes at seed 42 and 6/12 at seed 43. Medians were +0.412 and +0.376. Pre-clip gradient norms crossed the clipping threshold in 9.7% and 10.8% of training steps. These measurements show intermittent local conflict without evidence of uniformly opposing tasks or a persistently dead update path.


Halving the forecast-loss weight lowered seed-42 selected joint held MSE from 0.31563 to 0.29695 with the same window order and initial predictions. The arm selected epoch 11. Its pooled forecast MSE exceeded the model's own recognition hold by +0.00939/+0.00370, with first-future skill of only +0.00046/+0.00007. The paired source-macro change was −0.01868 [−0.12194, +0.09017]. This is a one-split level improvement from a controlled loss reweighting, with no meaningful change improvement. Keep it as a prespecified secondary arm; the primary comparison retains direct equal weighting.


### Circuit activations and updates

OMG B3's first PQC probe had output SD 0.053 and gradient L2 0.0435, with a relative AdamW update of 0.00357. The output SD reached 0.514 during training. QSAL initially showed output SDs of 0.059, 0.064 and 0.085 for Q/K/V. The respective first pre-clip gradient norms were 0.000286, 0.000574 and 0.045509, while the actual relative AdamW updates were 0.00282, 0.00246 and 0.00278. Thus much smaller Q/K gradients did not translate to proportionally smaller first updates. By epoch 7 all three output SDs had exceeded 0.43 in an epoch probe. These are batch-sensitive measurements of the original circuits. They support a transient low-variance regime and verify trainable circuit paths. They cannot establish a fusion benefit or resolve how much of each representation is predictive.

The production temporal decoder has separate learned horizon queries and a shared per-channel scalar readout. The forward path permits different values at each horizon. Nearly flat output paths are observed behavior under these fitted weights. The paired supervision changes separate some loss effects from exact architectural constraints.

## CUDA feasibility and resource use

Smoke runs used three true optimization steps and one held-group pass on each domain/method. The models and optimizers were restored into fresh instances and produced identical held predictions. The reported PyTorch peak includes simultaneously live restored weights and optimizer state. Later-step median excludes the first timed iteration, which includes first-call setup. CASE smoke was batch 1. OMG smoke was batch 8. The sustained pilot used batch 8 in both domains.

| Smoke | GPU allocated peak MiB | Later train step seconds | Held pass seconds | Median round-trip-copy sample range (µs) |
|---|---:|---:|---:|---:|
| CASE B1 | 292.7 | 0.038 | 0.008 | — |
| CASE B2 | 294.8 | 0.034 | 0.008 | — |
| CASE B3 | 285.2 | 0.052 | 0.017 | 67.8–67.8 |
| CASE QSAL | 287.1 | 0.149 | 0.046 | 71.7–76.1 |
| OMG B1 | 283.6 | 0.027 | 0.006 | — |
| OMG B2 | 284.1 | 0.023 | 0.005 | — |
| OMG B3 | 279.9 | 0.043 | 0.015 | 68.7–68.7 |
| OMG QSAL | 281.7 | 0.097 | 0.035 | 67.8–73.1 |


Jobs `12621`, `12622` and `12627` used one NVIDIA A100 80 GB PCIe MIG 2g.20gb slice at a time. Each job requested four CPU cores and 40 GiB host RAM. Job 12621 failed after one second because Git was unavailable on the compute node. The fixed launcher receives the revision from the submission host. The sole smoke retry finished in 1m04s with 52.239 CPU seconds and eight passes. The sustained job completed all 18 arms in 34m11s with 27m07.350s CPU time, 2.47 GiB peak host RSS, and 586 MiB scheduler-reported GPU memory. Peak per-arm PyTorch allocated memory was 334.8 MiB. Total allocation walltime was 35m16s. Energy accounting returned zero, so there is no usable energy measurement. Shared-storage waits contributed to the walltime. The forward-copy microbenchmark reports synchronized tensor copies on observed circuit input shapes. It excludes circuit evaluation and backward copies. Full step timings include both.

CASE-V2 B2 remains supported by its historical GPU run. The new GPU matrix covered the common CASE-V1 scalar and OMG native contracts. No prospective CASE or all-method waveform run was performed.


## Interpretation and next thesis experiment

**RQ1, fusion contribution.** The four production methods are directly comparable at the specified data and fit budgets. Parameter counts and circuit/runtime diagnostics accompany the ranking. The methods differ in topology, hidden representations and, for OMG B2, inherited weight decay. Attribute a causal contribution to the quantum map only after a real-data within-topology comparison of active, frozen, nonentangling and parameter-matched classical maps.

**RQ2, recognition.** Keep post-epoch train and held metrics identical. Pick checkpoints on an inner development set, preserve ridge and train mean, and report paired held-group effects over multiple splits and seeds. CASE also needs an explicit stimulus/phase control. In the previous full retrospective fold that control produced recognition MSE 0.11419/0.09189, versus 0.21931/0.15525 for physiology ridge. For CASE-V2, the prior key-matched B2 replay lowered forecast level MSE from 0.22943/0.24379 to 0.19501/0.18848 with descriptive participant intervals spanning zero. That ablation changes both the representation and encoder. One saved waveform epoch cannot establish optimization behavior.

**RQ3, forecasting.** Keep native OMG as the primary endpoint and evaluate reconstructed PCHIP separately. Report mean, ridge, predicted-current hold and both displacement anchors. Weak change skill is consistent with limited supervision and feature information and can also reflect model inductive bias. Existing comparisons cannot identify a universal ceiling. CASE waveform first-future skill on the previous matched replay was only +0.00021/+0.00010. Valid prospective CASE claims still require real DAQ support, clock/boundary evidence and retraining under the causal contract.

The larger experiment should freeze the direct-MSE primary analysis, use the three prespecified seeds and appropriate independent split/fold coverage, and predeclare comparisons before scoring. Any alternative loss with promising change skill should remain secondary until it reproduces on additional sources. Keep the existing CASE and OMG historical runs and the offline waveform representation ablation. The bounded pilot cannot substitute for the full five-fold CASE comparison, multi-seed OMG evaluation, or within-topology quantum attribution.

## Reproduction and lineage

Use the existing project environment and the same approved development roots. The wrappers, production configs, frozen CASE Fold 1 index and native OMG manifest are required. The compute nodes may lack Git on PATH. Export the revision from the submission host and keep one active job at a time. Both stages need a fresh private output directory. Commands below omit the job-log destinations for readability; production submissions specified private `--output` and `--error` paths.

```bash
export CONVERGENCE_BASE_REVISION=$(git rev-parse HEAD)
sbatch slurm/convergence_remediation_v1.sbatch smoke "$PWD" "$PROJECT_PYTHON" \
  "$PRIVATE_SMOKE_RUN" "$OMG_ROOT" "$OMG_WINDOWS" "$CASE_FOLD_MANIFEST"
# Wait for the smoke to finish and verify all eight entries in status.csv.
sbatch --time=02:00:00 slurm/convergence_remediation_v1.sbatch pilot "$PWD" "$PROJECT_PYTHON" \
  "$PRIVATE_PILOT_RUN" "$OMG_ROOT" "$OMG_WINDOWS" "$CASE_FOLD_MANIFEST" "$PRIVATE_SMOKE_RUN"
"$PROJECT_PYTHON" -B -m tools.diagnostics.convergence_loader_integrity \
  --windows "$OMG_WINDOWS" --case-manifest "$CASE_FOLD_MANIFEST" --omg-root "$OMG_ROOT" \
  --out "$FRESH_LOADER_REPORT"
"$PROJECT_PYTHON" -B -m tools.diagnostics.convergence_results \
  --pilot "$PRIVATE_PILOT_RUN" --smoke "$PRIVATE_SMOKE_RUN" --out "$FRESH_REPORT"
"$PROJECT_PYTHON" -B -m tools.diagnostics.plot_convergence "$FRESH_REPORT"
"$PROJECT_PYTHON" -B -m tools.diagnostics.convergence_cache_benchmark \
  --windows "$OMG_WINDOWS" --out "$FRESH_CACHE_BENCHMARK"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PROJECT_PYTHON" -B -m pytest -q -p no:cacheprovider tests/test_convergence_remediation.py \
  tests/test_omg_*.py tests/test_case_v2_*.py tests/test_pretrained_encoders_compatibility.py
```

The selected regression suite passed **191 tests**. The batch launcher passed shell syntax validation. Reconstructing the nine archived histories and best-checkpoint digests before and after the pilot yielded byte-identical JSON. The [versioned results](../../reports/convergence_remediation_v1/) include historical reconstruction, level and displacement curves, horizons, first-update component diagnostics, paired group differences, smoke resource measurements, loader fingerprints, checkpoint hashes and provenance. The private approved experiment directory contains per-step metrics, complete epoch JSON, checkpoints and error logs. New experiment output and old data never share a write destination.
