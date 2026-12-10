# Guarded CASE-V2 training convergence and checkpoint selection

This study asks whether a complete training pass through the broad causal waveform pool and inner-only checkpoint selection improve B2 recognition or forecasting. It addresses RQ2 and RQ3. RQ1 remains bounded by existing matched fusion and quantum-control evidence.

## Previous checkpoint-selection problem

The prior broad run used blocks of 480 examples or 60 updates, cycling a shuffled 2,505-row pool. Its first visit to every distinct fit key was in block six. Selected checkpoints at blocks 1, 5 and 1 had seen 480, 2,400 and 480 unique examples. No key repeated before first completion of the pool; the block containing that completion mixes new and repeated keys. The ReduceLROnPlateau scheduler received validation scores once per block with patience three. The new procedure calls it once per complete traversal. Both score globally collected predictions. Each of the five inner participants supplies 32 windows, so pooled and participant-macro recognition/forecast MSE agree up to numerical rounding. Replacing the metric name cannot explain altered rankings here. Earlier confirmation participants had already been studied. The old epoch-nine held gains were post hoc and remain a diagnostic reference. Across seeds 42–44, forecast-level MSE was lower than the 480-window reference in all three but recognition improved in two. Seed 43 supplied the largest gains (recognition 0.59486 to 0.41683 and future level 0.61091 to 0.42463), so the average was sensitive to that seed. [Broad-coverage study](CASE_V2_Causal_Full_Coverage_Generalization_and_Forecasting_v1.md)

## Data and full-pass contract

The unchanged indexed input uses eight calibrated 1 kHz streams in 500 ms frames, a 60-second history, a 10-second horizon, fit-participant normalization, and strict past-only DAQ support. Annotation history is absent. The five-second nominal guard qualifies claims about stimulus events because independently synchronized playback onset and offset remain unavailable. Participants 26–30 stayed sealed. The 25 development participants split into fit 11–25, inner 6–10 and confirmation 1–5. The 2,505 fit keys reuse the broader spaced grid from 18,890 available fit cutoffs. The 160 inner and 160 confirmation keys are identical to the earlier B2 references. Eight shared stimulus identities support a familiar-stimulus held-person evaluation.

The audit rehashed **200 waveform assets**. The median fit cutoff gap within clip was 5.0 s, with median adjacent waveform overlap of 91.7%. Fit windows accounted for 150,300 window-seconds and 16585.0 seconds of distinct covered clock time across participant/clips. Held splits used equal participant counts per clip and matched window keys. Their input and target distributions are not identical. Across the eight endpoint channels, the maximum fraction outside the fit 1st–99th percentile range was 19.4% on inner and 61.8% on confirmation. Respiration was the largest confirmation departure. Held current VA in confirmation was more variable in both channels than in inner validation. These statistics are diagnostic, not normalization inputs. [Cohort audit](../../reports/case_v2_causal_convergence_v1/cohort_audit.json)

Each traversal presents all 2,505 fit keys once in a fresh seeded shuffle, in 313 batches of eight plus one of one. Each of seeds 42–44 completed five traversals and **1,570 updates**. This changes update exposure, ordering and scheduler cadence relative to the 540-update baseline. It tests adequacy of the training recipe and cannot identify the effect of added updates independently. The joint MSE objective, B2 fusion, waveform encoders, no-history input, AdamW, fit-only scale, target units and references were retained. Curves score the unchanged 480 fit anchors and 160 inner keys even though optimizer exposure uses 2,505 rows per pass. The plan froze the first minimum joint inner participant-macro MSE after one full pass and prespecified first pass, fixed two passes and final diagnostics. Evaluation began after all seeds' selections were locked. [Decision and cost record](../../reports/case_v2_causal_convergence_v1/decision.md) · [Experiment matrix](../../reports/case_v2_causal_convergence_v1/experiment_matrix.csv) · [Checkpoint manifest](../../reports/case_v2_causal_convergence_v1/checkpoint_manifest.json)

## Convergence and held results

| Policy | Inner recognition | Inner future level | Confirmation recognition | Confirmation future level |
|---|---:|---:|---:|---:|
| Original 480-window B2 | 0.34813 | 0.36039 | 0.54262 | 0.56705 |
| Prior broad selected B2 | 0.34642 | 0.34986 | 0.53939 | 0.58305 |
| Prior broad fixed block 9 | 0.37557 | 0.40520 | 0.48654 | 0.49255 |
| Full traversal selected B2 | 0.37040 | 0.39409 | 0.51490 | 0.54063 |
| Full traversal first pass | 0.44392 | 0.46311 | 0.52469 | 0.54790 |
| Full traversal fixed two passes | 0.46006 | 0.46430 | 0.47036 | 0.48277 |
| Full traversal final (5) | 0.56595 | 0.56315 | 0.60876 | 0.65893 |
| EDA ridge / persistence | 0.27825 | 0.29030 | 0.43791 | 0.44576 |
| Robust waveform ridge / persistence | 0.64534 | 0.65113 | 0.47859 | 0.48856 |
| Train mean | 0.33744 | 0.35336 | 0.50970 | 0.52337 |

Values are summed valence/arousal participant-macro MSE, averaged over matched seeds for neural arms. Lower is better.

| Confirmation channel and task | Original RMSE / CCC | Full traversal selected RMSE / CCC |
|---|---:|---:|
| valence recognition | 0.53565 / 0.00530 | 0.53722 / 0.21809 |
| arousal recognition | 0.50357 / 0.05684 | 0.47417 / 0.24354 |
| valence forecast | 0.54530 / -0.00812 | 0.55690 / 0.20745 |
| arousal forecast | 0.51730 / 0.03335 | 0.47867 / 0.22796 |

| Seed | Selected traversal | Fit joint, selected → final | Inner joint, selected → final | Leave-one-inner-person winners |
|---|---:|---:|---:|---|
| 42 | 1 | 0.40488 → 0.15247 | 0.73780 → 0.99326 | 1, 1, 1, 1, 1 |
| 43 | 1 | 0.44072 → 0.13799 | 0.79940 → 1.39574 | 3, 3, 1, 1, 1 |
| 44 | 2 | 0.29558 → 0.14564 | 0.75625 → 0.99831 | 2, 2, 2, 2, 2 |

Among the three distinct locked pass snapshots (1, 2 and 5), the inner choice ranked 2, 3, 1 on confirmation for seeds 42–44. Those ranks diagnose selection transfer and did not enter checkpoint selection.

Mean inner rebound from minimum to final was 0.36462 under full traversal and 0.08761 under the previous fixed-update schedule. The schedules have different exposure and checkpoint cadence, so this is a descriptive comparison.

[Per-channel recognition metrics](../../reports/case_v2_causal_convergence_v1/recognition_metrics.csv) · [Forecast horizons](../../reports/case_v2_causal_convergence_v1/forecast_horizons.csv) · [Training curves](../../reports/case_v2_causal_convergence_v1/learning_curves.svg) · [Selection audit](../../reports/case_v2_causal_convergence_v1/selection_stability.json)

| Confirmation paired difference | Channel | Mean MSE difference | 95% participant interval |
|---|---|---:|---:|
| forecast vs historical 480 | arousal | -0.03871 | [-0.05710, -0.02032] |
| forecast vs own persistence | arousal | +0.00245 | [-0.00439, +0.01050] |
| forecast vs historical 480 | valence | +0.01230 | [-0.08160, +0.13763] |
| forecast vs own persistence | valence | +0.01292 | [-0.01183, +0.04467] |
| recognition vs historical 480 | arousal | -0.02870 | [-0.05081, -0.00181] |
| recognition vs historical 480 | valence | +0.00098 | [-0.06169, +0.08065] |

## What the evidence supports

Selected full-traversal B2 scored 0.51490 for confirmation recognition and 0.54063 for future level. The selected treatment did not establish a consistent advantage over both the original B2 and causal EDA reference across held cohorts, seeds and channels. For motion, 0 of 8 selected confirmation channel/task intervals were wholly below zero change. Detailed motion results distinguish first-future, current-anchor, terminal and adjacent-step changes. The fixed exposures are diagnostic and did not enter checkpoint selection. [Group comparisons](../../reports/case_v2_causal_convergence_v1/paired_comparisons.json) · [Motion metrics](../../reports/case_v2_causal_convergence_v1/motion_metrics.csv)

Full traversal removed the early-partial-exposure issue, but it did not resolve held-person generalization. The learning curves distinguish lower fit losses from inner rebound. EDA ridge with predicted-current persistence remains the level reference. B1, B3 and QSAL were not expanded. Their prior limited-coverage H0/H2 evidence is retained and cannot rank full-traversal methods. No stronger teacher or validated predicted-history gain emerged, so no H2 training was launched. The evidence does not justify nominating a neural checkpoint for independent evaluation. Any future prospective claim requires a frozen protocol, explicit authorization, and a defensible timing statement. A new development subject or crossed stimulus comparison with prospectively specified selection could address transportability. Repeating the same held-person selection on these cohorts would add little independent evidence.

Intervals average seed-paired participant effects before bootstrapping the five independent people. They are descriptive and do not count the 160 correlated windows as independent observations. Inner selection can be sensitive to which people are included. Sensor-range and target-distribution differences demonstrate measured group shift, but the observational contrast does not isolate a unique cause of validation rebound. Shared videos and the limited independent-person count leave crossed generalization and sealed performance unverified.

## Reproducibility

Use the [configuration](../../configs/case_causal_convergence_v1.json), [trainer](../../training/case_causal_convergence.py), [SLURM launcher](../../slurm/case_causal_convergence.sbatch), [reproduction commands](../../reports/case_v2_causal_convergence_v1/reproduction.md), and [resource record](../../reports/case_v2_causal_convergence_v1/resource_usage.json). Per-channel MSE/RMSE/CCC/Pearson, bias, variance, participant and stimulus errors, horizon error, all four displacement/change definitions and group bootstrap comparisons are stored with the experiment. Checkpoint binaries remain on persistent storage. The tracked manifest provides verified hashes and source/model-selection provenance. The retrospective CASE-V1/V2, guarded H0/H2, broad fixed-update CASE-V2 and native OMG results remain separate experimental protocols.
