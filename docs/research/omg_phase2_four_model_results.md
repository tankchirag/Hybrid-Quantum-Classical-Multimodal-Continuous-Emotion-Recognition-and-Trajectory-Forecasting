# Phase 2 OMG-Emotion: Four-Model GPU Training, Evaluation and Baseline Results

**Project:** Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting
**Institution:** Technische Hochschule Ingolstadt (THI)
**Author:** Tank Chirag Girishbhai
**Study:** Phase 2 — OMG-Emotion expressive affective domain
**Report date:** 5 December 2026
**Evidence status:** Completed, single-seed, source-disjoint *development* experiments; **not** a final held-out-test benchmark
**Suggested repository path:** `docs/research/omg_phase2_four_model_results.md`

> **Scope and source of truth:** This is a consolidated, human-readable report of observed OMG experiments. Numerical results are transcribed from the HPC job logs and JSON/CSV outputs shared in the conversation. The machine-readable files and original checkpoints are authoritative. This report does not imply access to sealed official validation/test media, re-extraction of the original media on HPC, multi-seed confidence intervals, or a verified audio-encoder checkpoint. Earlier `phase2_omg.md` is a design document; this report records the executed protocol, which differs in important respects.

## 1. Executive summary

Four multimodal forecasting methods—**B1 classical attention**, **B2 concatenation**, **B3 parameterized quantum circuit (PQC) fusion** and **QSAL quantum self-attention**—were trained on the same OMG-Emotion source-disjoint internal development split. All four training runs completed with early stopping and wrote `best.pt`, `last.pt`, `history.json` and `summary.json`. The separate four-method optimization-throughput benchmark and global development-validation evaluation also completed.

**B2 achieved the lowest best recorded development validation loss (4.0640)** and the highest global recognition and forecasting concordance (CCC) on both valence and arousal among these four runs. **QSAL achieved the smallest forecasting RMSE** on both dimensions, but this should not be mistaken for superior concordance or generalization. **Every model was worse in RMSE than a constant predictor fitted to the *training* labels**, for both recognition and forecasting and both affect dimensions. Arousal forecasting CCC was near zero or negative for all methods, especially for longer forecast horizons. The present experiments therefore establish implementation and training feasibility, but **do not establish useful forecasting superiority over trivial baselines or a quantum advantage**.

## 2. Dataset, task and evaluation contract

| Item | Executed development setting |
|---|---|
| Corpus | OMG-Emotion; expressive behavioral domain |
| Active modalities | Video, audio, text |
| Offline frozen feature dimensions | Video 512; audio 768; text 384 |
| Intended feature encoders | AffectNet-trained ResNet18; wav2vec2; MiniLM |
| Source-disjoint development pool | 84 cached original training sequences |
| Internal model-training windows | **1,517** |
| Internal model-validation windows | **345** |
| Sampling rate | 2 Hz (0.5-second interval) |
| Observation context | T = 10 steps = 5 seconds |
| VA history fed to models | Disabled: K_input = 0; ground-truth past VA unavailable as model input |
| Forecast horizon | H = 10 steps = 5 seconds |
| Batch size | 8 |
| Training seed | 2026 |
| Objective | Shared recognition + forecasting multitask VA loss |
| Optimizer | AdamW, initial LR 3e-4; model-specific weight decay from YAML |
| Scheduler and stopping | ReduceLROnPlateau; 20-epoch ceiling, early-stop patience 6 |
| Model selection | Lowest internal development validation loss |
| Global evaluation | 345 validation windows; CCC, PCC, RMSE, MAE, MSE; horizon-wise metrics |
| Held-out official partition | Not accessed |

**Supervision limitation:** OMG supplies utterance-level affect annotations, reconstructed/mapped into the 2 Hz window targets. These targets should not be described as independently measured 2 Hz ground-truth emotions. Overlapping windows and horizons are correlated. Recognition evaluation uses 345 window-level targets per dimension; pooled forecasting evaluation uses 345 × 10 = 3,450 window–horizon values per dimension. The results are *global window-micro* metrics, not source-macro or utterance-deduplicated metrics.

**Feature provenance:** Feature extraction was performed offline on the Windows laptop and the cached `.npz` features were transferred to HPC; 84 sequences were present and feature-cache integrity checks passed. The tracked implementation includes `models/encoders/pretrained/affectnet_resnet18_extractor.py`, `wav2vec2_extractor.py`, and `minilm_extractor.py`. The video checkpoint was configured as `D:/Datasets/pretrained_weights/affecnet7_epoch6_acc0.6569.pth`, the audio model as `facebook/wav2vec2-base-960h` and text model as `sentence-transformers/all-MiniLM-L6-v2`. The reported wav2vec2 loading warning that some parameters were newly initialized requires resolution before asserting full pretrained-audio provenance. The HPC training ran **on cached embeddings**, not on transferred raw media or the original feature-extractor weights.

## 3. Completed GPU training

| Model | Best epoch | Epochs run | Best development val loss | Last training loss | Final status |
|---|---:|---:|---:|---:|---|
| B1 — classical attention | 4 | 10 | 4.133167 | 0.374372 | Completed; early stopped |
| **B2 — concatenation** | **3** | **9** | **4.064040** | **0.383904** | Completed; early stopped |
| B3 — PQC fusion | 10 | 16 | 4.112702 | 0.792414 | Completed; early stopped |
| QSAL — quantum attention | 2 | 8 | 4.095874 | 1.187876 | Completed; early stopped |

All models reduced training loss substantially while validation loss plateaued or increased after the best epoch. This is evidence of a substantial training–validation generalization gap, **not** proof of a specific cause (e.g., dataset shift, noisy labels or model architecture).

**Checkpoint directory:** `/hpc/faststorage/chandrayan/thesis_omg_phase2/runs/{b1,b2,b3,qsal}_gpu_dev_v1/`. Each contains `best.pt`, `last.pt`, `history.json`, `summary.json`. All subsequent reported evaluations used the respective `best.pt`.

**Checkpoint run timing from submitted logs:** B1 23:52:44–23:55:47 (~183 s), B3 23:52:44–23:59:16 (~392 s), QSAL 23:55:50–00:00:38 (~288 s); the earlier B2 experiment took approximately 157 s. These observed durations include startup, metrics, checkpointing and full training/validation, and are not directly comparable hardware-controlled architectural timings.

**Reproducibility caveat:** The three newer jobs recorded the *submission-time* environment Git hash `e9c31cf` even though the newly generated files were committed afterward. The scripts and configurations were subsequently pushed at `09e7f02`; verify and record the precise job-time working-tree state when claiming commit-pinned reproducibility. Exact config SHA256 values are in each `summary.json`.

## 4. Actual OMG training-speed benchmark

Real cached-data forward, multitask loss, backward and AdamW optimizer steps were measured separately from real validation passes. The projections scale median step time over 190 training and 44 validation batches. They **exclude initialization, evaluation metrics, checkpoint I/O, scheduler and queue time**; 20-epoch values are computational projections, not measured 20-epoch jobs.

| Model | Benchmark GPU | Median train batch | Median validation batch | Projected core time / epoch | Projected core time / 20 epochs |
|---|---|---:|---:|---:|---:|
| B1 | A100 PCIe 40 GB | 35.3 ms | 16.7 ms | 7.44 s | 2m 29s |
| B2 | A100 PCIe 40 GB | 32.6 ms | 17.0 ms | 6.93 s | 2m 19s |
| B3 | RTX A6000 | 62.1 ms | 27.8 ms | 13.02 s | 4m 20s |
| QSAL | RTX A6000 | 124.5 ms | 57.5 ms | 26.18 s | 8m 44s |

B3 and QSAL were configured with **4 qubits**, **circuit depth 3**, `default.qubit`, `diff_method: backprop` and analytic shots (`null`). QSAL used 4 attention heads and fusion width 256. These timings are **not a controlled same-GPU comparison** between classical and quantum models. Their CASE Phase 1 runtime optimizations are described separately in `B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md`; do not present CASE acceleration factors as measured OMG speedups.

## 5. Global development-validation recognition results

Each value comes from one completed evaluation of a model-selected best checkpoint on all 345 internal validation windows.

| Model | Valence CCC | Valence PCC | Valence RMSE | Valence MAE | Arousal CCC | Arousal PCC | Arousal RMSE | Arousal MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.1405 | 0.1431 | **0.3893** | 0.3262 | -0.1253 | -0.1541 | 0.2774 | 0.2205 |
| **B2** | **0.1980** | **0.2008** | 0.3900 | 0.3209 | **0.0972** | **0.0986** | **0.2506** | **0.2169** |
| B3 | 0.1442 | 0.1473 | 0.4207 | 0.3531 | -0.1367 | -0.1502 | 0.3370 | 0.2996 |
| QSAL | 0.1197 | 0.1600 | 0.3998 | **0.3169** | -0.0745 | -0.0767 | 0.2722 | 0.2171 |

## 6. Global development-validation forecasting results

Pooled over all 10 future horizons: 3,450 overlapping window–horizon prediction–target pairs per affect dimension.

| Model | Valence CCC | Valence PCC | Valence RMSE | Valence MAE | Arousal CCC | Arousal PCC | Arousal RMSE | Arousal MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.1259 | 0.1264 | 0.4373 | 0.3588 | -0.2284 | -0.2833 | 0.2979 | 0.2418 |
| **B2** | **0.2107** | **0.2215** | 0.4084 | 0.3319 | **-0.0223** | **-0.0259** | 0.3000 | 0.2648 |
| B3 | 0.1520 | 0.1584 | 0.4308 | 0.3544 | -0.2228 | -0.2383 | 0.3265 | 0.2863 |
| QSAL | 0.0825 | 0.1102 | **0.4005** | **0.3244** | -0.1893 | -0.1930 | **0.2871** | **0.2355** |

**Interpretation:** B2 has the best pooled CCC; QSAL has the smallest pooled forecasting RMSE/MAE. The methods do **not** have a consistent ranking across metrics. Forecast arousal concordance is negative for every model at the pooled level.

## 7. Training-mean baseline (strong failure signal)

The trivial reference predicts a constant valence or arousal equal to the *training partition's* mean target, separately for recognition and forecasting. It does not fit on validation labels and does not use any input modalities. All model-versus-baseline RMSE differences are **negative** when expressed as baseline RMSE minus model RMSE: all four models have larger errors.

| Task | Affect | Training-mean RMSE | B1 RMSE | B2 RMSE | B3 RMSE | QSAL RMSE |
|---|---|---:|---:|---:|---:|---:|
| Recognition | Valence | **0.3116** | 0.3893 | 0.3900 | 0.4207 | 0.3998 |
| Recognition | Arousal | **0.1750** | 0.2774 | 0.2506 | 0.3370 | 0.2722 |
| Forecasting | Valence | **0.3202** | 0.4373 | 0.4084 | 0.4308 | 0.4005 |
| Forecasting | Arousal | **0.1715** | 0.2979 | 0.3000 | 0.3265 | 0.2871 |

The same direction holds for MAE in the recorded baseline comparison. A constant predictor has zero or near-zero CCC by construction; some models' positive valence CCC indicates limited tracking information, but they still fail the error-based baseline. This is an experimental finding, not a bug that should be concealed.

## 8. Forecast-horizon CCC: 0.5–5.0 seconds

Horizon-wise CCC values from the validation CSV outputs. Each horizon has 345 overlapping validation-window predictions. Values below zero indicate negative concordance.

### Valence forecasting CCC

| Horizon | B1 | B2 | B3 | QSAL |
|---:|---:|---:|---:|---:|
| 0.5 s | 0.1396 | 0.2004 | 0.1779 | 0.1178 |
| 1.0 s | 0.1379 | 0.2046 | 0.1740 | 0.1143 |
| 1.5 s | 0.1372 | 0.2088 | 0.1684 | 0.1103 |
| 2.0 s | 0.1374 | 0.2125 | 0.1593 | 0.1029 |
| 2.5 s | 0.1380 | 0.2154 | 0.1471 | 0.0943 |
| 3.0 s | 0.1324 | 0.2145 | 0.1366 | 0.0832 |
| 3.5 s | 0.1258 | 0.2141 | 0.1356 | 0.0698 |
| 4.0 s | 0.1145 | 0.2126 | 0.1401 | 0.0567 |
| 4.5 s | 0.1041 | 0.2117 | 0.1418 | 0.0451 |
| 5.0 s | 0.0946 | 0.2114 | 0.1416 | 0.0359 |

### Arousal forecasting CCC

| Horizon | B1 | B2 | B3 | QSAL |
|---:|---:|---:|---:|---:|
| 0.5 s | -0.1520 | 0.0644 | -0.1609 | -0.0783 |
| 1.0 s | -0.1695 | 0.0447 | -0.1771 | -0.0981 |
| 1.5 s | -0.1862 | 0.0248 | -0.1920 | -0.1197 |
| 2.0 s | -0.2023 | 0.0042 | -0.2042 | -0.1464 |
| 2.5 s | -0.2186 | -0.0165 | -0.2147 | -0.1737 |
| 3.0 s | -0.2402 | -0.0389 | -0.2313 | -0.2065 |
| 3.5 s | -0.2576 | -0.0562 | -0.2442 | -0.2332 |
| 4.0 s | -0.2724 | -0.0700 | -0.2562 | -0.2575 |
| 4.5 s | -0.2867 | -0.0835 | -0.2677 | -0.2799 |
| 5.0 s | -0.2997 | -0.0957 | -0.2796 | -0.2997 |

**Trend:** Valence CCC is limited but B2 remains relatively stable; B1, B3 and QSAL generally deteriorate at longer horizons. All methods' arousal CCC deteriorates across the horizon. B2 arousal turns negative after approximately 2 seconds. Raw horizon-wise RMSE/MAE/PCC are preserved separately in the machine-readable CSVs.

## 9. Interpretation, threats to validity, and research decisions

1. **Technical viability is established:** All four end-to-end trainable wrappers executed full development GPU training with 100% optimizer parameter coverage in the benchmark/training logs, early stopping and saved model checkpoints.
2. **Generalization remains inadequate:** Across tasks/dimensions, validation scores are weak, many arousal CCCs are negative, and the simple training-mean reference has lower RMSE/MAE than every trained model.
3. **No demonstrated quantum advantage:** On this specific protocol and single seed, B3 and QSAL did not consistently outperform classical alternatives. The training speed data also use different GPU hardware for classical versus quantum benchmarks.
4. **No final leaderboard or test result:** Development validation was used for model selection and for these diagnostics. Official held-out test evaluation remains sealed; do not report the same validation split as an untouched independent test.
5. **Overlapping-window dependence:** Per-window and window–horizon metrics cannot be treated as independent observations. Source-macro and non-overlapping/utterance-aware analysis, with uncertainty estimates, are necessary for stronger statistical conclusions.
6. **Sparse reconstructed supervision:** Native OMG utterance labels mapped onto a temporal grid have different evidential meaning from high-rate continuous annotation. Boundary effects may dominate longer forecasts.
7. **Feature provenance limitation:** wav2vec2 partial initialization warning and exact extraction-run/commit provenance require documentation; feature-cache checksum agreement proves successful transfer, not pretrained-weight fidelity.
8. **Single random seed:** Results are from seed 2026 only. Multi-seed experiments would be required to estimate variance before significance claims.
9. **Suggested targeted follow-up:** Analyze train-versus-validation label distributions, per-source performance, prediction bias/variance, horizon and utterance-boundary effects; assess audio-weight provenance; consider controlled calibration and simpler baselines before architecture redesign or further expensive training.

## 10. Repository evidence and reproducibility ledger

**HPC worktree/branch:** `/hpc/home/chandrayan/projects/thesis-omg-phase2`, `hpc/omg-phase2`.
**Data (outside Git):** `/hpc/faststorage/chandrayan/thesis_omg_phase2/datasets/omg_native_va_windows_full_dev_candidate_v2`.
**Checkpoint directories (outside Git):** `/hpc/faststorage/chandrayan/thesis_omg_phase2/runs/{method}_gpu_dev_v1`.

| Evidence | Path / reference |
|---|---|
| Phase 2 design (earlier blueprint, not experimental report) | `phase2_omg.md` or repository equivalent |
| Model development configs | `configs/omg_{b1,b2,b3,qsal}_gpu_dev_v1.yaml` |
| B2 full training entry point | `training/train_omg_b2_full.py` |
| B1/B3/QSAL full training entry point | `training/train_omg_full.py` |
| Full-run SLURM script | `slurm/omg_three_models_gpu_dev_v1.sbatch` |
| Runtime benchmark runner | `tools/benchmark/benchmark_omg_training.py` |
| Four-method runtime reports | `reports/benchmarks/omg_{b1,b2,b3,qsal}_speed.json` |
| Checkpoint validation runner | `evaluation/evaluate_omg_checkpoints.py` |
| Validation summaries | `evaluation/summarize_omg_validation.py` |
| Mean baseline and horizon analysis | `evaluation/analyze_omg_validation.py` |
| Individual model metrics | `reports/omg_validation_v1/{b1,b2,b3,qsal}_validation.json` |
| Horizon-wise data | `reports/omg_validation_v1/{b1,b2,b3,qsal}_horizons.csv` |
| Four-model summary table | `reports/omg_validation_v1/four_model_comparison.csv` |
| Mean-baseline metrics | `reports/omg_validation_v1/mean_baseline_analysis.json`, `model_vs_mean_baseline.csv` |
| Training/benchmark code commit | `09e7f02` |
| Evaluation results/analysis code commit | `49aa997` |
| Prior B2 training code commit | `e9c31cf` |

**Recorded experiment jobs:** B2 full GPU training job **12198**; four-method speed benchmark batch **12207** and successful quantum rerun **12211**; B1/B3/QSAL full training array **12213**; checkpoint validation array **12263**. Individual child jobs are recorded in the corresponding `.out` logs. The recorded `slurm_job_id` on some array tasks differs from the array parent id as expected under the HPC scheduler.

## 11. Completion status (5 December 2026)

| Work item | Status |
|---|---|
| OMG development dataset preparation and feature cache | Complete for current cached protocol |
| Four-model optimization-throughput benchmark | Complete |
| Four-model GPU development training and best-checkpoint preservation | Complete |
| Global window-level recognition and forecasting validation | Complete |
| Ten-horizon forecast CCC/MAE/RMSE analysis | Complete (CSV evidence) |
| Training-mean statistical baseline | Complete |
| Feature-extractor pretrained checkpoint provenance | Partly unresolved (audio warning) |
| Source-macro, utterance-boundary, non-overlapping assessments | Not completed |
| Multi-seed statistical evaluation | Not completed |
| Final untouched held-out evaluation | Not completed |

**Thesis-safe conclusion:** On the currently available, source-disjoint OMG development split, the four methods were trainable and evaluable using frozen multimodal embeddings; B2 attained the highest global CCC and lowest selection loss, and QSAL the smallest forecast RMSE, but none improved on the simple training-mean RMSE baseline. These findings are exploratory development evidence and do not substantiate a quantum forecasting advantage.
