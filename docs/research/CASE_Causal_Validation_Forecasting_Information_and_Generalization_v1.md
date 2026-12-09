# CASE causal validation, forecasting information and subject generalization

6 December 2026 · Technische Hochschule Ingolstadt · Fold 1 development study · causal implementation base `2f8827ce6103befd44c56886b970c76448ec79cc`

## 1. Executive summary

I verified historical CASE scalar inputs, waveform timing indices and VA target equality on 28,400 training and 7,100 validation windows. I fitted CPU ridge baselines on participants 6–25, evaluated them on participants 1–5, and replayed the two historical B2 checkpoints on a prespecified 240-window validation subset. The best low-cost explanation of historical **levels** was stimulus identity and elapsed phase. The physiology probes captured some level information, with little incremental future-change skill. Replayed waveform B2 had a lower pooled forecast level MSE than scalar B2 for both channels, while its within-future displacement skill was effectively zero. The prospective source audit found no verified DAQ recording/clock and acquisition boundary package in the inspected locations. A real causal export, retained-window analysis and four-arm training on real inputs therefore remain gated.

## 2. Research questions and evidence tiers

For **RQ2**, the evaluation measures whether training-participant information transfers to the five different validation participants. Shared stimuli allow a video/phase prior to transfer even when physiological mapping transfers poorly. For **RQ3**, the evaluation tests the value added by varying the predicted path beyond holding its current predicted VA. This historical experiment uses real *processed* recordings and retrospectively aligned targets. Causal behavior is verified on synthetic fixtures, including an artifact-backed four-arm preflight. There is no prospective real-recording experiment in this milestone.

## 3. Historical and causal methodology

In the historical producer, pointwise calibration precedes a 1 ms physiology grid and 50 ms annotation grid. The streams join on a 500 ms grid, whole-participant moments are applied to scalar channels, and video windows are indexed afterward. V2 frames take `[t−499,t]` at 1 ms while using the same subject-level 2 Hz moments. Because those moments use the participant's entire record and interpolation can straddle the cutoff, both legacy inputs have an offline information set. The earlier intervention with a synthetic post-cutoff change established this data dependency.

The prospective producer in `datasets/preprocessing/case_causal.py` selects the latest available same-video source sample at each grid point, with a 10 ms age limit and a verified boundary clock prerequisite. Its frozen 2 Hz moments are computed on training subjects. The V1 prospective scalar is the endpoint of the V2 frame. The optional prefix mode has an explicit fixed-scaler cold start. This study did not change those algorithms or any model architecture.

## 4. Cutoff and input-information contract

Let `t` denote the last observed 2 Hz endpoint and `j=1,...,20`. VA recognition estimates `y(t)`; the forecast estimates `y(t+0.5j seconds)`. An input feature uses only the 120 history frames. Under the retrospective source contract some historical feature values still depend indirectly on later raw physiology. All ridge predictors in this work exclude VA from their design matrices. The true-current VA appears only in supervision, scoring and the oracle. The video-phase control uses video identity and elapsed time since the first *derived* frame, with no full-video length or future outcome as a feature. It is an explicit shortcut diagnostic whose legal availability would require a known stimulus and timer at deployment.

## 5. Real acquisition findings and blocker

The historical launchers reference the HPC `thesis_case_v2/dataset` transfer and the original CASE-V1 Fold 1 sample manifests. The waveform manifest includes source workstation paths. Export reports describe 1 kHz arrays and 2 Hz endpoint alignment and record whether reused targets matched at export. In the actual sampled archive format, a nominal 500 ms derived grid, frame index offset and subject/video IDs are present. Those fields certify historical indexing, not the original DAQ support, acquisition delay or video onset/offset validity. The raw loader expects seconds and converts to milliseconds. This expectation was read from the calibration source and remains unverified against the missing raw recordings.

The inventory checked only the expected filenames for development IDs in the transfer's `data/raw` candidate, the project’s data raw candidate and the HPC datasets location. It found zero matching DAQ paths in those locations. It found neither a supplied trusted acquisition interval manifest nor a documented mapping from verified video boundary events to the original DAQ clock. The exact unmet requirements are in `acquisition_boundary_audit.json`. No retrospective boundary substitute was created. No raw recording was opened.

## 6. Coverage and matched historical identity

| Split | People | Subject/video pairs | Historical common keys |
|---|---:|---:|---:|
| Train | 20 | 160 | 28,400 |
| Validation | 5 | 40 | 7,100 |
| Validation replay subset | 5 | 40 | 240 |

Every included historical sequence passed the 500 ms derived-grid check, stored identity check, and expected V1–V2 timeline length relationship. V1 and linked V2 target arrays were checked for equality. The primary all-window analysis starts at V1 index 1, corresponding to frame index 0. For the replay, six evenly spaced starts per person/video were chosen before inference. It is a bounded cross-check, with different empirical label moments from the full split. Historical preflight retains 100% of those historical matched keys. This says nothing about causal retention. No support-age distribution, missing-channel exclusion count or empirical threshold comparison can be claimed before DAQ acquisition support is verified.

## 7. Normalization, resampling and observed shift

The historical scalar group means and SDs in `historical_modality_distribution.csv` describe the actual overlapping input histories after offline preprocessing. They are descriptive signals of model-input heterogeneity and cannot diagnose acquisition quality. For an authorized real-data measurement, compare fixed held-out window keys after factorially changing normalization scope and resampling rule. Measure masks, support age, per-channel paired MAE/RMSE and SD change and attribute lost windows separately. The earlier synthetic ECG counterfactual demonstrated a historical change of 0.518718 normalized units when only a later video changed. Neither it nor the current historical comparisons estimate real normalization bias or performance improvement.

## 8. Baselines and information privileges

| Method | Fit and inference contract |
|---|---|
| Global and horizon-wise means | Fit only training targets, then broadcast the frozen constant or horizon vector. |
| Physiology endpoint ridge | Eight scalar channels, each summarized by endpoint, trailing 10 s mean/SD, slope across the same samples, and one full-history mean. Standardize train features only, fit ridge with fixed penalty 100 and an unpenalized intercept. The same probe can consume prospective fixed-scaler artifacts when available. |
| Ridge direct level and change | Identical design and penalty for the primary comparison. The change head predicts the training target `y(t+j)-y(t)`, then adds the independent ridge recognition output. Under the shared linear smoother this equals fitting levels directly by linearity, as the numerical results show. It is one fitted predictor seen through two target decompositions. |
| Blocked alignment diagnostic | Fit change ridge on training features rotated within subject/video using fixed large offsets and seed 42. Rotation preserves video membership and much of the serial structure. It is a negative alignment control, not a significance test. |
| Video phase and combined probe | Video indicators interacted with elapsed time and its square. The combined probe adds the physiology feature block and uses the same fixed ridge penalty. |
| Recognition hold and zero change | Predict `ŷ(t)` from permitted features and repeat it for all horizons. Its displacement is zero under either anchor. |
| True current oracle | Repeat the actual `y(t)`. This labels an unavailable information regime for physiology-only inference. It has no recognition score and cannot substitute for a deployable baseline. |

## 9. Level estimates versus future changes

- Level MSE is the mean squared error over the declared evaluation axis. RMSE is its square root. Lin CCC uses population moments through the existing `evaluation/case_trajectory_metrics.py`; degenerate correlations are undefined. Variance ratio is `Var(ŷ)/Var(y)` where target variance is nonzero.
- Adjacent change uses consecutive future steps. First-future displacement uses `ŷ_j−ŷ_1` against `y_j−y_1` for `j≥2`. True `y_1` serves only as an evaluation anchor. Current-anchor displacement compares `ŷ_j−ŷ(t)` with `y_j−y(t)`. The recognition score reports the anchor error separately.
- Change skill is `1 − MSE(change)/mean(true_change²)` on matched keys. A zero denominator yields an undefined skill. Level lift is expressed as model forecast MSE minus MSE of the same model's recognition hold. Negative values favor the varying forecast.
- Reporting gives pooled scores, per-person rows with anonymous aliases, and equal-weight macro scores over defined within-person metrics. Participant-resampled intervals use contrasts of group MSE with model fits held fixed. No inference treats overlapping windows as independent.

| Full development validation | Recognition MSE V / A | Forecast MSE V / A | Current-anchor change skill V / A |
|---|---:|---:|---:|
| Training global mean | 0.29450 / 0.24832 | 0.30061 / 0.25229 | −0.0007 / +0.0003 |
| Physiology ridge hold | 0.21931 / 0.15525 | 0.22398 / 0.16008 | 0 / 0 |
| Physiology ridge changes | 0.21931 / 0.15525 | 0.22430 / 0.15872 | −0.0327 / +0.0044 |
| Blocked rotation change control | 0.21931 / 0.15525 | 0.22334 / 0.16014 | −0.0224 / −0.0332 |
| Video/phase only | 0.11419 / 0.09189 | 0.11323 / 0.09077 | +0.0272 / +0.0103 |
| True current oracle | — | 0.00537 / 0.01082 | — |

The horizon-specific mean did not materially improve forecast MSE. The small arousal lift is observational. The physiology change probe improved current-anchor arousal displacement in only one of five validation groups versus zero change; the bootstrap interval for its macro MSE difference straddles zero. Valence change error exceeds zero change and the rotated control globally. There is no strong evidence from this probe of physiology-driven trajectory variation beyond the baselines. This hypothesis remains open for other features and causal inputs.

## 10. Horizon-wise results

| Seconds from cutoff | Physiology ridge forecast MSE V / A | Physiology ridge first-future skill V / A | Video/phase first-future skill V / A |
|---|---:|---:|---:|
| 0.5 | 0.21979 / 0.15521 | — | — |
| 2 | 0.22120 / 0.15556 | −0.0061 / −0.0066 | +0.0058 / +0.0022 |
| 5 | 0.22404 / 0.15843 | −0.0274 / −0.0017 | +0.0179 / +0.0075 |
| 10 | 0.22891 / 0.16298 | −0.0536 / +0.0070 | +0.0370 / +0.0152 |

At 10 s the physiology ridge predicts approximately 5.8% and 3.5% of the target first-future displacement variance for valence and arousal. Adding physiology to phase did not reliably lower group errors. Data for all steps and both anchor conventions are in the horizon CSVs.

![Aggregate horizon diagnostics](../../reports/case_causal_information_v1/generalization/aggregate_horizon_diagnostics.svg)

## 11. Subject generalization

For physiology ridge recognition, pooled versus macro CCC is 0.4034 versus 0.4417 for valence and 0.5466 versus 0.5059 for arousal. Worst-group MSE is 0.4594 versus pooled 0.2193 for valence, and 0.1713 versus 0.1553 for arousal. Video/phase recognition improves pooled CCC to 0.6960 and 0.7382 on the same people. Adding physiology to the common phase design raises macro recognition MSE by 0.03087 for valence and 0.00161 for arousal. Only one person per channel improves. These comparisons show large participant heterogeneity in residual error and favor including a shared-stimulus control.

In the frozen B2 subset, waveform versus scalar lower recognition and forecast MSE occurs for three of five groups per channel. A paired participant-bootstrap interval for the valence level forecast MSE change `V2−V1` is approximately [−0.12587, +0.06649], with mean −0.03442. For arousal the mean is −0.05531 with interval [−0.14250, +0.04615]. The intervals are descriptive at five groups, conditional on the fitted checkpoints and selected windows. The anonymous group statistics expose prediction/target means and variances alongside errors. Repeating the study on additional outer folds and matched seeds is needed for stable ranking.

## 12. Checkpoint replay and error interpretation

I checked checkpoint source/config/selection metadata against the saved Fold 1 training gate and evaluation SHA-256s. I deserialized only the two known local artifacts with CPU `weights_only=True`, strictly loaded parameters, verified no VA history input, and compared batch labels to the registered validation rows before forward inference. Exact window identities, forecast indexing, and matching baseline predictions were used. This is a new bounded sample and should not be compared numerically to the full 7,100-window GPU scores as if replaying that full historical evaluation.

| 240-window matched replay | Forecast MSE V / A | Own hold MSE V / A | First-future displacement skill V / A |
|---|---:|---:|---:|
| Scalar B2 | 0.22943 / 0.24379 | 0.24179 / 0.23480 | −0.00009 / +0.00029 |
| Waveform B2 | 0.19501 / 0.18848 | 0.20369 / 0.18466 | +0.00021 / +0.00010 |
| Video/phase prior | 0.10059 / 0.09677 | 0.10495 / 0.09891 | +0.04764 / −0.00547 |

Both B2 heads slightly improve valence forecast level MSE versus their own recognition holds on the subset, and both lose on arousal. The within-future shape remains almost constant. At the 10 s endpoint B2-V2 first-future displacement skill is +0.00021/+0.00007, whereas current-anchor skill is −0.62449/−0.19233. In the latter metric, a level offset between recognition and forecast can appear as predicted displacement even when the future series barely moves. The data favor separating the two metrics and modeling a tightly coupled anchor in future ablations. The results do not isolate decoder smoothing, gradient conflict, or a physiological signal ceiling.

## 13. Confirmed findings and remaining limits

1. Historical preprocessing violates a prospective cutoff, as proven earlier and still applicable to the imported artifacts.
2. Subject-disjoint splits alone do not control for shared stimulus/phase. A strong shortcut exists in this fold and should be scored explicitly.
3. Real physiological changes may have information beyond these probes. Weak displacement performance can reflect limited features, annotator latency, noise, smoothing, subject variability or a decoder trained to optimize levels. No gradient experiment is claimed.
4. Neither frozen historical checkpoint is a properly trained prospective model. Replaying a different input normalization would add covariate shift and would not substitute for retraining.
5. The automatic approval review rejected writing individual example trajectories to the external persistent experiment path. I preserved aggregate horizon curves and group summaries inside the designated worktree. Individual trajectories require a separately approved private output location and were excluded from the commit.

## 14. Matched B2 experiment

The executable matrix is `configs/experiments/case_causal_matched_b2_v1.yaml` and `training/case_causal_matched_b2.py`. Arms are historical scalar, historical waveform, causal scalar, and causal waveform. Seeds 42/43/44, AdamW, LR 0.0001, weight decay 0.0001, batch size 8, three epochs, dropout 0.15, clipping 0.5, matched deterministic key schedules, and minimum full-validation four-term VA MSE selection apply to every arm. VA history is explicitly stripped during training. The historical CPU preflight reproduced 3,620 grouped batches per epoch and parameter counts of 8,215,876 scalar and 8,123,204 waveform. The synthetic four-arm preflight verified every model/loader route, causal manifest identity, strict, common target arrays and waveform timeline, and rejection of a modified source. **Real training awaits a verified causal export and completion of the real four-arm preflight.**

After approval, preflight each seed with the same causal artifact directory and immutable input roots:

```bash
for seed in 42 43 44; do
  "$PROJECT_PYTHON" -B -m training.case_causal_matched_b2 preflight \
    --config configs/experiments/case_causal_matched_b2_v1.yaml \
    --v1-fold "$CASE_V1_FOLD" --v2-root "$CASE_V2_ROOT" \
    --causal-root "$CASE_CAUSAL_ROOT" --seed "$seed" \
    --output "$PREFLIGHT_DIR/preflight_seed_$seed.json"
done
```

The proposed job needs one GPU, four CPU cores, 40 GB RAM and a 3 h time limit per arm. The array runs 12 arms with at most two concurrent requests. The following command is for subsequent authorization and was not executed:

```bash
sbatch slurm/case_causal_matched_b2_v1.sbatch "$PWD" "$PROJECT_PYTHON" \
  "$CASE_V1_FOLD" "$CASE_V2_ROOT" "$CASE_CAUSAL_ROOT" "$PREFLIGHT_DIR" "$CASE_RUN_OUTPUT_PARENT"
```

Expected outputs are seed/arm protocol and config files, source and manifest hashes, epoch history, selected checkpoint, selected level/anchor/displacement and horizon CSVs with corresponding recognition hold and current-VA oracle. Approved runs must write to a fresh private experiment area. The primary contrast is on common retained keys, with conditional retention per participant separately reported. Historical arms deliberately retain the offline regime. Scalar versus waveform changes the encoders and cannot be attributed to waveform information alone.

## 15. Reproduction and artifact index

Use the existing project virtual environment, a new empty output directory, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""`, and the documented Fold 1 and V2 transfer roots from the legacy training/evaluation launchers. Commands in order:

```bash
"$PROJECT_PYTHON" -B -m tools.case_causal.information --v1-fold "$CASE_V1_FOLD" \
  --v2-root "$CASE_V2_ROOT" --out "$REPORT_DIR"
"$PROJECT_PYTHON" -B -m tools.case_causal.acquisition_audit --v2-root "$CASE_V2_ROOT" \
  --raw-candidate "$CASE_V2_ROOT/data/raw" --raw-candidate "$HPC_DATASETS" \
  --raw-candidate "$CASE_LEGACY_REPO/datasets/data/raw" --output "$REPORT_DIR/acquisition_boundary_audit.json"
"$PROJECT_PYTHON" -B -m tools.case_causal.replay_information --v1-fold "$CASE_V1_FOLD" \
  --v2-root "$CASE_V2_ROOT" --v1-run "$OLD_V1_RUN" --v2-run "$OLD_V2_RUN" \
  --gate "$HISTORICAL_GATE_A" --comparison "$HISTORICAL_COMPARISON" --out "$REPORT_DIR/replay"
"$PROJECT_PYTHON" -B -m tools.case_causal.generalization --v1-fold "$CASE_V1_FOLD" \
  --v2-root "$CASE_V2_ROOT" --replay-dir "$REPORT_DIR/replay" --out "$REPORT_DIR/generalization"
```

The information command creates the report directory. `OLD_V1_RUN` and `OLD_V2_RUN` refer to controlled Fold 1 runs ending in `20261204_221221_539064` and `20261204_221223_151542`. The gate is `controlled_b2/preflight_fold01_seed42_v1/preflight.json`, with comparison at `controlled_b2/evaluations/fold01_12258/comparison.json`. For historical readiness omit `--causal-root` from the matched preflight command.

All summary files are under `reports/case_causal_information_v1/`. The acquisition blocker and data provenance JSONs identify what was verifiable. The main and replay CSVs preserve absolute, horizon and dynamic scores. The generalization subdirectory contains group-bootstrap contrasts and the aggregate figure. The report directory holds no raw data, waveform tensors, checkpoints or individual predictions. The CPU suite passed 189 cases, including all 155 selected CASE-V2/OMG regressions. Eleven historical output files reproduced byte-for-byte, and the historical model preflight reproduced with updated code provenance. The exact test selection is in `cpu_tests_v1.json`.

## 16. Implications for eventual B1/B2/B3/QSAL comparisons

First verify prospective acquisition support and establish how much level and change information survives causal resampling, fixed statistics and subject holdout. Then compare fusion mechanisms with common retained identities, identical exposure to stimulus metadata, a matched classical phase and physiology reference, and model-specific recognition hold. Even an apparent B2 level advantage over another architecture may leave displacement at the zero-change floor. Quantum attribution requires separate within-topology and budget controls after establishing a learnable, prospectively valid endpoint.
