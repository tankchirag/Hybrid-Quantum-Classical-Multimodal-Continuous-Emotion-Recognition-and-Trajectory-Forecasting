# CASE Phase 1 / B2: Scientific data and generalization audit

**Audit date:** 25 November 2026  
**Scope:** CASE physiological dataset, subject-independent recognition and 10-second forecasting on the B2 concatenation-fusion baseline  
**Status:** Retrospective consolidation of **actual supplied HPC results**; no training was executed to create this document.  
**Main thesis question:** Can a model trained on physiological recordings from participants 1–20 accurately predict valence/arousal of participants 21–25 who were exposed to the same eight stimulus videos?

## 1. Reproducibility and provenance

- Current repository branch reported by HPC: `research/b2-generalisation`.
- Processed dataset: `datasets/case_processed`; split manifests: `datasets/case_processed/manifests/{train,validation,test}_manifest.csv`.
- Input modalities: ECG, BVP, GSR, RSP, SKT and three EMG channels; at 2 Hz, 120 input time steps (60 s), 20 target steps (10 s).
- Existing **stable** 4-layer B2 model: `runs/case_b2_fixed_mse_stability/20261122_224553_104391/best.pt` (checkpoint epoch 2).
- Existing stable per-subject inference evaluation, HPC SLURM job **9114**: `runs/case_b2_fixed_mse_stability/20261122_224553_104391/subject_generalization_full.json`; console log `b2_subject_eval_9114.log`.
- Existing dropout 0.30 ablation, HPC SLURM job **9115**: `runs/case_b2_dropout030/20261125_212223_866892/` containing `best.pt`, `metrics.csv`, `history.json` and `history_final.json` if emitted by the trainer. The transcript confirms `metrics.csv` and `history.json` and the completed run; inspect the directory for other files.
- Relevant evaluator: `tools/diagnostics/evaluate_case_b2_subject_generalization.py` (previously created and used on HPC). Preserve alongside the accompanying `.sbatch` file.
- **Temporary shell snippets were not saved as persistent Python scripts.** `audit_case_split_and_labels.py` in this package is a new, reusable implementation for regenerating the descriptive audit. Its results must be generated again on HPC and compared with the reported snapshot below.

## 2. Data split and integrity

| Split | Subject IDs | Subjects | Videos per subject | NPZ files | Overlapping windows |
|---|---|---:|---:|---:|---:|
| Training | 1–20 | 20 | 8 | 160 | 28,560 |
| Validation | 21–25 | 5 | 8 | 40 | 7,140 |
| Test (sealed) | 26–30 | 5 | 8 per manifest | 40 | **Not evaluated** |

This is **66.7% / 16.7% / 16.7% of the 30 participants**, with disjoint subject and manifest-file IDs. No model-selection experiments should inspect subject 26–30 responses.

**Verified:** all 160 training and 40 validation exports have dimensions `X: [N,120,8]`, `label_history: [N,120,2]`, `y: [N,20,2]`; adjacent windows satisfy all four overlap/alignment checks. The current `TemporalContract` separates inputs `[start:start+120]` from future annotations `[start+120:start+140]` and selects the final historical annotation for recognition.

**Meaning:** internal exported-window alignment passes, but this alone cannot establish correct alignment to the original raw recordings or temporal causality of preprocessing. Full-subject normalization before segmenting can use information that is not available in real time; direct 2 Hz interpolation of high-frequency signals lacks anti-alias filtering. Retain these as explicit validity limitations until separately resolved.

## 3. Video overlap: measured, not assumed

**All 25 inspected training and validation participants have the exact same eight video IDs and names.** Unique video sets: **1**.

| Stimulus category | Video IDs | Train subjects exposed | Validation subjects exposed |
|---|---|---:|---:|
| Amusing | 1, 2 | 20 | 5 |
| Boring | 3, 4 | 20 | 5 |
| Relaxed | 5, 6 | 20 | 5 |
| Scary | 7, 8 | 20 | 5 |

This is a **subject-independent, seen-stimulus** evaluation, not a novel-video evaluation. Stimulus order per subject was not tested by the video set check. Since participants can experience different emotions under the same stimulus, shared videos do not imply identical label trajectories.

## 4. Valence/arousal distributions by stimulus

Values are normalized according to the processed CASE labels. Means and standard deviations reconstruct unique recorded label timestamps from the overlapping arrays (rather than treating duplicated windows as independent observations).

| Video | Train V mean | Train V SD | Val V mean | Val V SD | Train A mean | Train A SD | Val A mean | Val A SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| amusing-1 | .321 | .295 | .229 | .357 | .120 | .188 | .085 | .102 |
| amusing-2 | .321 | .290 | .222 | .262 | .049 | .181 | .068 | .144 |
| boring-1 | .010 | .195 | −.137 | .143 | −.216 | .289 | −.287 | .221 |
| boring-2 | .083 | .178 | −.037 | .129 | −.194 | .209 | −.341 | .270 |
| relaxed-1 | .224 | .292 | .126 | .289 | −.189 | .276 | −.257 | .213 |
| relaxed-2 | .136 | .192 | .231 | .269 | −.019 | .122 | −.036 | .223 |
| scary-1 | −.386 | .377 | −.311 | .349 | .501 | .340 | .414 | .287 |
| scary-2 | −.241 | .344 | −.170 | .246 | .391 | .297 | .323 | .237 |

A concrete label shift occurs, e.g. `boring-1` average valence changes from +0.010 (train) to −0.137 (validation). This is descriptive evidence of different observed emotional-response distributions, **not proof that this shift causes the model errors**. For some videos, validation means are closer or further from zero, and stimulus labels do not dictate personal emotion.

## 5. Participant-level affect-label distributions

| Split | Subject | Valence mean | Valence SD | Arousal mean | Arousal SD |
|---|---:|---:|---:|---:|---:|
| train | 1 | .072 | .581 | .240 | .380 |
| train | 2 | −.043 | .336 | .084 | .374 |
| train | 3 | .061 | .415 | .150 | .460 |
| train | 4 | −.059 | .452 | .178 | .351 |
| train | 5 | .001 | .477 | −.013 | .532 |
| train | 6 | .052 | .340 | .003 | .266 |
| train | 7 | .063 | .214 | .088 | .285 |
| train | 8 | .138 | .572 | .089 | .540 |
| train | 9 | .045 | .298 | −.077 | .255 |
| train | 10 | .082 | .301 | .046 | .346 |
| train | 11 | .041 | .157 | −.055 | .289 |
| train | 12 | .107 | .319 | .103 | .298 |
| train | 13 | .097 | .414 | .071 | .261 |
| train | 14 | .101 | .169 | .062 | .290 |
| train | 15 | .090 | .309 | .115 | .299 |
| train | 16 | .082 | .496 | .068 | .371 |
| train | 17 | −.030 | .218 | .011 | .302 |
| train | 18 | .244 | .188 | .072 | .168 |
| train | 19 | −.044 | .500 | .165 | .317 |
| train | 20 | .018 | .301 | .156 | .353 |
| validation | 21 | −.012 | **.068** | −.003 | .334 |
| validation | 22 | .076 | .516 | .136 | .275 |
| validation | 23 | .018 | .319 | −.048 | .319 |
| validation | 24 | .042 | .302 | −.016 | .325 |
| validation | 25 | −.026 | .343 | .026 | .418 |

**Important finding:** subject 21 has very little valence variation across the inspected segments (SD 0.068), versus training-subject valence SDs between approximately 0.157 and 0.581. CCC for a low-variance subject can be low even when absolute numerical error is relatively smaller. Nevertheless, subject 21 has a systematic valence prediction bias, so low CCC should not be dismissed as merely a numerical artifact.

## 6. Stable B2: inference-mode generalization gap

For the saved four-layer checkpoint at epoch 2, both splits were evaluated with `model.eval()` using the same four-term combined MSE. This is directly comparable across splits as an aggregate objective (though many windows overlap).

| Metric | Train (20 subjects) | Validation (5 unseen subjects) |
|---|---:|---:|
| Combined MSE, sum of four tasks | **0.051453** | **0.499872** |
| Recognition valence CCC | .9700 | .6103 |
| Recognition arousal CCC | .9643 | .5910 |
| Forecast valence CCC | .9691 | .6003 |
| Forecast arousal CCC | .9588 | .5649 |
| Forecast valence RMSE | .1128 | .3636 |
| Forecast arousal RMSE | .1192 | .3580 |

**Validation/train MSE ratio = 9.715**. The gap is **confirmed** under identical inference-mode evaluation. It demonstrates strong in-sample fitting and substantially weaker transfer to unseen participants; it does not identify the cause by itself.

### Validation participant-level forecasting (CCC, RMSE)

| Subject | Valence CCC | Valence RMSE | Arousal CCC | Arousal RMSE |
|---|---:|---:|---:|---:|
| 21 | −.0209 | .2152 | .3044 | .3791 |
| 22 | .7962 | .3720 | .5147 | .3708 |
| 23 | .3097 | .4958 | .6310 | .3556 |
| 24 | .6704 | .3124 | .6514 | .3285 |
| 25 | .5528 | .3645 | .6051 | .3540 |

Subject 21 is weak for valence concordance; subject 23 has high valence RMSE. Participant performance varies substantially. Do not infer one participant is globally easiest or hardest from CCC alone.

### Forecast trajectory flatlining

On validation, forecast-change relative to the first forecast step has:

| Quantity | Valence | Arousal |
|---|---:|---:|
| True future-change SD | .09164 | .06962 |
| Predicted future-change SD | **.00260** | **.00206** |
| Future-change CCC | .00116 | .00162 |
| B2 forecast RMSE | .36358 | .35800 |
| Model-recognition-hold RMSE | .36724 | **.34007** |

The decoder predicts nearly flat sequences over each 10-second window. Its valence RMSE only marginally improves over holding its **own recognition output** fixed, and its arousal RMSE is worse. The model's own recognition hold is an input-matched reference; a hold using the *true* last observed VA is **not** input matched when B2 receives no ground-truth VA history.

## 7. Dropout-0.30 ablation: HPC job 9115

**Training run:** `runs/case_b2_dropout030/20261125_212223_866892/`  
**Three epochs completed; checkpoint criterion:** lowest full-validation combined MSE, at epoch 2.

| Epoch | Train loss (train mode) | Validation combined MSE (eval mode) |
|---|---:|---:|
| 1 | .33651 | .63354 |
| 2 | .13964 | **.52598** |
| 3 | .07796 | .53653 |

At epoch 2, forecasting valence CCC=.5880, arousal CCC=.6115; corresponding RMSE=.3760 and .3529. Relative to the stable model (dropout .15; validation combined MSE=.49987), higher dropout improves arousal CCC but worsens total validation MSE and valence outcomes. **Do not declare dropout .30 successful** from this run. Repeated seeds would be required for a robust conclusion.

**Implementation reproducibility note:** the new script was created via string replacement adding `cfg['model']['dropout'] = 0.30`. Check the effective model configuration/instantiated submodules before claiming this modified every intended dropout layer. The SLURM launcher retained a `py_compile` of the old source and non-distinct job-name/log filename; improve these details before future reuse, without changing the completed run.

## 8. Recommended thesis framing and next analyses

1. State the present protocol precisely: **same eight stimulus videos, disjoint participants, 20/5/5 split; no novel-video claim**.
2. Use subject-level performance and uncertainty rather than statistical tests that count 28,560 highly overlapping windows as independent participants.
3. Check whether validation-subject label means/SD, signal distributions, trial order and physiological preprocessing explain some of the observed transfer gap. Do not force validation labels to match training means.
4. For a stronger protocol, consider participant-grouped cross-validation **inside subjects 1–25**. Keep subjects 26–30 sealed for final testing.
5. Distinguish the **cross-subject generalization failure** from the independent **future-trajectory flatlining failure**. Optimize neither by changing the target definition or reading future labels at inference.
6. For fair B1/B2/B3/QSAL comparisons, freeze preprocessing, grouped split protocol, metrics, search budget and seeds. Preserve original baseline runs for ablations.

### Explicit unresolved limitations

- Full-subject Z-score normalization is retrospective; online causal forecasting requires a separate normalizer protocol or carefully limited claims.
- Physiological waveforms were harmonized to 2 Hz through interpolation. This is not anti-aliased downsampling and may remove or distort high-frequency ECG/BVP/EMG content.
- CASE label-resampling documentation references smoothing, while harmonizer code uses interpolation; establish actual dataset-generation provenance before regenerated datasets are compared.
- Cross-subject physiological correlations with affect and the causes of the generalization gap remain hypotheses, not verified causal results.
- No results for participants 26–30 should be used during development.

---

**How to reproduce the data tables:** copy `audit_case_split_and_labels.py` to `tools/diagnostics/`, execute it from repository root, and retain its generated JSON and Markdown together with the checkpoint evaluation JSON, original YAML/config_used.json, Git commit and SLURM logs. The snapshot above is drawn from the supplied HPC outputs; the regenerated report should be checked for agreement.
