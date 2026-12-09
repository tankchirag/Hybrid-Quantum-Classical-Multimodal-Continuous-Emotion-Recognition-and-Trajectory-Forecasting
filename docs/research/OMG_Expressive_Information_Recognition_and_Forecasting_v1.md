# OMG-Emotion expressive information, recognition and forecasting

6 December 2026 · Technische Hochschule Ingolstadt · Development-only diagnostic v1 · integrated base `a3a696e17ccb831706b4e245acee4caf72c3f0d6`

## Findings

The frozen development split contains **1,517 training windows from 50 contributing sources** and **345 validation windows from 14 contributing sources**. The used source IDs are disjoint. I traced saved history tensors to their cache slices and reconstructed target ownership using the original builder's utterance-span rule. Of the 345 validation windows, **185 retain the cutoff utterance** through five seconds, **204 have constant future VA**, and only **39 remain in one utterance across the entire observation and forecast window**.

All four replayed fusion models and all tested feature probes lose to the training mean on pooled MSE for both channels and tasks. A video-only ridge shows some positive held-out valence association, but it does not beat the mean in MSE. Adding audio and text does not consistently improve the video reference. Selection among fixed ridge penalties and feature combinations using training-source-exclusive folds does not reverse the central result. The four neural models produce almost no within-future displacement skill. Their absolute level MSE reflects poor association as well as occasional large calibration errors.

## Dataset, target, and information integrity

The dataset is `omg_native_va_windows_full_dev_candidate_v2` and its linked frozen cache `omg_feature_cache_full_dev_v1`. Its target is a **retrospective utterance VA pair** assigned to each sample-end time in `(utterance_start, utterance_end]`. The builder excludes ambiguous and unlabelled sample ends and requires five valid history steps in every modality. The protocol is a source-disjoint development split derived from the original training source pool. Neither an official nor a sealed OMG test split was opened.

The diagnostic checks the window manifest digest, all window and feature shard digests, the builder input digests, partition disjointness and exact key alignment. For windows with observations, it independently verifies sample-end timestamps, history feature values and masks against the frozen source-cache slices and compares each target with the annotation of its unique owning utterance. This binds the experiment to the effective config, exact cache and annotation metadata; it does not reverify that the underlying face tracks, audio segments and transcripts correctly represent the source media. No raw media, transcripts or source IDs are published. Anonymous source-group rows report only aggregates.

Each window contains ten history tokens at 2 Hz up to the cutoff and ten future targets from +0.5 to +5.0 s. The deployed information set excludes future media, future transcripts and any VA labels. The frozen feature exporter releases whole-utterance text at its end and uses timestamp-bounded historical audio and visual observations. Future label ownership and boundaries are evaluation targets only. Masks determine which cached observations contribute to the probe. For neural replay we passed only modalities and their masks, with both history mechanisms disabled.

## What the five-second endpoint measures

| Development outcome | Train | Validation |
|---|---:|---:|
| Windows | 1,517 | 345 |
| Entire history and future within one utterance | 209 | 39 |
| Still in the cutoff utterance through +5 s | 778 | 185 |
| Constant future VA | 855 | 204 |
| Future VA constant despite crossing from the cutoff utterance | 77 | 19 |

On this validation slice, the number of windows already in a different utterance grows from **19 at +0.5 s** to **160 at +5 s**. Mean absolute cutoff displacement grows from **0.01198 / 0.00561** to **0.10366 / 0.05229** for valence/arousal. RMS displacement at +5 s is **0.18510 / 0.09258**. Adjacent future-label changes average only **0.01019 / 0.00519** in absolute magnitude. In 19 validation cases the change occurs at or before the first future grid observation, and the future series then has one label. A first-future displacement metric and a current-anchor metric therefore capture different parts of the transition. Constant labels reflect the resolution of the annotation protocol. They provide no direct evidence of stationary human emotion within an utterance.

A clipped history-only ridge classifier, trained on the indicator that any forecast step belongs to a different utterance, achieved Brier **0.35093**, versus **0.24923** for the training transition rate. The equal-source Brier was **0.35752** versus **0.24597**. The tested features do not support replacing the rate predictor for this transition endpoint.

## Baselines and scoring

The global mean and horizon-specific mean use training targets only. Ridge inputs are observed history means per modality (video 512, audio 768, text 384) and, for the temporal design, the contrast between the last and first five history positions. Mask-only features use the 30 Boolean observation flags. Masked sample values are required to be zero and are excluded from feature means by the denominator. The pooled ridge objective uses an unpenalized intercept and inverse training-source window counts as weights normalized to mean one. Centering, scaling and coefficients are fitted on training sources. The fixed ridge penalty is 100; the temporal change ridge uses 300. For forecast-change training, the target subtracts the true current VA and the predicted change is added to a separately predicted current VA at inference. The true-current hold is evaluation-only and is explicitly named oracle.

MSE and RMSE are in stored VA units and CCC uses population moments through `evaluation/case_trajectory_metrics.py`. Association error in the MSE decomposition is (2sigma_psigma_y(1-r)) for nondegenerate arrays. The other terms are squared mean bias and squared SD gap. Source-macro metrics average defined source-level results with equal weight. Undefined PCC and CCC are recorded without imputation. Change skill is (1-mathrm{MSE}_{change}/mathrm{MSE}_{zero}) on identical keys. A zero denominator yields an undefined skill. Adjacent change uses consecutive forecast steps. First-future displacement subtracts step 1 on each side and starts at step 2. Current displacement subtracts the estimated current VA on the prediction side and the actual current VA on the target side.

## Modality and fusion comparison

| Method | Recognition MSE V / A | Forecast MSE V / A |
|---|---:|---:|
| Training mean | 0.09710 / 0.03064 | 0.10255 / 0.02941 |
| Training horizon mean | 0.09710 / 0.03064 | 0.10256 / 0.02941 |
| Mask-only | 0.10904 / 0.03154 | 0.11482 / 0.03020 |
| Video | 0.12592 / 0.05382 | 0.12665 / 0.06648 |
| Audio | 0.21091 / 0.06817 | 0.19859 / 0.06536 |
| Text | 0.22342 / 0.07339 | 0.21908 / 0.07483 |
| Video + audio + text | 0.18986 / 0.04684 | 0.19792 / 0.05599 |
| Train-source-selected ridge | 0.17720 / 0.04429 | 0.17815 / 0.04922 |
| B1 | 0.15157 / 0.07696 | 0.19119 / 0.08876 |
| B2 | 0.15211 / 0.06282 | 0.16683 / 0.09002 |
| B3 | 0.17698 / 0.11354 | 0.18561 / 0.10662 |
| QSAL | 0.15987 / 0.07409 | 0.16038 / 0.08244 |
| True current oracle | — | 0.01913 / 0.00481 |

Video has positive pooled valence CCC (recognition **0.266**, forecast **0.240**) and lower valence MSE than all four neural models, while its association is insufficient to beat constant prediction. Early linear multimodal fusion improves pooled arousal MSE versus individual modalities at penalty 100. It worsens valence versus video, and it does not improve macro forecast MSE against the video-only reference in either channel. Source-bootstrap difference intervals versus video cross zero (valence approximately **[−0.0655,+0.1080]**; arousal **[−0.0184,+0.0286]**). A source-macro arousal improvement over text alone remains compatible with video/audio dominance. The three-modality probe has no consistent incremental advantage beyond the strongest unimodal comparator. Full pairwise modality combinations and temporal designs are in the CSV.

The stronger regularization check used three source-exclusive folds *within training*, fixed seed 42, designs video/audio/text/all, and penalties 30/100/300/1000. Recognition and forecasting were selected separately using source-macro MSE. Both selected all modalities at penalty 1000, the upper edge of this small grid. Refitting on all training sources improved over the corresponding penalty-100 concatenation, but still lost to mean prediction. Further shrinkage could approach the mean. This was an executed bounded model-selection experiment, not evidence that a neural retraining run would help.

## Replayed checkpoints and error diagnosis

The diagnostic used the original four development configs, training summaries and saved validation reports, loaded checkpoints with `weights_only=True` on CPU, verified epoch/config/data identities, strictly loaded the state dicts, and matched batch source/sequence/start/cutoff and labels against the verified windows. Maximum absolute MSE difference versus the saved evaluation across all channels/tasks was at most **2.33e−8**. SHA-256s of the replayed checkpoint and saved report bytes are now recorded; original training and evaluator Git revisions differ and are carried in provenance.

For B2 valence forecasting, total MSE 0.16683 includes association error approximately 0.15645. For QSAL valence forecasting, association error is smaller at 0.11640, with the remaining ~0.04398 coming from bias and SD mismatch. For B3 arousal, association error is 0.10094 of 0.10662. B2 arousal forecast has negative CCC (−0.022) while video-only is also negative (−0.055). Affine calibration can address bias and spread but cannot generally restore correct ordering. Calibration is a secondary diagnostic; any fitted calibration must use inner training-source folds and must compete against a shrink-to-mean reference.

QSAL is lowest among the four neural models on pooled forecast MSE in both channels and remains below the required mean baseline in performance. B1 has the smallest neural valence recognition MSE and B2 the smallest neural arousal recognition MSE. The metrics do not establish added information from quantum circuits: the circuits, projection/pooling structures and training choices differ and none of these are matched circuit replacements.

## Dynamics and horizon evidence

![Utterance transitions and forecast MSE over time](../../reports/omg_expressive_information_v1/transition_and_level_horizons.svg)

| After cutoff | Mean MSE V / A | Video-only MSE V / A | QSAL MSE V / A |
|---|---:|---:|---:|
| 0.5 s | 0.09796 / 0.02999 | 0.12626 / 0.05491 | 0.15044 / 0.07543 |
| 2.5 s | 0.10204 / 0.02910 | 0.12649 / 0.06085 | 0.15775 / 0.08093 |
| 5.0 s | 0.10749 / 0.02958 | 0.12918 / 0.07961 | 0.17322 / 0.09067 |

All four neural models have first-future displacement skill between about **−0.0015 and +0.0001** across channels. Their predicted displacement variance is less than **0.01%** of target variance. The temporal change probe has much more variation but has first-future skill **−0.556 / −0.644**, so amplitude alone does not provide predictive value. For QSAL, current-anchor skill is **−0.018 / −0.267** pooled. On boundary windows valence current-anchor skill is **+0.0026**, while arousal is **−0.170**. These differences are small or unfavorable and do not support dependable transition prediction. On no-boundary windows true displacement is zero by construction up to floating arithmetic, so report MSE rather than relative skill there.

## Source generalization and missingness

The three largest contributors account for **158/345 windows** and four sources contribute exactly one window each. Train-mean source-macro forecast MSE is **0.11616 / 0.03893**, higher than pooled **0.10255 / 0.02941**. QSAL source-macro MSE is **0.17728 / 0.09723**, with worst-source **0.62485 / 0.31477**. B2's corresponding macro is **0.18707 / 0.09943**. Paired source bootstrap for QSAL minus training mean has valence MSE contrast **+0.06111** with descriptive 95% interval **[−0.04122,+0.16595]**, and arousal **+0.05830 [0.01866,+0.10659]**. These are exploratory fixed-model intervals over 14 sources and do not include training, split or target uncertainty. A source ID does not guarantee a unique speaker.

In validation, 281 windows have all ten video tokens and 64 have partial video coverage. Audio is fully observed on every retained window; text is observed 98.70% of history positions. B2 valence forecast MSE is **0.21753** in crossing windows versus **0.12298** with no crossing. For full versus partial video it is **0.19294** versus **0.05218**; the mean reference also drops in the partial group from **0.11241** to **0.05923**. This evidence reflects different sources and target distributions across strata, with overlapping windows. It does not show that removing video improves a prediction. Mask-only features achieve no reliable improvement over mean prediction. Missing-mode experiments require paired within-window masking, verified semantics, and explicit handling of fully unavailable modalities. The current benchmark requires at least five tokens for each modality, so fully missing-stream deployment is outside this sample.

## Scientifically supported next steps

The reusable evaluator now separates true boundary provenance from label changes and computes pooled, source-macro, transition, availability, horizon and variance-aware results on the same development keys. A reproducible next *training* experiment at the CPU level has already been implemented and executed in `omg_expressive_grouped_pilot.py`; its frozen candidate grid and results are in `grouped_pilot/`. The current evidence does not justify full GPU training. For the next bounded experiment, expand the regularization grid to include the infinite-penalty training mean, compare equal-source vs window-weighted intercepts, and select on inner source-macro MSE. Keep the 14-source validation results exploratory because this split has already been examined repeatedly. Use a prospectively frozen new development split only after permission.

For neural work, require an out-of-source mean-baseline gate before comparing fusion complexity. If the gate is met, compare simple per-modality, concatenation and structural-mask variants with identical checkpoint objective and inference masks. The historical runner selected batchwise mixed CCC/MSE, whereas the baseline audit uses aggregate level and displacement metrics; preregister source-macro level MSE and a separate transition/change endpoint. For transition research, retain source-balanced reporting and an explicit rate predictor, point target to future utterance-level VA change rather than creating smooth intermediate labels, and require positive change skill with stability across held-out sources. An instantaneous continuous-affect claim would need independent dense annotations.

- **RQ1:** Current fusion comparisons do not isolate quantum contribution. Classical Gaussian/MLP feature maps, frozen circuits and nonentangling controls at the same interface become informative only after the simple baseline gate.
- **RQ2:** Video carries some valence ordering information under the frozen development protocol, without generalizing sufficiently in absolute error. Additional matched source structure and calibration checks are required.
- **RQ3:** The benchmark currently mostly measures levels and discrete utterance transitions. Neither small history-only probes nor the four learned decoders demonstrate reliable improvement over zero change.

## Reproduction

Use the existing project virtual environment and set `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. Set `OMG_ROOT` to the verified phase-2 artifact root, `OMG_FROZEN_REPORTS` to the original `reports/omg_validation_v1`, and choose a fresh report directory. The supplied configs are `configs/omg_{b1,b2,b3,qsal}_gpu_dev_v1.yaml`. The output hashes, configuration identities, exact checkpoint hashes and code hashes are in `reports/omg_expressive_information_v1/provenance.json`.

```bash
windows="$OMG_ROOT/datasets/omg_native_va_windows_full_dev_candidate_v2"
python -B -m tools.diagnostics.omg_expressive_information \
  --dataset-root "$OMG_ROOT/datasets" --window-dir "$windows" \
  --runs "$OMG_ROOT/runs" --saved-reports "$OMG_FROZEN_REPORTS" --out "$REPORT_OUT"
python -B -m tools.diagnostics.omg_expressive_grouped_pilot \
  --dataset-root "$OMG_ROOT/datasets" --window-dir "$windows" --out "$REPORT_OUT/grouped_pilot"
python -B -m pytest -q -p no:cacheprovider \
  tests/test_omg_*.py tests/test_case_v2_*.py tests/test_pretrained_encoders_compatibility.py
```

All analyses are CPU-only. No original benchmark definitions, model weights, training code, historical outputs or other worktrees were changed. No models/datasets were downloaded and no jobs submitted.
