# Forecasting and generalization resolution

9 December 2026 · Technische Hochschule Ingolstadt · Guarded raw CASE development diagnostic

## Scientific question

The full historical CASE comparison established useful retrospective VA levels in several models, with nearly flat first-future forecasts. Earlier learned V1/V2 checkpoint comparisons used retrospective, full-subject preprocessing and different encoders. Waveform descriptors on the guarded raw schedule gave mixed level performance, and history centering helped some levels without improving change skill. The native OMG one-block B2 decoder worsened held error on two source folds. Reduced depth, source-balanced GRU, prior direct/delta/remediation losses and PCHIP did not establish useful movement. CASE continuous joystick targets offer a way to ask whether intra-frame morphology itself contributes to predicting change. [Root-cause report](Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md) · [Historical matched CASE study](case_v1_v2_controlled_evaluation.md) · [Decoder experiment](Focused_Generalization_and_Forecasting_Improvement_v1.md)

The registered hypothesis was that within-frame physiology improves held first-future displacement relative to an endpoint-only control at identical capacity and targets. Promotion required positive change skill across the two seeds on the same held subjects, paired error reduction and competitive levels against recognition hold. Failure on these conditions limits this representation hypothesis for the tested schedule and budget. It does not show that CASE signals have no useful future information.

## Matched intervention

Both arms use production B2 projected concatenation, the V2 learned eight-channel waveform frame encoder, the four-block temporal encoder and decoder, and the original VA heads. A waveform arm gets the 500 past-only points. The endpoint arm repeats the last point 500 times. This isolates the information inside the frame while matching encoder capacity, initial weights, loss, batch schedules and the two seeds. The endpoint arm is a capacity-matched scalar control rather than the historical V1 encoder. No production wrapper or old checkpoint was edited.

Raw DAQ and joystick timestamps use the already audited common logging-clock convention. Nominal stimulus boundaries come from the existing MATLAB-derived order and duration reconstruction. Each main video is intersected across the reconstructed physiological and annotation spans and guarded by five seconds at both boundaries. Only participants 1–25 are allowlisted. CASE Fold 1 holds subjects 1–5. There are two eligible origins per participant/video selected evenly from the fixed five-second candidate grid. Each 500 ms physiological frame uses a 1 ms past-only zero-order hold with at most 10 ms source age, inside the frame and guarded segment. Targets use the latest joystick sample available at each scoring timestamp, with at most 250 ms age and fixed division by 26,225. Future physiology and ground-truth VA history do not enter the predictor. Both arms share train-only moments from the identical endpoint observations. The matrices are assembled in memory, and no dataset release is written.

Because independent playback events remain unavailable, the result concerns cutoff order on the logging clock and the guarded nominal schedule. It cannot certify true playback-relative segment boundaries, sensor latency or joystick response delay. It may aid a decision about the value of a waveform pilot. It is not a prospective dataset validation or a direct re-evaluation of historical CASE-V1/V2.

The fixed protocol uses 120 history and 20 forecast steps at 2 Hz, AdamW LR and weight decay 0.0001, clipping at 0.5, batch size eight and three epochs. The earliest minimum held pooled sum of four VA MSE terms selects each checkpoint. Metrics include pooled and participant-macro errors, worst-group MSE, CCC, Pearson, RMSE, horizons, variance ratios, own recognition hold, current-anchor and first-future displacement and end-displacement direction strata. A separately fit history-only scalar ridge supplies persistence and trend. Trend uses two historical predicted-current endpoints 2.5 seconds apart and is clipped to the fixed target range. Reference labels are used fit-side or evaluation-side only. Participant bootstrap intervals average seed-specific paired differences within subject. The two seeds share five held people and offer training variability evidence only.

## Measured effects

| Arm and seed | Selected epoch | Fit initial → final | Held initial → selected → final |
|---|---:|---:|---:|
| endpoint 42 | 3 | 0.96239 → 0.63477 | 1.42411 → 1.03833 → 1.03833 |
| waveform 42 | 3 | 0.97585 → 0.63534 | 1.43142 → 1.03725 → 1.03725 |
| endpoint 43 | 2 | 0.86876 → 0.65422 | 1.31481 → 1.04764 → 1.05963 |
| waveform 43 | 2 | 0.87424 → 0.65560 | 1.31481 → 1.04613 → 1.05945 |

| Arm and seed | Recognition macro MSE V/A | Forecast macro MSE V/A | Pooled forecast minus own hold V/A | Current-anchor skill V/A | First-future skill V/A |
|---|---:|---:|---:|---:|---:|
| endpoint 42 | 0.25626/0.25366 | 0.25837/0.27004 | -0.00212/0.00839 | -0.38042/-0.73104 | -0.00110/0.00761 |
| waveform 42 | 0.25656/0.25263 | 0.25840/0.26966 | -0.00236/0.00895 | -0.41453/-0.74794 | -0.00110/0.00254 |
| endpoint 43 | 0.26154/0.25962 | 0.25865/0.26783 | -0.00753/0.00168 | -0.82355/-0.27346 | -0.01979/0.03309 |
| waveform 43 | 0.26066/0.25901 | 0.25866/0.26781 | -0.00653/0.00225 | -0.72044/-0.29133 | -0.02053/0.03418 |

| Reference | Forecast macro MSE V/A | First-future skill V/A |
|---|---:|---:|
| mean | 0.26445/0.27436 | 0.00000/0.00000 |
| ridge | 0.53086/0.24860 | -0.34840/-0.16409 |
| causal predicted persistence | 0.51635/0.24528 | 0.00000/0.00000 |
| causal predicted trend | 0.42764/0.30380 | -10.89898/-5.34471 |

| Waveform minus endpoint | Valence paired MSE difference [95% interval] | Arousal paired MSE difference [95% interval] |
|---|---:|---:|
| recognition | -0.000291 [-0.000493, -0.000047] | -0.000820 [-0.001686, +0.000115] |
| forecast | +0.000016 [-0.000204, +0.000217] | -0.000198 [-0.000591, +0.000194] |
| anchored displacement | -0.000152 [-0.000309, +0.000014] | +0.000088 [+0.000005, +0.000162] |
| first future displacement | +0.000001 [-0.000000, +0.000004] | +0.000009 [+0.000004, +0.000017] |

![First-future displacement skill](../../reports/forecasting_generalization_resolution_v1/displacement.svg)

## Interpretation

The guarded cohort contains 320 fit windows from 20 people and 80 held windows from five people. The ordered key digests and raw-stream hashes are saved in the run manifest. Both arms have 8,123,204 trainable parameters. For seed 42 the selected joint pooled MSE fell only from 1.03833 to 1.03725 with the waveform. For seed 43 it fell from 1.04764 to 1.04613. Participant-paired forecast-level intervals span zero in both channels. A small valence recognition difference favors waveform, but recognition and level changes are too small to support promotion on the forecast endpoint. The models fit better than initialization, and seed 43 rebounded after selected epoch 2 in both arms. Waveform access did not materially reduce the fit-to-held gap.

Waveform arousal first-future error increased by about 0.000009, with a descriptive subject interval of [0.000004, 0.000017]. Positive arousal first-future skill of 0.00254 and 0.03418 in the waveform arm was also present in the endpoint arm, at 0.00761 and 0.03309. Valence change skill stayed negative in both arms and both seeds. Arousal first-future prediction variance was only about 0.14–0.39% of target variance for waveform. Current-anchor skill remained negative, and all four forecasts lost to their own arousal hold on pooled MSE. The distinct change anchors and hold checks prevent a small joint score improvement from being interpreted as useful trajectory prediction.

These results weaken the hypothesis that supplying waveform morphology alone solves the change deficit with this encoder, matched scalar capacity, and three-epoch B2 recipe. They do not compare the original historical V1 and V2 encoders, identify a physiological signal ceiling, or validate playback alignment. Both cohorts see the same stimulus set. The five held subjects and two seeds give limited evidence about unseen people and no unseen-stimulus replication. Longer or differently pretrained waveform learning remains untested. This bounded result does not justify expanding to the four architectures. RQ1 still requires like-for-like attribution inside each fusion topology. RQ2 has limited, retrospective and guarded level evidence. RQ3 remains unresolved.

## Verification and reproduction

Job 13321 completed raw preparation but stopped before training because the new view returned NumPy arrays where the production collator expects tensors. The fix uses the same tensor contract as the historical V2 adapter. The test now runs the real collator for both views. The regression selection passed 204 tests and the two focused tests passed again after test-only warning cleanup. The corrected job 13322 executed four trials in 2m03s on one dedicated NVIDIA A100 MIG 2g.20gb. Successful CPU time was 1m57.511s and scheduler peak GPU memory was 1,522 MiB. Total allocation walltime was 2m57s including the stopped attempt. All four selected checkpoint hashes, optimizer registrations and selected epochs were checked. No full replacement dataset was exported, no CASE participants 26–30 were accessed, and no OMG payloads were used.

The base is `13af877c195998864d4edd2599ddb40f479abe33` on `research/omg-expressive-information-v1`. The [artifact directory](../../reports/forecasting_generalization_resolution_v1/) records the exact recipe, implementation and source hashes, ordered key hashes, scheduler accounting and private checkpoint identities. The experiment is published on that same branch. The integrated framework remains a read-only reference.

```bash
export CASE_WAVE_BASE=$(git rev-parse HEAD)
sbatch slurm/guarded_case_waveform.sbatch "$PWD" "$PROJECT_PYTHON" "$CASE_ORIGINAL_ROOT" "$FRESH_PRIVATE_RUN"
"$PROJECT_PYTHON" -B -m tools.diagnostics.case_guarded_waveform_results --private "$FRESH_PRIVATE_RUN" --out "$FRESH_RESULTS"
"$PROJECT_PYTHON" -B -m tools.diagnostics.plot_case_guarded_waveform "$FRESH_RESULTS"
```
