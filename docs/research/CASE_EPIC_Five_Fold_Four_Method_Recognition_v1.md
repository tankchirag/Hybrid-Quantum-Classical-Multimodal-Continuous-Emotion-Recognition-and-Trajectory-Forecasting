# EPiC Scenario 2 CASE recognition across five folds and four production fusion methods

**12 December 2026**

## Scientific question and protocol

The experiment asks which production fusion method yields the lowest valence and arousal error when trained with the same physiology, windowing, encoder and temporal backbone architecture, loss, optimizer budget and checkpoint policy. The experiment controls the pipeline around the production fusion module. The modules have different tokenization, parameter counts and computation. Consequently this is a comparison of the four production fusion configurations under one recipe, and cannot isolate a quantum effect.

The test population is the union of the five original organizer Scenario 2 test folds, with six people per fold and each of the 30 people appearing exactly once as held out. The cohort amendment explicitly authorized participants 26–30 for official EPiC recognition. Every official test clip contributes all 601 annotation keys, 50 ms apart from 10,000 to 40,000 ms on the release clock. The 48 test clips per fold yield 28,848 native test keys per fold and 144,240 overall. The input is two seconds of all eight released 1 kHz streams, ending at and including the target timestamp. Four 500 ms chunks feed the waveform encoder. Fit and inner validation use every 100th eligible annotation, with 5 s spacing. Preparation checks clocks, complete paired files, group identities, finite windows and test coverage. [Cohort amendment](CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md) · [Data verification](CASE_EPIC_Recognition_Data_and_Manifest_Verification_v1.md)

Four people from each official training split form inner validation. Fold 0 retains the pilot's original inner participants. Folds 1–4 use the four lowest original IDs in their official training split, a deterministic metadata rule recorded before training. The remaining 20 people per fold fit the model. Per-channel centering and scaling use the last sample of each 500 ms chunk from fit windows only, with a standard-deviation floor of 10⁻⁶. The fixed VA coordinate transformation is (released VA − 5) / 4.5, inverted at evaluation. Train H0 recognition MSE for three epochs, seed 42, AdamW with learning rate and weight decay 0.0001, clipping at 0.5 and batch size 24. The selected checkpoint is the first minimum of the sum of valence and arousal inner participant-macro MSE. All checkpoint locks preceded final test scoring. The fit budget was inherited from the real B2 pilot to support a controlled initial comparison. This budget neither establishes convergence nor gives all methods the same wall time. One seed prioritizes coverage of all five official participant splits and leaves optimization variance unmeasured.

Fold 0 B2 and ridge test errors were already inspected in the previous pilot. The recipe and checkpoint rule were frozen without a test-driven search. Results excluding fold 0 are shown as a sensitivity analysis. These test predictions now form historical research evidence, and future model selection needs independently sequestered data or a documented exploration protocol. [Pilot](CASE_EPIC_Official_Fold0_B2_Ridge_Pilot_v1.md) · [Frozen protocol](../../reports/case_epic_four_method_v1/frozen_protocol.md)

All models share the production waveform encoders (308,736 parameters), temporal backbone (7,377,920), and recognition head (66,050). Total parameter counts are B1 8,025,284, B2 8,123,204, B3 7,837,920 and QSAL 7,886,417. Reported fusion-module sizes are 41,664, 139,584, 19,164 and 67,661 respectively. The CPU interface audit verified input geometry and genuine B3/QSAL gradient paths. This budget controls epochs, examples and optimizer updates. There was no parameter-matched classical or frozen-circuit ablation, replication across seeds or physical quantum hardware measurement.

The baselines use the fit-only VA mean, ridge from EDA alone, and ridge from eight available channels. Ridge uses per-channel two-second mean, standard deviation, final value and last-minus-first 500 ms chunk mean, fixed α = 100 and fit-participant weighting. Both ridge conditions see the same fit anchors and same test keys as the neural conditions. [Training and scoring source](../../training/case_epic_official.py)

## Organizer scorer recovery and external comparison

The earlier public GitHub audit could establish native folds and a mean-over-folds description, but the organizer's executable and within-fold aggregation remained unresolved at the pilot. Querying the public OSF API project children exposed the Scoring component `j2w9p`. Its Git bundle downloaded and cloned successfully, with SHA-256 `f7f65dd35b420e78217aeac38aca89a2aa6b906261f16599d134ea0b68ac10df` matching OSF metadata and checkout `dfb47e9354574ed46b8f55783ee95879e4df4ab5`. The unmodified scorer in `utils/scoring_utils.py:14–48` computes RMSE by annotation CSV then averages video-file RMSEs within a fold and averages folds. Lines 59–87 implement the arithmetic mean. This within-fold definition differs from pooling residuals before applying the square root, so the organizer RMSE is reported alongside the frozen local score. The competition's overall four-scenario, two-dimension score is outside this study. [Competition repository](https://github.com/Emognition/EPiC-2023-competition) · [Scoring component](https://osf.io/j2w9p/) · [Scorer bundle](https://osf.io/download/pwtbz/)

The public bundle includes archived VSL Attempt 3 predictions and detailed organizer scores. Replaying only Scenario 2 with the recovered scorer reproduced every VSL fold/dimension and both scenario metrics at absolute tolerance 10⁻¹², with valence 1.345390400553 and arousal 1.335920009714. These round to VSL Table I's 1.345 and 1.336. The archived VSL Attempt 4 JSON carries identical Scenario 2 scores. The bundle records other final attempts on the same task, including LinyingJi Attempt 3 (0.873499 valence, 0.872101 arousal) and ZHANG Attempt 2 (1.082919 valence, 0.946114 arousal). Their archived values serve as complete-system context. The VSL model was not retrained, and the other submissions were not replayed. Common keys and a common metric permit comparing prediction systems, while entry features, context, training and selection differ. The organizer's later paper also uses absolute-error mixed-effects analyses, which are a separate outcome. [VSL Table I](https://arxiv.org/pdf/2305.00769) · [Organizer paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12187420/)

All 240 prepared clip targets and timestamps matched the archived organizer final-test CSVs exactly. The replay verifier translates original participant IDs to release IDs, checks every clip path, participant/video key, timestamp and target, and runs an independent NumPy per-clip calculation alongside the unmodified organizer function. The archived function pairs rows by file and does not check timestamps; the verifier checks timestamps before invoking it. [Replay source](../../tools/diagnostics/case_epic_organizer_replay.py)

## Fold 0 continuity check

The fold 0 B2 rerun selected epoch 3 again. Under the pilot’s local pooled scoring, valence/arousal were 1.68062/1.95978 versus 1.68505/1.96361 in the pilot. The ridge metrics were identical. The discrepancy for B2 shows that the repeat did not produce identical scores. Its cause was not isolated.

## Scope of the evidence

This is official-fold, offline recognition using released physiology. The trailing waveform slice controls what the model reads on the release clock. It does not establish raw acquisition latency, prospective signal processing upstream of the public release or performance under the separate guarded CASE-V2 causal contract. No causal CASE-V2 or forecasting model was trained, and no existing thesis model or research result was replaced.

## Results at native timestamps

Organizer RMSE is the arithmetic mean of per-clip RMSE within each fold, followed by an arithmetic mean over folds. Local RMSE is the arithmetic mean of the per-fold pooled RMSE. CCC is the mean of fold-level pooled Lin CCC. MAE pools all native rows. Values are in original EPiC units except for CCC. Lower is better for RMSE and MAE.

### Five folds

| Method | Organizer V RMSE | Organizer A RMSE | Local V RMSE | Local A RMSE | V CCC | A CCC | V MAE | A MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1.3346 | 1.3073 | 1.7099 | 1.6472 | 0.0740 | 0.0621 | 1.2784 | 1.2610 |
| B2 | 1.3662 | 1.3099 | 1.7647 | 1.6278 | 0.1125 | 0.1541 | 1.2920 | 1.2508 |
| B3 | 1.3639 | 1.3207 | 1.7644 | 1.6499 | 0.0385 | 0.0645 | 1.3088 | 1.2721 |
| QSAL | 1.2999 | 1.3331 | 1.7117 | 1.6689 | -0.0028 | 0.0245 | 1.2512 | 1.2866 |
| ALL_RIDGE | 1.5090 | 1.3624 | 2.0078 | 1.6532 | 0.1353 | 0.1102 | 1.4366 | 1.2988 |
| EDA_RIDGE | 1.2999 | 1.3039 | 1.6900 | 1.6428 | 0.0287 | 0.0605 | 1.2496 | 1.2496 |
| MEAN | 1.2857 | 1.3191 | 1.6944 | 1.6726 | 0.0000 | 0.0000 | 1.2420 | 1.2738 |

Valence organizer ordering is MEAN, QSAL, EDA_RIDGE, B1, B3, B2, ALL_RIDGE. Local ordering is EDA_RIDGE, MEAN, B1, QSAL, B3, B2, ALL_RIDGE.

Arousal organizer ordering is EDA_RIDGE, B1, B2, MEAN, B3, QSAL, ALL_RIDGE. Local ordering is B2, EDA_RIDGE, B1, B3, ALL_RIDGE, QSAL, MEAN.

### Four folds after excluding the previously inspected fold 0

| Method | Organizer V RMSE | Organizer A RMSE | Local V RMSE | Local A RMSE | V CCC | A CCC | V MAE | A MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1.3572 | 1.2470 | 1.7239 | 1.5647 | 0.0599 | 0.0544 | 1.3020 | 1.1983 |
| B2 | 1.3969 | 1.2549 | 1.7857 | 1.5448 | 0.1140 | 0.1637 | 1.3212 | 1.1929 |
| B3 | 1.3817 | 1.2537 | 1.7644 | 1.5591 | 0.0473 | 0.0649 | 1.3294 | 1.2024 |
| QSAL | 1.2997 | 1.2878 | 1.7010 | 1.5896 | -0.0061 | 0.0202 | 1.2524 | 1.2405 |
| ALL_RIDGE | 1.5720 | 1.3272 | 2.1133 | 1.5961 | 0.1074 | 0.0868 | 1.4961 | 1.2611 |
| EDA_RIDGE | 1.2975 | 1.2528 | 1.6837 | 1.5642 | 0.0199 | 0.0519 | 1.2473 | 1.1972 |
| MEAN | 1.2791 | 1.2534 | 1.6771 | 1.5798 | 0.0000 | 0.0000 | 1.2378 | 1.2074 |

Valence organizer ordering is MEAN, EDA_RIDGE, QSAL, B1, B3, B2, ALL_RIDGE. Local ordering is MEAN, EDA_RIDGE, QSAL, B1, B3, B2, ALL_RIDGE.

Arousal organizer ordering is B1, EDA_RIDGE, MEAN, B3, B2, QSAL, ALL_RIDGE. Local ordering is B2, B3, EDA_RIDGE, B1, MEAN, QSAL, ALL_RIDGE.

### Within-fold organizer RMSE

| Fold | B1 V/A | B2 V/A | B3 V/A | QSAL V/A | All ridge V/A | EDA ridge V/A | Mean V/A |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.2445 / 1.5487 | 1.2435 / 1.5299 | 1.2924 / 1.5888 | 1.3005 / 1.5146 | 1.2569 / 1.5029 | 1.3097 / 1.5084 | 1.3119 / 1.5816 |
| 1 | 1.3314 / 1.4063 | 1.3175 / 1.4283 | 1.3271 / 1.3956 | 1.3914 / 1.4252 | 1.3702 / 1.4287 | 1.3449 / 1.3871 | 1.3404 / 1.4102 |
| 2 | 1.6371 / 1.4554 | 1.6555 / 1.4500 | 1.7670 / 1.4833 | 1.2981 / 1.4658 | 2.0185 / 1.5461 | 1.3239 / 1.4548 | 1.3125 / 1.4655 |
| 3 | 1.4014 / 1.2347 | 1.4104 / 1.1894 | 1.3554 / 1.2308 | 1.3703 / 1.2259 | 1.7692 / 1.3511 | 1.3631 / 1.1961 | 1.3613 / 1.2409 |
| 4 | 1.0588 / 0.8915 | 1.2041 / 0.9517 | 1.0774 / 0.9052 | 1.1392 / 1.0342 | 1.1303 / 0.9831 | 1.1582 / 0.9731 | 1.1021 / 0.8971 |

The largest five-fold organizer versus local RMSE difference was 0.4988 (ALL_RIDGE, valence). Relative to the local mean-fold definition, the maximum difference was 0.0856 for pooled-across-all-keys RMSE and 0.1824 for mean participant RMSE. Full pooling variants and per-fold CCC/MAE are in the result tables.

### Paired participant-level uncertainty

Differences are each participant’s native-key mean squared error for the specified model minus that for the comparator. Negative values favor the specified model. Intervals are empirical percentile intervals over 10,000 paired participant bootstrap resamples with seed 42. The resampling unit is the participant, giving 30 people for five folds and 24 excluding fold 0. Overlapping training cohorts and one optimization seed limit these intervals to descriptive uncertainty conditional on the trained checkpoints. This estimand is separate from arithmetic clip RMSE.

| Compared methods | Five-fold V ΔMSE [95% interval] | Five-fold A | Folds 1–4 V | Folds 1–4 A |
|---|---:|---:|---:|---:|
| B1 − B2 | -0.180 [-0.395, -0.005] | +0.056 [-0.021, +0.135] | -0.203 [-0.474, +0.016] | +0.053 [-0.045, +0.152] |
| B1 − ALL_RIDGE | -1.428 [-3.845, +0.096] | -0.011 [-0.233, +0.234] | -1.840 [-4.884, +0.050] | -0.107 [-0.317, +0.086] |
| B2 − ALL_RIDGE | -1.248 [-3.549, +0.234] | -0.068 [-0.294, +0.185] | -1.637 [-4.561, +0.191] | -0.160 [-0.384, +0.053] |
| B3 − B2 | +0.033 [-0.259, +0.318] | +0.074 [-0.035, +0.179] | -0.031 [-0.396, +0.321] | +0.040 [-0.080, +0.156] |
| B3 − ALL_RIDGE | -1.215 [-3.565, +0.301] | +0.006 [-0.212, +0.282] | -1.668 [-4.640, +0.183] | -0.120 [-0.300, +0.048] |
| QSAL − B2 | -0.197 [-0.574, +0.110] | +0.125 [-0.000, +0.252] | -0.310 [-0.783, +0.061] | +0.130 [-0.017, +0.281] |
| QSAL − ALL_RIDGE | -1.445 [-4.008, +0.187] | +0.057 [-0.143, +0.272] | -1.947 [-5.183, +0.052] | -0.030 [-0.227, +0.135] |

### Optimization, generalization and costs

| Method | Inner-selected epochs 1 / 2 / 3 | Fold runs with lower train MSE at epoch 3 than epoch 1 | Inner MSE worse at epoch 3 than at a prior epoch | Median train seconds (range) |
|---|---:|---:|---:|---:|
| B1 | 1 / 3 / 1 | 5/5 | 4/5 | 11.3 (11.2–11.4) |
| B2 | 0 / 3 / 2 | 5/5 | 3/5 | 11.0 (10.9–11.2) |
| B3 | 0 / 2 / 3 | 5/5 | 2/5 | 18.4 (18.1–18.6) |
| QSAL | 1 / 1 / 3 | 5/5 | 2/5 | 45.5 (45.0–46.0) |

Lower training loss alongside a validation rebound is evidence of an inner generalization gap in those runs. A last-epoch selection indicates that the short run could still be improving and does not establish convergence. The budget permits comparing fixed recipes, with no grounds for attributing performance differences to quantum advantage.

### Fold provenance

| Fold | Inner participant IDs | Test participant IDs | Fit / inner / test windows |
|---|---|---|---:|
| 0 | 1, 7, 16, 24 | 5, 8, 13, 15, 21, 28 | 2,880 / 576 / 28,848 |
| 1 | 1, 2, 4, 5 | 3, 6, 11, 16, 20, 22 | 2,880 / 576 / 28,848 |
| 2 | 2, 3, 5, 6 | 1, 4, 7, 9, 23, 25 | 2,880 / 576 / 28,848 |
| 3 | 1, 3, 4, 5 | 2, 10, 12, 19, 24, 27 | 2,880 / 576 / 28,848 |
| 4 | 1, 2, 3, 4 | 14, 17, 18, 26, 29, 30 | 2,880 / 576 / 28,848 |

[Full numerical artifacts, checkpoint hashes and execution ledger](../../reports/case_epic_four_method_v1/reproduction.md)

## What the results support

Valence. QSAL led the four production methods at 1.2999 organizer RMSE. The eight-channel ridge scored 1.5090. The best of all seven conditions was MEAN at 1.2857. After excluding fold 0, the leading neural method was QSAL at 1.2997. Archived VSL scored 1.3454 under the same Scenario 2 metric, a signed gap of -0.0455 for the best thesis neural condition.

Arousal. B1 led the four production methods at 1.3073 organizer RMSE. The eight-channel ridge scored 1.3624. The best of all seven conditions was EDA_RIDGE at 1.3039. After excluding fold 0, the leading neural method was B1 at 1.2470. Archived VSL scored 1.3359 under the same Scenario 2 metric, a signed gap of -0.0286 for the best thesis neural condition.

No neural condition led all seven conditions for either channel across all five folds. The constant fit-mean baseline also had lower organizer RMSE than the archived VSL predictions on both channels here, despite zero within-fold CCC. QSAL led the neural valence RMSE with slightly negative mean fold valence CCC, while B2 led neural CCC on both dimensions and pooled arousal RMSE. The scorer rewards low absolute error at clip level, and the CCC results show how little of the annotation trajectory some low-RMSE systems track. A single RMSE ranking therefore cannot establish better dynamics or a stronger overall recognition system.

The eight-channel ridge was unstable for valence on folds 2 and 3. Its local pooled RMSE reached 3.069 and 2.210 respectively. In fold 2, 701 of 28,848 estimates fell outside the released target range of 0.5–9.5, with a maximum of 34.82. One held participant accounted for 60.7% of that fold’s valence squared error. The frozen ridge predictions were left intact. These observations show large extrapolation errors, and the experiment does not identify their underlying physiological or preprocessing cause.

For the thesis, the fixed-budget, five-fold result is evidence about the relative performance of the original production configurations on this released offline recognition task. Treat the ridge comparison as a test of whether the neural representation improves on a low-capacity summary of identical input, and keep the held-participant intervals and fold sensitivity alongside the score ordering.

A stronger optimization study would choose the training budget and seed replication using training-side participants, evaluate parameter- and compute-matched fusion controls, and reserve independent held data for any development motivated by this comparison. For prospective recognition or trajectory forecasting, separately verify acquisition and processing times, train under the guarded contract, and evaluate against genuine past-only forecasts.
