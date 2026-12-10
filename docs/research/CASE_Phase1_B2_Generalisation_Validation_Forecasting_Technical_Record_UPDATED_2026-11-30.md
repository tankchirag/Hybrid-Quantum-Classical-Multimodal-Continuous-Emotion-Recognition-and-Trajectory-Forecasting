# CASE Phase 1 — B2 Generalization, Validation, Evaluation, and Trajectory Forecasting: Technical Investigation Record

> **CURRENT STATUS (30 November 2026):** This is the **master CASE investigation record**. The original 28 November sections are retained as a historical snapshot; **§15 is the authoritative 29–30 November amendment** covering the completed four-method Fold 1, trajectory metrics, synthetic capability tests, residual B2 and physiology-only Ridge probes, plus the updated next steps. Do **not** interpret older "incomplete" status statements as current. The two other B2 Markdown files remain independent date-stamped historical reports.


**Project:** Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting
**Institution:** Technische Hochschule Ingolstadt (THI)
**Record date / evidence cutoff:** 28 November 2026
**Status:** Retrospective, evidence-based technical record for future master's thesis writing; **not** a claim that the open learning problems have been solved
**Primary dataset:** frozen **CASE-V1**, retrospective physiological benchmark
**Active phases:** Phase 1 = CASE; Phase 2 = OMG-Emotion. RECOLA, SEWA and ULM-TSST belong to historical proposals, not current primary benchmarks.
**Current development branch (reported audit):** `research/b2-generalisation`
**Reported HEAD in 28 Nov audit:** `6225bebd9c5cbb4e1c67213c6bdf8f29fcfb09eb` (**not** a complete source freeze: relevant modifications and runner files were uncommitted/untracked)
**Data governance:** development subjects 1–25; **subjects 26–30 SEALED** and not consulted for model selection.

> **Evidence taxonomy.** **VERIFIED** = supported by a cited existing log, measured output or direct source inspection. **IMPLEMENTED / TESTED** = specified software correction with corresponding test evidence, but not necessarily an improved model. **HYPOTHESIS** = plausible explanation not causally established. **OPEN** = unresolved. Results from distinct protocols are displayed separately rather than pooled. Exact job IDs are included only where supplied by records or console logs. The original artifacts and HPC logs remain the authoritative source for a final thesis citation.

## 1. Executive summary

The CASE-B2 investigation began with a deceptively successful training curve: the concatenation-fusion model optimized training loss strongly but did not transfer equivalently to unseen participants. More detailed analysis then found an independent failure of **dynamic forecasting**: the predicted 20-step trajectories often remained almost constant, so moderate pooled future valence/arousal CCC largely reflected coarse state tracking rather than correct anticipation of changes.

A controlled physiological-only B2 implementation, participant-grouped five-fold cross-validation, full-validation global MSE/CCC evaluation, per-subject analysis, trajectory diagnostics, and small ablations were performed. These improved **scientific interpretability and reproducibility**, not the underlying generalization or future-change accuracy. Several real engineering problems were fixed or controlled: privileged ground-truth emotional-history input was disabled for the primary benchmark, the last-observed recognition target was verified in the current adapter, validation aggregation and checkpoint selection were standardized, the B2 concatenation projection was explicitly registered, the four-method runner gained preflight/gradient checks, and B3/QSAL quantum device interoperability was repaired. Neither increasing dropout nor adding trajectory-delta supervision consistently solved the learning problems.

**Conclusion at cutoff:** B2 unseen-participant generalization gap **OPEN**; validation deterioration **OBSERVED/OPEN**; accurate future-change forecasting **OPEN**; no-ground-truth-history primary protocol **CONTROLLED**; causal predicted-VA history branch **NOT VALIDATED**; frozen CASE-V1 time-slicing **VERIFIED**; retrospective preprocessing **FROZEN WITH DISCLOSED LIMITATIONS**; four-method full comparative benchmark **INCOMPLETE**.

## 2. Thesis task and frozen scientific protocol

The primary retrospective CASE-V1 benchmark uses eight physiological channels: ECG, BVP, GSR, respiration (RSP), skin temperature (SKT), and three EMG channels (zygomaticus, corrugator, trapezius). Existing exported input windows have shape `X=[N,120,8]`, future targets `y=[N,20,2]`, and stored label history `label_history=[N,120,2]` (the latter is used for constructing recognition supervision, **not** as a primary model input). At 2 Hz the observed window covers 60 s; the forecast consists of 20 steps / 10 s. Continuous valence and arousal labels use the processed normalized scale.

The verified current temporal contract for sample starting at index `s` is:

```python
end = s + 120
X_window = physiology[s:end]            # 120 observed points
label_history = labels[s:end]            # supervision-side reference
recognition_target = label_history[-1]   # last OBSERVED annotation
forecast_target = labels[end:end+20]     # first 20 FUTURE annotations
```

The boundary is nonoverlapping. The previous adapter selected `y[0]` as recognition, i.e., the first future point; current working code selects `label_history[-1]`. A validation sample confirmed recognition valence `0.3125960827` versus first future valence `0.2935983837`, and recognition arousal `0.3523785770` versus first future arousal `0.3775788546`. This **closed basic indexing in the audited working tree**; precise provenance of **older checkpoints** remains unknown. [S4]

The grouped development fold manifest `runs/case_b2_cv_folds/20261126/fold_manifest.json` has SHA-256 `29b118e1fe170c0fed010a805fa9eac2fc017ebba64527035eebee29804af212`. Each fold trains on 20 of development subjects 1–25 (160 video NPZ files, 28,560 overlapping windows) and validates on five disjoint subjects (40 files, 7,140 windows; 893 batches at batch size eight). The same eight video stimuli occur across participants, hence this tests **unseen participants on seen stimuli**, not unseen-stimulus transfer. Subjects 26–30 remain sealed. [S1, S4, S5]

The unified primary protocol has `history.enabled=false`, `history_encoder.enabled=false`, `batch_size=8`, AdamW `lr=1e-4`, `weight_decay=1e-4`, gradient clip `0.5`, seed `42`, three-epoch **preliminary fixed budget**, and minimum **full-validation combined MSE** checkpoint selection. Three epochs are not proof of convergence. [S5]

### 2.1 Scope of the history decision

The model continues to consume 60 s of **physiological history**. Only the auxiliary GRU processing historical **valence/arousal annotations** is disabled. Its YAML `ratio: 4` is a history-embedding capacity scaling parameter (for a 256-dimensional temporal representation, nominal auxiliary hidden width 64), **not** a ratio of historical versus current samples. The old config's `source: ground_truth` and `future_inference_source: prediction` text does not establish that a complete predicted-history inference pipeline exists. Past ground-truth annotations can be studied as an explicitly labeled privileged/oracle-history upper-bound experiment; they cannot silently replace the physiology-only benchmark. A **causal predicted-VA-history** training/inference protocol remains to be implemented and demonstrated. [S5; `state_history.md`]

## 3. Investigation timeline and evidence ledger

| Date / job | Procedure and evidence | Result and interpretation |
|---|---|---|
| **22 Nov**, stable B2 experiment | `runs/case_b2_fixed_mse_stability/20261122_224553_104391/best.pt`, best checkpoint epoch 2 | Stable source of detailed train-vs-unseen-subject evaluation; **not** evidence of adequate generalization. [S1] |
| **Job 9114** | Inference-mode train and validation subject-generalization audit; `b2_subject_eval_9114.log`; `.../subject_generalization_full.json` | Train combined MSE **0.051453** vs unseen-subject validation **0.499872**, ratio **9.715**; clear generalization gap. [S1] |
| **Job 9115**, 25 Nov | Increased B2 model dropout to **0.30**; `runs/case_b2_dropout030/20261125_212223_866892/` | Best epoch 2 validation **0.52598** versus stable model **0.499872**; **no aggregate improvement**. [S1] |
| **26 Nov** | Original physiology-only B2, five grouped folds; manifest `20261126`, checkpoint and CV summaries | Fold MSEs **0.732212, 0.532651, 0.370377, 0.405114, 0.539588**; mean **0.515988**, sample SD **0.142375**. [S4] |
| **26–27 Nov** | Per-horizon and within-forecast trajectory diagnostics across five B2 folds | Changes remain nearly constant; change CCC ≈ **0.0042 V / 0.0034 A**; model forecasts often inferior to recognition-hold. [S4] |
| **Development folds 3–5** | Exploratory B2 trajectory-delta loss pilot, weight **10** (no job ID independently established in attached reports) | Fold 4/5 dynamic-change CCC improved slightly, but inconsistent MSE and weak absolute change skill; **not adopted** as a solved benchmark objective. See §7. |
| **Job 8306**, 21 Nov (related engineering history) | Earlier B3/QSAL *optimized* full one-epoch CASE workloads; 28,560 train / 7,140 val; one A100 80GB | B3 **451 s**, QSAL **2,164 s** per one-epoch entrypoint; successful runtime engineering, **not** matched current unified Fold 1 quality evidence. [S6] |
| **Job 9389** | Four-method smoke before CPU/CUDA bridge patch | B1/B2 passed; B3/QSAL raised mixed CPU/CUDA PennyLane tensor error. [conversation logs] |
| **Job 9394** | `tools/diagnostics/test_pqc_device_bridge.py` CPU and CUDA differentiability regression | CPU/CUDA forward and nonzero input/`theta`/`phi` gradients passed. [conversation logs] |
| **Job 9395** | Four-method fold-1 forward/backward smoke after patch | **4/4 passed**, fusion-gradient tensor counts B1 **10**, B2 **4**, B3 **24**, QSAL **13**. [conversation logs] |
| **Job 9399** | Unified B1 Fold 1, three full epochs | Best validation combined MSE **0.731310** at epoch **3**. [conversation logs] |
| **Job 9550** | Unified B2 Fold 1, three full epochs | Best validation combined MSE **0.734507** at epoch **1**, worsening subsequently. [conversation logs] |
| **28 Nov audit freeze** | Temporal and physiology audits, four-method readiness review | CASE-V1 retrospective processing frozen; recognition boundary verified; source provenance and bounded quantum pilots still required. [S3–S5] |

**Provenance caveat:** Job numbers are scheduler identifiers, **not** unique configuration or code hashes. A trustworthy thesis appendix should archive `sbatch` script, stdout/stderr, model/config, checkpoint, package versions, adapter/fusion/quantum sources, manifest hash, Git revision and dirty-state information for each run. Current B1/B2 unified artifacts lack some of those hashes; they are therefore **preliminary/protocol-compatible**, not perfectly source-reproducible. [S5]

## 4. Problem A — B2 unseen-participant generalization gap

### 4.1 Symptom and controlled measurement

A low training loss could be mistaken for success. Job **9114** evaluated the **same saved four-layer checkpoint** in `model.eval()` on training subjects 1–20 and previously unseen validation subjects 21–25. This controlled for dropout-on versus dropout-off differences:

| Metric | Train | Validation |
|---|---:|---:|
| Sum of four task MSEs | **0.051453** | **0.499872** |
| Recognition valence CCC | **0.9700** | 0.6103 |
| Recognition arousal CCC | **0.9643** | 0.5910 |
| Forecast valence CCC | **0.9691** | 0.6003 |
| Forecast arousal CCC | **0.9588** | 0.5649 |
| Forecast valence RMSE | 0.1128 | 0.3636 |
| Forecast arousal RMSE | 0.1192 | 0.3580 |

**Measured train/validation combined-MSE ratio:** `0.499872 / 0.051453 ≈ 9.715`. This verifies a severe **in-sample versus unseen-subject** gap for this checkpoint, but **does not identify its unique root cause**. Windows from one participant are heavily overlapping and correlated; do not treat all 28,560/7,140 windows as independent statistical units. [S1]

### 4.2 Participant-specific effects

Job 9114 showed large heterogeneity within the held-out five subjects:

| Validation subject | Forecast valence CCC | Valence RMSE | Forecast arousal CCC | Arousal RMSE |
|---|---:|---:|---:|---:|
| 21 | −0.0209 | 0.2152 | 0.3044 | 0.3791 |
| 22 | 0.7962 | 0.3720 | 0.5147 | 0.3708 |
| 23 | 0.3097 | 0.4958 | 0.6310 | 0.3556 |
| 24 | 0.6704 | 0.3124 | 0.6514 | 0.3285 |
| 25 | 0.5528 | 0.3645 | 0.6051 | 0.3540 |

For subject **21**, the observed valence SD was **0.068** in the audit, versus approximately **0.157–0.581** across the inspected training participants. CCC is sensitive to variance and bias; poor CCC in low-variance examples is not by itself proof of large absolute error. For subject **23**, valence RMSE **0.4958** is comparatively high. The original split contains the *same eight stimulus videos* on both sides; distinct participant responses, not novel videos, are the relevant evaluation challenge. [S1]

### 4.3 Five-fold confirmation

| Fold | Validation subjects | Best epoch (original grouped-CV run) | Best combined validation MSE |
|---|---|---:|---:|
| 1 | 1–5 | 2 | **0.7322117** |
| 2 | 6–10 | 1 | **0.5326511** |
| 3 | 11–15 | 2 | **0.3703769** |
| 4 | 16–20 | 2 | **0.4051143** |
| 5 | 21–25 | 3 | **0.5395884** |
| **Mean ± sample SD** | 25 distinct validation subjects | — | **0.515988 ± 0.142375** |

Original grouped-CV mean CCC (fold mean ± sample SD): recognition valence **0.5782 ± 0.0363**, recognition arousal **0.5710 ± 0.0820**, forecast valence **0.5760 ± 0.0398**, forecast arousal **0.5503 ± 0.0929**. The standard deviation reflects fold-to-fold variability, not a confidence interval or per-window uncertainty estimate. [S4]

### 4.4 Possible mechanisms — **not proven root causes**

- **Unseen-person physiological distribution differences.** Label means/variances vary by person and stimulus. Example: for `boring-1`, train valence mean **+0.010** versus held-out valence mean **−0.137** in the original 1–20 / 21–25 audit. This describes response shift but does not prove it caused the errors. [S1]
- **High-capacity fit to overlapping training windows.** The very low in-sample loss and early validation deterioration are compatible with overfitting, but architecture-capacity causality has not been isolated.
- **2-Hz resampled raw physiology.** The existing pipeline has no explicit anti-alias filtering and does not retain high-frequency ECG/BVP/EMG morphology. The size of the resulting performance effect has **not** been measured and **must not** be asserted as the cause. [S3]
- **Retrospective subject normalization.** The mean/std for each subject are computed over the entire recording; this uses information unavailable at an earlier online timestamp, but by itself does **not** merge train/validation subjects or prove the generalization gap. [S3]
- **Label dynamics and intrinsic unpredictability.** A 10-second future change may be only partially inferable from the available history; this is a scientifically plausible limitation, not a measured causal explanation.

**Resolution:** Generalization **characterized, not solved**. Use grouped folds, best validation checkpoint, subject-level analyses and appropriate baseline comparisons; avoid claiming that a dropout change or architecture switch eliminates subject shift.

## 5. Problem B — Validation loss deterioration and evaluation validity

### 5.1 Original issue: training decreases while validation worsens

An illustrative new-unified B2 training run is **SLURM job 9550**, Fold 1, train participants 6–25, validation participants 1–5, `seed=42`, `batch_size=8`, `epochs=3`, AdamW LR `0.0001`, clip `0.5`, weight decay `0.0001`, no emotion-history conditioning:

| Epoch | Train-mode combined MSE | Full-validation combined MSE | Recognition component | Forecast component |
|---|---:|---:|---:|---:|
| 1 | **0.2741** | **0.734507** | 0.353633 | 0.380874 |
| 2 | **0.0928** | 0.757064 | 0.377360 | 0.379703 |
| 3 | **0.0510** | 0.828997 | 0.401105 | 0.427893 |

Best checkpoint: **epoch 1**, `runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/`; validation deterioration from epoch 1 to epoch 3 is **+0.094490** combined MSE (approximately **+12.86%**). Within the same run, both recognition and forecast aggregate validation losses are worse at epoch 3 than at the selected epoch. Train-mode and eval-mode loss are not strictly identical conditions; the stronger apples-to-apples gap is the separate inference-mode job 9114. **Decreasing train loss is not sufficient evidence of good generalization.**

Unified B1 **job 9399** for the same grouped Fold 1 produced:

| Epoch | B1 train-mode loss | B1 validation combined MSE |
|---|---:|---:|
| 1 | 0.3089 | 0.851614 |
| 2 | 0.1518 | 0.805995 |
| 3 | 0.0919 | **0.731310** |

B1 best epoch 3 checkpoint: `runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/`. Comparing the minimums: **B1 0.731310 vs B2 0.734507**, a difference of **0.003197** in this single fold. **Do not call that a validated architecture superiority claim**: one fold, one seed, limited three-epoch budget and incomplete source provenance. [S5]

### 5.2 Evaluation and loss engineering corrections

**(a) Training objective made explicit.** The unified primary objective is the **sum of four channel/task mean-squared errors**:

\[
L = \operatorname{MSE}(\hat v_{\mathrm{rec}},v_{\mathrm{rec}})+\operatorname{MSE}(\hat a_{\mathrm{rec}},a_{\mathrm{rec}})+\operatorname{MSE}(\hat V_{1:20},V_{1:20})+\operatorname{MSE}(\hat A_{1:20},A_{1:20}).
\]

Each forecast MSE is averaged over its 20 time points before the four terms are added. This is **not** the same numerical quantity as a single elementwise MSE over all 42 scalar outputs, nor should it be compared to losses from historical mixed-CCC/weighted objectives without reconciling definitions. `training/train_case_b2_fixed_mse_safe.py` implements the objective; `training/train_case_four_method_cv.py` selects checkpoints by full-validation combined MSE. [S5]

**(b) Complete validation rather than a subset.** In the unified runner `max_val_batches=null` and `validation_batches_limit=null`; 7,140 validation windows (893 batches for batch size 8) are required. A global accumulator combines predictions/targets or sufficient moments over all validation windows before reporting MSE, RMSE, and CCC. Averaging batchwise CCC is generally **not equivalent** to the CCC of the pooled validation set, especially for low-variance windows. The new runner uses full-validation statistics for model selection. **This makes the evaluation consistent; it does not lower the intrinsic validation error.** [S5]

**(c) Stable parameter registration.** `FixedNoHistoryB2` explicitly registers the concatenation fusion projection before constructing the optimizer. The audit classifies this as a successful engineering fix/control. However, the supplied evidence does not isolate the historical causal impact of this fix on final accuracy; do not claim a measured MSE improvement without a paired before/after run. [S2, S5]

**(d) Proper time target.** The current adapter uses **final observed** `label_history[-1]` for recognition rather than `y[0]` (first future target), and the future slice starts immediately after the observation boundary. One checked validation sample and current source establish the contract; **older checkpoints may have used the previous adapter version**, so their provenance must be disclosed. [S4, S5]

**(e) History restriction.** All four methods in the unified runner set history/history-encoder disabled and pass `label_history=None` to temporal forward. This prevents privileged ground-truth emotional-history conditioning in the primary comparison, while retaining sensor history. Config files from older entrypoints may still enable ground-truth history; those experiments are **not** automatically comparable. [S5]

### 5.3 Why validation loss need not decrease monotonically

A model can be correctly trained while validation performance deteriorates. Selecting the best development checkpoint is a legitimate part of the evaluation protocol. The still-open questions are whether apparent overfitting is driven primarily by person-specific physiology, label distribution, model capacity, temporal smoothing, or data representation. None was causally proven. Multiple seeds and grouped folds are preferable to selecting settings on one difficult participant or endlessly tuning B2.

## 6. Problem C — Misleading apparent forecasting skill and trajectory flatlining

### 6.1 What pooled CCC can conceal

Pooled forecast CCC across all windows and all horizon steps measures agreement over **absolute future state levels**. A model that predicts almost the same value for each future step can obtain moderate pooled CCC if it tracks which recordings/participants are generally high or low on the scale. It need not anticipate **changes within the next 10 seconds**.

The dedicated B2 trajectory analysis therefore compared (i) actual future trajectories, (ii) model-predicted change from the first forecast step, and (iii) a **recognition-hold baseline** that repeats the model's **own predicted current VA** across future steps. This is input matched: a hold of the **true** last VA annotation would use information the no-history model does not receive. [S1, S4]

### 6.2 Concrete one-split results — job 9114

| Measure, held-out 21–25 | Valence | Arousal |
|---|---:|---:|
| True within-horizon change SD | **0.09164** | **0.06962** |
| Predicted within-horizon change SD | **0.00260** | **0.00206** |
| Predicted/true change-SD ratio | **2.84%** | **2.96%** |
| Within-horizon change CCC | **0.00116** | **0.00162** |
| Model forecast RMSE | 0.36358 | 0.35800 |
| Input-matched recognition-hold RMSE | 0.36724 | **0.34007** |

The original five-fold trajectory audit also reported mean change CCC about **0.0042** for valence and **0.0034** for arousal, with predicted-change variability typically around **4–5%** of true change variability. Mean **forecast minus recognition-hold MSE** was approximately **+0.000879 (valence)** and **+0.005168 (arousal)** across five folds; **positive means the learned forecast was worse than holding its own recognition estimate**. These are different analyses with different aggregation scopes and should not be combined as one run's metrics. [S4]

### 6.3 Interpretation and mechanism status

**Verified:** the tested model often emits near-constant future VA sequences. **Plausible mechanism, not established cause:** MSE-only optimization penalizes deviations from uncertain futures and may favor conditional mean trajectories, particularly with slow affect dynamics and limited predictive information. Decoder use of learned fixed-position queries allows differing horizons structurally but does **not** guarantee useful variation. The code is capable of outputting 20 values; the measured outputs fail the stronger test of accurate within-horizon change forecasting.

**Not solved:** recognition CCC is useful, but **genuine future-change forecasting cannot be claimed** on current B2 evidence. The thesis must report per-horizon errors, within-horizon change CCC/RMSE, predicted-versus-true change variance, model-recognition hold, and constant-mean baselines for **all four** methods.

## 7. Controlled intervention experiments — what improved, what did not

### 7.1 Dropout increased to 0.30 — job 9115

| Epoch | Train-mode MSE | Validation combined MSE |
|---|---:|---:|
| 1 | 0.33651 | 0.63354 |
| 2 | **0.13964** | **0.52598** |
| 3 | 0.07796 | 0.53653 |

The stable comparator had validation **0.499872**. Therefore this dropout ablation **worsened** combined MSE by **0.026108** (approximately **5.2%**) under the documented comparison, although arousal CCC improved on some reported metrics (dropout model forecast CCC **0.5880 V**, **0.6115 A**). These mixed effects are not a robust improvement. Different effective modules may honor dropout flags differently, and no repeat-seed causal attribution is established. Source artifacts: `runs/case_b2_dropout030/20261125_212223_866892/`. [S1]

### 7.2 Experimental change/delta loss (weight 10)

The delta pilot introduced extra supervision for temporal changes, in addition to the base MSE. The scientific goal was to increase sensitivity to future trajectories rather than just absolute state levels. These are **exploratory comparisons**, not validated primary protocol replacements.

| Development fold | Baseline combined validation MSE | Delta-pilot combined validation MSE | Interpretation |
|---|---:|---:|---|
| 3 | **0.370377** | 0.387699 | **Worse** aggregate validation MSE; paired trajectory metrics not established in supplied summary |
| 4 | 0.405114 | **0.375244** | Improved aggregate MSE in this pilot |
| 5 | 0.539588 | **0.527888** | Improved aggregate MSE in this pilot |

Reported future-change CCC in the paired diagnostic excerpts:

| Fold | Channel | Baseline change CCC | Delta-pilot change CCC |
|---|---|---:|---:|
| 4 | Valence | −0.00215 | **0.02961** |
| 4 | Arousal | −0.00068 | **0.05144** |
| 5 | Valence | 0.01270 | **0.04575** |
| 5 | Arousal | 0.01298 | **0.06251** |

The absolute change CCC scores remain **small**, even where they improve, and recognition-hold comparisons were mixed. Fold 3 overall MSE worsened. Thus it would be scientifically incorrect to claim that delta supervision **solved** forecasting or should replace the frozen primary MSE objective. Preserve its results as a sensitivity/ablation study. The precise delta-pilot job IDs and all source checkpoint hashes are **not available in the consolidated attached evidence**; retrieve them from original pilot logs before formal thesis attribution.

### 7.3 Best-checkpoint selection and cross-validation are methodological fixes, not cures

Selecting the lowest held-out development MSE mitigates the harm of continuing to train beyond the best epoch, but it does **not** make the model inherently robust to new participants. Five grouped folds reveal variability rather than magically reducing it. Such distinction is essential when describing “problem resolved”: **evaluation validity improved; predictive generalization itself remains open.**

## 8. Related four-method training and quantum engineering (avoid conflating projects)

The investigation expanded from B2 to fair four-method comparison after a source audit found legacy config/training differences. New `training/train_case_four_method_cv.py` enforces grouped splits, 120/20 time contract, eight channels, physiology-only history policy, equal primary MSE, full-validation selection and a gradient check. However, its supporting files and adapter were **not fully committed / hash-captured** at the 28 Nov audit. [S5]

The first all-method smoke attempt, **job 9389**, passed B1/B2 but failed B3/QSAL due to mixed CPU/CUDA tensors at the PennyLane `default.qubit` QNode boundary. A fix in `quantum/unified_pqc.py` explicitly moved input angles and trainable circuit parameters onto the CPU simulator as needed, then transferred differentiable output tensors back to the caller's device **without detaching gradients**. Isolated **job 9394** verified nonzero gradients for angles, `theta`, and `phi` on CPU and CUDA:

| Case | Angle gradient L1 | Theta gradient L1 | Phi gradient L1 |
|---|---:|---:|---:|
| CPU | 0.372665 | 0.229999 | 0.026778 |
| CUDA | 0.117312 | 0.065836 | 0.004743 |

Post-fix **job 9395** passed all method smoke probes with nonzero fusion gradients: B1 **10**, B2 **4**, B3 **24**, QSAL **13** fusion-gradient tensors. Those counts describe registered finite gradient tensors, **not relative gradient quality or scientific performance**. **Job 9399** B1 and **job 9550** B2 then completed unified Fold 1. B3/QSAL had no corresponding completed unified Fold 1 evidence at the audit cutoff. [S5]

**Separate earlier runtime-optimization study:** The already documented B3/QSAL work addressed repeated QNode dispatch (T=2 counts B3 **16→1**, QSAL **384→3**), backend/differentiation overhead and erroneous single-active-modality QSAL source propagation. One-epoch optimized job **8306** required **451 s B3** and **2,164 s QSAL** on a single A100 80GB with the real 28,560/7,140 CASE workloads. Those results establish bounded engineering feasibility in their historical configuration; they **do not** certify current unified-runner three-epoch learning or measured full-epoch reference-to-optimized speedup. Full detail, benchmarks and caveats belong in [S6].

## 9. Frozen CASE-V1 preprocessing: findings, caveats and what is **not** a blocker

The 28 Nov preprocessing audit traced: `CaseAuthorPipeline` (unit conversion) → `CaseInterpolator` (1-ms physiological grid / 50-ms annotation grid) → `CaseHarmonizer` (direct `np.interp` at 500-ms intervals) → `SubjectNormalizer` (full-subject mean/std) → label scaling → window export. Existing NPZ samples contain **normalized resampled channel amplitudes**, not validated high-frequency ECG/PPG/EMG morphological features. [S3, S4]

**Known limitations:** 2 Hz has Nyquist 1 Hz; no explicit anti-alias filtering is shown; fast ECG/BVP/EMG information cannot be faithfully represented in current waveforms; the magnitude of performance loss is not quantified. Full-subject normalization uses later portions of a person's recording, so CASE-V1 is **retrospective**, not a strict online-causal sensor pipeline. Neither issue is proven responsible for B2's gap. **Frozen research decision:** retain existing CASE-V1 datasets/checkpoints and report limitations; **do not regenerate the primary dataset**. A high-resolution **CASE-V2** and causal normalization are optional, separately labeled future ablations. Participants 26–30 must not be used in development. [S3, S4]

## 10. Current issue-resolution matrix

| Issue / research question | Observed cause or verified mechanism | Fix or action | End-of-record status |
|---|---|---|---|
| Privileged emotional-history input | Legacy standard config permits `source: ground_truth` | Unified runner disables history and history encoder; explicit no-history assertions | **CONTROLLED in primary unified protocol**; predicted-history variant open |
| Recognition timestamp mismatch | Committed/legacy adapter selects `y[0]` rather than last observed `label_history[-1]` | Working adapter selects final observed label; temporal sample check passed | **CLOSED in current working tree**; earlier checkpoint provenance uncertain |
| Validation metric inconsistency risk | Legacy code had differing metric/loss pathways | Four-term MSE objective, global full-validation moments, best combined-MSE checkpoint | **IMPLEMENTED/VERIFIED for unified runner** |
| B2 concat projection registration | Projection needed registration prior to optimizer setup | `FixedNoHistoryB2` explicit registration | **IMPLEMENTED/SMOKE-TESTED**, performance attribution not isolated |
| Subject-generalization gap | Train/validation gap 9.715 on job 9114; fold variance | Grouped CV, full eval, participant metrics; dropout pilot | **OPEN: measured but not solved** |
| Validation loss worsening | Job 9550 val 0.734507 → 0.828997 while train falls | Best epoch selection and diagnostics | **OPEN: safe checkpointing, not cured** |
| Nearly flat forecasts | Predicted delta SD ~3% of truth (job 9114), CCC ~0 | Trajectory diagnostics, hold baseline, delta-loss pilot | **OPEN: delta loss only partially improved motion** |
| Low-rate direct-physiology representation | Current source uses direct 2-Hz interpolation without explicit anti-aliasing | Frozen V1 with limitation disclosure | **ACKNOWLEDGED, NOT FIXED, nonblocking for V1** |
| Whole-subject normalization | Uses all subject-time points for mean/std | Frozen retrospective V1 | **ACKNOWLEDGED, NOT CAUSAL ONLINE** |
| B3/QSAL device mismatch | CPU PennyLane circuit mixed with CUDA tensors | Differentiable CPU bridge | **FIXED**, jobs 9394/9395 |
| QSAL source-propagation issue | Earlier optimization record identified only one active modality | Updated routing for all eight modalities, independent Q/K/V PQCs | **CORRECTED in audited current implementation** |
| Complete four-method comparison | B3/QSAL only smoke-tested in unified protocol | Freeze provenance, benchmark T=120, bounded matched pilots, grouped CV | **OPEN** |

## 11. Proposed thesis methods/results layout

**Methods: CASE-V1 representation and validation protocol.** Describe the eight modalities, 2 Hz / 60-s history, 10-s horizon, last-observed recognition target, retrospective subject normalization, overlap of video stimuli, grouped participants 1–25 and sealed 26–30. Define loss and CCC aggregation exactly, the no-emotion-history policy, and checkpoint selection. Avoid implying physiological 1000-Hz morphology survives in current inputs.

**Results A: Generalization.** Present the inference-mode train/held-out comparison (job 9114), participant table and five-fold B2 MSE/CCC. Explain why sample windows are correlated and fold-level variance matters.

**Results B: Training dynamics.** Plot job 9550 training/validation curves and compare with B1 job 9399 under the same preliminary protocol. Emphasize minimum-validation selection, not final-epoch training MSE.

**Results C: Forecasting is not necessarily temporal prediction.** Report pooled CCC alongside within-horizon delta CCC, delta SD ratios, per-horizon error and input-matched recognition hold; explicitly discuss the negative result.

**Results D: Controlled interventions.** Describe dropout 0.30 (job 9115), delta-loss pilot folds 3–5, and reasons these were not adopted as a universally successful fix.

**Implementation / engineering appendix.** Explain target-index correction, MSE aggregation, concat parameter registration, no-history guard, quantum CPU bridge and QSAL routing; distinguish measured speedups from call-count reduction (see separate B3/QSAL report).

**Discussion / limitations.** Source revision uncertainty; early overfit; same stimuli across subjects; retrospective full-subject normalization; 2-Hz aliasing; insufficient repeated seeds; no verified causal predicted-emotion history branch; incomplete four-method benchmark. Keep the separate OMG-Emotion Phase 2 out of CASE-V1 performance claims.

### 11.1 Suggested thesis-ready wording (adapt, do not copy uncritically)

> “Under participant-grouped evaluation on the CASE development cohort, the concatenation-fusion baseline exhibited a marked discrepancy between training-set and held-out-participant performance. For the same epoch-2 checkpoint, inference-mode combined MSE increased from 0.05145 on 20 training participants to 0.49987 on five disjoint validation participants, a 9.72-fold ratio. Across five grouped development folds, the best combined validation MSE was 0.5160 ± 0.1424 (mean ± sample SD), indicating substantial between-group variability. These findings quantify a generalization limitation but do not uniquely identify its origin.”

> “Although pooled future valence/arousal CCC was moderate, trajectory-specific diagnostics showed nearly constant horizon predictions. In a held-out-subject evaluation, predicted change variability was only approximately 2.8–3.0% of observed future-change variability and within-horizon change CCC was approximately 0.001–0.002. The input-matched recognition-hold baseline outperformed the learned arousal forecast in RMSE. Consequently, absolute-state agreement was not interpreted as evidence of reliable anticipation of future emotional changes.”

> “The engineering investigation distinguished reproducibility and evaluation corrections from predictive improvements. We enforced the final-observed recognition target, excluded privileged ground-truth emotional history from the primary physiological-only condition, used full-validation global metrics and minimum-validation-MSE checkpoint selection, and verified differentiable fusion gradients. These steps improved the validity and reproducibility of the experiment but did not establish a causal remedy for the measured generalization gap or near-flat forecast trajectories.”

## 12. Remaining plan and explicit stopping criteria

1. **Freeze exact source provenance:** commit or immutably snapshot verified adapter/runner, wrappers, fusion/quantum sources, manifest, environment and source hashes; preserve old experiments as separate provenance classes. The 28 Nov readiness audit says the four-method runner and support files are largely untracked. [S5]
2. **Bounded B3/QSAL feasibility:** T=120 forward/backward runtime profile, then explicitly authorized 1-epoch real-CASE Fold 1 pilot; archive times, gradient health, checkpoint and full validation. This avoids uncontrolled resource consumption. [S5]
3. **Common meaningful-learning evaluation:** generic four-method evaluator; report training-fold-mean recognition baseline, model-recognition-hold future baseline, global CCC, per-horizon MSE, delta CCC/RMSE and participant-level metrics. Use only training subjects to estimate train-fold mean; do not fit a validation-subject mean and call it a predictive baseline. [S5]
4. **Fair benchmark:** matched four-method Fold 1 followed by five grouped folds, with frozen seed/budget and explicit repeat-seed or convergence sensitivity. Three epochs is a preliminary fixed compute budget, **not** converged architectural superiority. [S5]
5. **Targeted ablations only after benchmarks:** predicted-VA history (causal), trajectory-aware loss, richer CASE-V2 physiological features or causal normalization as **separate** studies with explicit protocol IDs. No endless unstructured B2 tuning and no access to test subjects 26–30.

## 13. Research questions remaining open

- How much of the transfer gap is attributable to inter-person physiology, participant label distributions, model capacity, window correlation or processing choices? **Not isolated.**
- Would a causal predicted-VA-history GRU improve unseen-person metrics versus physiology alone? **Not tested.**
- Does a trajectory-aware objective outperform recognition hold **consistently across folds and seeds**, without sacrificing calibration and aggregate MSE? **Not established.**
- Can B1/B3/QSAL achieve better genuine future-change prediction under the identical CASE-V1 protocol? **Awaiting matched evaluations.**
- Will high-resolution CASE-V2 physiological features or causal normalization materially change these conclusions? **Optional future experiments, not prerequisites for V1.**

## 14. Sources and artifact locations for verification

The following references identify the underlying project documents and reproducible files. They should be archived with the thesis research package; this Markdown file is a *secondary synthesis*, not a substitute for logs or raw JSON.

| ID | Record / artifact | Key support |
|---|---|---|
| **S1** | `docs/research/CASE_B2_scientific_audit_2026-11-25.md` (earlier supplied copy: `case_b2_audit_package/CASE_B2_scientific_audit_2026-11-25.md`) | Job 9114 inference-mode gap, participant table, job 9115 dropout ablation, stimulus overlap |
| **S2** | `training/train_case_b2_fixed_no_history.py`, `training/train_case_b2_fixed_mse_safe.py`, `training/train_case_b2_grouped_cv.py` | Fixed no-history model, global combined MSE/CCC, grouped CV |
| **S3** | `docs/audits/CASE_Physiological_Preprocessing_Investigation_2026-11-28.md` | 2-Hz interpolation, absent explicit anti-alias, retrospective normalization, frozen CASE-V1 decision |
| **S4** | `docs/audits/CASE_Phase1_Temporal_and_Preprocessing_Audit_2026-11-28.md` | Verified 120/20 boundary and last-observed recognition, five-fold trajectory result summary, test-seal protocol |
| **S5** | `docs/audits/CASE_V1_Four_Method_Benchmark_Readiness_2026-11-28.md` | Unified B1/B2 runs and source caveats, quantum pilots, frozen hyperparameters, missing hashes |
| **S6** | `docs/B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md` and `docs/B3_QSAL_Runtime_Optimisation_Technical_Record.md` | QNode batching, device/backend profiling, job 8306 and limitations |
| **S7** | `runs/case_b2_cv_folds/20261126/fold_manifest.json` | Five-fold development subject manifest; SHA-256 above |
| **S8** | `runs/case_b2_grouped_cv_summary/20261126/cross_validation_report.md` | Per-fold checkpoint selection, original B2 mean/SD and CCC |
| **S9** | `runs/case_b2_grouped_cv_trajectory/20261126/trajectory_report.md`, `trajectory_by_subject.csv` | Recognition-hold comparison, true/predicted trajectory-delta metrics |
| **S10** | `runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/{summary.json,protocol.json,config_used.json,best.pt}` | Job 9399 B1 unified baseline |
| **S11** | `runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/{summary.json,protocol.json,config_used.json,best.pt}` | Job 9550 B2 unified baseline |
| **S12** | `slurm/case_4m_smoke_9395_{0,1,2,3}.out`, `slurm/case_4m_cv_9399.out`, `slurm/case_4m_cv_9550.out` | Smoke and full train/validation console evidence |
| **S13** | `tools/diagnostics/evaluate_case_b2_subject_generalization.py`, `tools/diagnostics/evaluate_case_b2_grouped_cv_trajectories.py`, `tools/diagnostics/evaluate_case_b2_delta_pilot.py` | Reusable diagnostic logic; delta tool is fold-specific |
| **S14** | `configs/experiments/case_b2_no_history.json`, `training/train_case_four_method_cv.py`, `datasets/adapters/case_training_adapter.py` | History-disabled configuration and current recognition-target logic |
| **S15** | `tools/diagnostics/test_pqc_device_bridge.py`, `quantum/unified_pqc.py` | Differentiable CPU/CUDA quantum bridge test |

### Archival checklist for final thesis

- [ ] Export original stdout and stderr for jobs **9114, 9115, 9389, 9394, 9395, 9399, 9550** and all original grouped-CV/delta-pilot SLURM jobs; label missing IDs as missing until recovered.
- [ ] Export exact 5-fold B2 result JSON and trajectory CSV; recalculate numeric summary from those files.
- [ ] Capture current adapter/runner Git commit and dirty diff; separate checkpoint generation date from source-audit date.
- [ ] Verify delta-pilot Fold 3/4/5 figures against original JSON/CSV and record actual pilot job IDs.
- [ ] Capture seed/config/optimizer/scheduler/parameter count and hyperparameter differences for each experimental comparison.
- [ ] Preserve CASE-V1 NPZ hashes and fold-manifest SHA-256; confirm sealed test never entered a diagnostic.
- [ ] Create figure-ready train/validation curves and per-subject/forecast-horizon plots from the archived machine-readable outputs rather than copying rounded table values.
- [ ] Do not frame verified evaluation corrections as measured accuracy improvements unless paired causal before/after experiments exist.
- [ ] Clearly distinguish physiology-only inference from historical oracle-VA history and future predicted-history ablations.

---

**Document control statement:** This record synthesizes experimental logs and audits available up to 28 November 2026. It reports observed failures and engineering corrections separately. Claims about generalization mechanisms, superior quantum fusion, real-time deployment and reliable emotional trajectory anticipation require additional controlled evidence and are **not** established by the current results.

---

# 15. Dated amendment — 29–30 November 2026: matched four-method evaluation and forecasting recovery investigations

**Amendment date / updated evidence cutoff:** 30 November 2026. **Status:** completed experiments and read-only evaluations reported in the HPC outputs supplied in this research conversation. **This amendment supersedes any older *status* or *next-step* wording in §§1, 3, 8, 10–14 where the 28 November snapshot stated that B3/QSAL full Fold 1 training or four-method forecasting evaluation had not yet been completed.** The earlier tables, methods, historical cutoff, and associated caveats have intentionally been retained, not retroactively rewritten. Where a number differs, first identify the checkpoint, fold, sample population, model-input protocol and date; do not overwrite a historical result with a different experiment.

## 15.1 At-a-glance decision and issue matrix (as of 30 Nov)

| Question | Evidence-based status | What is *not* demonstrated |
|---|---|---|
| Leakage-safe CASE-V1 H0 development benchmark | **VERIFIED** for reported matched Fold 1 runs: 20 training / five held-out validation subjects, 120 physiology steps, 20 future steps, label-history branches disabled, full validation | Fully causal online deployment; raw-recording time synchronization |
| Validation metric / checkpoint correctness | **VERIFIED:** independent inference-mode full validation reproduces the four saved best MSEs; residual B2 best-checkpoint MSE also reproduced | That high validation error is fixed |
| High train-to-validation generalization gap | **MEASURED; OPEN:** large on every method | A unique causal explanation, or model superiority across all five folds |
| Future absolute-level prediction | **PARTIAL:** moderate pooled recognition/forecast CCC for B1–B3; lower for QSAL | Anticipation of emotion changes |
| Ten-second dynamic forecasting | **UNSOLVED:** change CCC ≈ 0 and predicted future motion severely suppressed in all four H0 models | That prediction is mathematically or physiologically impossible |
| Architecture can generate changing outputs | **POSITIVE CONTROL PASSED** on simple synthetic trajectories, including held-out synthetic parameter combinations | Generalization to biological signals or real emotional changes |
| Residual forecasting as a remedy | **TESTED AND NOT SUPPORTED** for genuine dynamic skill in H0 Fold 1; tiny total-MSE improvement accompanied by flatter trajectories | That all residual designs, change objectives or forecast horizons will fail |
| Simple physiology→future-change signal | **WEAK:** ridge dynamic feature probe yielded at most +3.6% over zero-change on this fold (10-s arousal) | A reliable transferable predictor or proof of information-theoretic impossibility |
| Original B2 five-fold grouped CV | **COMPLETED EARLIER**, §§4/7 and the separate B2 record | Equivalence to matched four-method five-fold study |
| **Matched B1/B2/B3/QSAL five-fold CV** | **ONLY FOLD 1 COMPLETE** | Stable ranking and final thesis-wide comparisons |
| CASE raw temporal alignment / preprocessing | **INTERNAL window slicing checked; raw signal–annotation timing remains an OPEN audit question** | A proven time-lag bug; avoid shifting labels until audited |
| Subjects 26–30 | **SEALED** according to supplied protocols and logs | Final held-out test performance |

**Scientific conclusion:** The current study has *solved evaluation-protocol consistency and several implementation faults*, and has *quantified* the generalization and forecasting failures. It has **not** solved unseen-person predictive transfer or demonstrated usable 10-s future-change skill. Stop treating lower pooled future-level MSE/CCC as sufficient evidence for trajectory forecasting.

## 15.2 Matched four-method Fold 1: complete training and full generalization evaluation

### Protocol and checkpoint identity

Development Fold 1 is **train subjects 6–25**, **validation subjects 1–5**, 160/40 CASE NPZ recordings, **28,560/7,140** overlapping windows. All four models used the same `runs/case_b2_cv_folds/20261126/fold_01` root, history-annotation inputs disabled (`history.enabled=false`, `history_encoder.enabled=false`), `loss.method=mse_only`, three epochs, batch size 8, LR 1e-4, weight decay 1e-4, seed 42, best *full-validation* combined four-term MSE checkpoint. These are **preliminary fixed-budget** results, not converged matched-compute proof. They preserve the eight physiological channels and the 60-s → 10-s task.

| Architecture | Selected epoch | Train combined MSE (`eval()`) | Val combined MSE (`eval()`) | Val−train | Val/train | Saved checkpoint directory |
|---|---:|---:|---:|---:|---:|---|
| B1 classical self-attention | 3 | 0.046124 | 0.731310 | 0.685187 | 15.855 | `runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/` |
| B2 concatenation fusion | 1 | 0.126498 | 0.734507 | 0.608009 | 5.806 | `runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/` |
| B3 parameterized quantum fusion | 1 | 0.197332 | **0.680328** | **0.482996** | 3.448 | `runs/case_four_method_cv/b3/fold_01/20261129_155125_017826/` |
| QSAL quantum self-attention | 1 | 0.236632 | 0.880709 | 0.644077 | 3.722 | `runs/case_four_method_cv/qsal/fold_01/20261129_161338_193989/` |

**Evidence:** four `summary.json`/`config_used.json`/`protocol.json`/`best.pt` directories above; independent four-method evaluation in `runs/case_four_method_cv/generalization/` and console logs `slurm/case_four_eval_9673_{1,2,3,4}.out`. The full evaluation array was **job 9673** (task logs report individual step/job IDs 9674/9675/9676/9673 in JSON filenames). Prior smoke array **job 9669** covered two batches (16 windows) per model and must **not** be presented as a generalization result. Reported checkpoint-fidelity test: all four validation scores agree with saved best-checkpoint MSE to the printed precision (`fidelity_difference=0.0`); residual B2 also agrees at ≲3×10⁻¹¹.

**Interpretation:** B3 has the **lowest full Fold 1 validation MSE** (0.680328) in this matched short-budget comparison; this is **not** proof of overall quantum superiority. B1 fits training subjects most closely but has the highest validation/train ratio. Ratios depend on both numerator and denominator and are not directly an architecture robustness ranking. The participant level remains the relevant independent unit: the 7,140 overlapping windows and familiar stimulus videos do not constitute 7,140 independent people/trials. Note the historical original-B2 five-fold results in §4.3 used different individual runs and should **not** be combined with this matched four-method Fold 1 table.

### Held-out participants: pooled level agreement, not dynamic anticipation

| Method | Recognition CCC, V | Recognition CCC, A | Future level CCC, V | Future level CCC, A | Recognition prediction SD, V/A | True recognition SD, V/A |
|---|---:|---:|---:|---:|---|---|
| B1 | 0.553 | 0.556 | 0.563 | 0.545 | 0.3766 / 0.3627 | 0.5355 / 0.4861 |
| B2 | 0.534 | 0.483 | 0.537 | 0.485 | 0.3521 / 0.2646 | 0.5355 / 0.4861 |
| B3 | 0.561 | **0.578** | 0.526 | 0.532 | 0.3764 / 0.3192 | 0.5355 / 0.4861 |
| QSAL | 0.369 | 0.372 | 0.361 | 0.344 | 0.2561 / 0.2348 | 0.5355 / 0.4861 |

Recognition outputs contain some cross-window information but are less variable than true recognition labels. Future-level CCC can remain moderate even if each individual 20-step predicted trajectory is almost constant; **do not conflate level CCC with change CCC**.

## 15.3 Four-method forecast dynamics and recognition-hold test — fully evaluated

The evaluator computes for each window and affect channel `pred_future[:,k] − pred_future[:,0]` and its target analogue for steps 2…20; it also repeats the **model's own predicted current VA** to construct the H0-compatible *recognition-hold* baseline. This is different from repeating annotated `y_t` or `y_(t−1)`, which is a privileged oracle diagnostic for H0. The forecast MSE and hold MSE below are evaluated on the *same* 7,140 held-out windows.

| Model | V forecast MSE | V rec-hold MSE | A forecast MSE | A rec-hold MSE | Future-change CCC V/A | Predicted future-change SD V/A |
|---|---:|---:|---:|---:|---|---|
| B1 | 0.195175 | 0.195527 | 0.177010 | **0.170365** | 0.008156 / 0.001995 | 0.004223 / 0.003971 |
| B2 | 0.220075 | **0.200209** | **0.160799** | 0.161706 | −0.000322 / −0.000056 | 0.002628 / 0.002478 |
| B3 | 0.193822 | **0.193603** | 0.154218 | **0.146737** | −0.000010 / 0.000320 | 0.000617 / 0.000750 |
| QSAL | **0.248484** | 0.250491 | 0.197194 | **0.192524** | 0.000350 / −0.000252 | 0.000466 / 0.000529 |

Truth future-change SD is **0.069787** valence and **0.098752** arousal for this diagnostic. Thus predicted change SD is approximately **6.05% / 4.02%** of truth for B1, **3.77% / 2.51%** B2, **0.88% / 0.76%** B3, and **0.67% / 0.54%** QSAL (V/A). Change CCCs are all near zero; small positive CCCs at this scale do not demonstrate useful change skill. Forecasting beats recognition hold only in **three of eight** model×channel MSE comparisons, by small margins. **B3's Fold 1 advantage is overall level-MSE performance, not evidence that it anticipates emotion transitions.**

**Reproducibility:** `tools/diagnostics/evaluate_case_four_method_generalization.py`, `evaluation/case_trajectory_metrics.py`, and `runs/case_four_method_cv/generalization/{b1,b2,b3,qsal}_fold01_full_*.json`. The four-method evaluator is a minimal extension of the earlier B2 subject-generalization script: model chosen via `training.train_case_four_method_cv.make_model`, strict checkpoint load, H0 assertions, batch-inference, per-participant measures and horizon diagnostics. This is a read-only audit; source and checkpoint hashes should be archived before thesis submission.

## 15.4 CASE ground-truth temporal dynamics: source of the persistence challenge

The existing target-only `tools/diagnostics/analyze_case_forecast_dynamics.py` was inspected and rerun **without model training**. Its Fold 1 reports (`runs/case_forecast_dynamics/fold_01_20261128T192834_980460Z/` and repeated `fold_01_20261129T222740_465341Z/`) agree on the following held-out numbers:

| Reference, using annotated previous/current VA | Valence forecast MSE | Arousal forecast MSE | Availability to H0 model |
|---|---:|---:|---|
| `lagged_persistence`: repeat **true** `y_(t−1)` | **0.005890** | **0.012377** | **Not available** at H0 inference; oracle/history diagnostic |
| `lagged_linear`: extrapolate past annotated step increment | 0.063513 | 0.096262 | **Not available** at H0 inference |
| `current_persistence_privileged`: repeat true `y_t` | 0.005373 | 0.011091 | **Not available** at H0 inference |

Per-step consecutive absolute true change averages **0.004297 V / 0.005188 A**. Endpoint absolute future change exceeds **0.10** for **21.62% V / 21.05% A** of windows; 10-second dynamics are *not* identically zero. Endpoint-change SD is 0.099472 V / 0.139759 A. Thus persistence is a very strong *annotation-access oracle*, yet a meaningful minority of windows contains larger transitions. Linear extrapolation is far worse than persistence; this does not exclude nonlinear or physiology-driven predictive structure. Do **not** compare these oracle MSEs to physiological H0 forecasts as if both receive identical inputs.

## 15.5 Synthetic temporal-model capability tests — positive controls, not clinical or CASE performance

Both tests used `models/temporal/transformer_ed.py`, a one-layer encoder and one-layer decoder, dimension 32, no label-history input, a separate 2-value output head, and CPU training. The shared `TransformerEncoderDecoder` has **20 individually learned forecast query tokens in the production CASE setting** (test horizon differs) and copying them across the batch via `.unsqueeze(0).expand(B,-1,-1)` is not itself a bug. The production model's historical physiology input is position-encoded; independent decoder queries permit different horizon outputs.

| Test | Source and intervention | Observed result | What it establishes / does not establish |
|---|---|---|---|
| Fixed repeated non-flat synthetic line | `tests/diagnostics/test_temporal_synthetic_forecasting.py`; 300 optimizer updates | Final MSE printed **0.00000000**; endpoint-change error ≈ **0.00000006**; **PASS** | Can *memorize* a changing sequence; does not establish conditioning on input |
| Multiple slopes/offsets with held-out combinations | `tests/diagnostics/test_temporal_conditional_forecasting.py`; 500 updates, N=128, ~96 train / 32 test trajectories | Held-out forecast MSE **0.000020** versus last-input-value persistence **0.017115**; change MAE **0.002362**; **PASS** | Can use structured synthetic history to predict unseen simple trends; not proof of CASE predictability |

**Decision:** Do not call the shared decoder inherently incapable of change forecasts. Its near-flat CASE behavior may instead reflect the available signal, dataset preprocessing/alignment, optimization, and/or the objective. A synthetic pass does not prove that the *full eight-modality production wrappers* exploit physiological temporal information correctly.

## 15.6 H0 residual B2: new architecture ablation, completed and negative for change forecasting

**Scientific question:** Will explicit modeling of future changes relative to the model's **own current recognition estimate**, under the same H0 inputs and standard four-term MSE objective, avoid a flat future trajectory?

**Change from H0 B2:** `training/case_b2_residual_h0.py` defines `ResidualNoHistoryB2(FixedNoHistoryB2)`, with:

```python
out = super().forward(batch)
for name in ('valence', 'arousal'):
    current = out['recognition']['continuous'][name]     # [B] model output, not true label
    delta = out['forecasting']['continuous'][name]       # [B,20] decoder raw output
    out['forecasting']['continuous'][name] = current[:, None] + delta
return out
```

This is **output reparameterization**, *not* the earlier additional delta-loss experiments. The earlier Fold 1 H1 `train_case_b2_delta_cv.py` uses **privileged annotated history**, so it must **not** be equated to an H0 residual test. B2's original fusion projection fix and the rest of the model are retained; all existing checkpoint paths were left intact. The pilot has the same Fold 1 split, 3 epochs, batch 8, LR 1e-4, weight decay 1e-4, seed 42, H0 guards and full-validation best-checkpoint selection.

**Artifacts and execution:**

- Source: `training/case_b2_residual_h0.py`, `training/train_case_b2_residual_cv.py`; independent evaluation wrapper `tools/diagnostics/evaluate_case_b2_residual_generalization.py`.
- Preflight and `py_compile`: **PASS**, no GPU/model construction during default preflight.
- Initial direct interactive `srun --partition=gpu` was rejected by the cluster's interactive-job policy: **scheduler submission issue, not a model failure**. GPU work switched to SLURM `sbatch`.
- GPU smoke **job 9728**: 28,560/7,140 windows indexed; forward/backward passed; **270 registered parameter groups/parameters as reported by logger** and **four fusion-gradient tensors**; saved `runs/case_b2_residual_h0/smoke/b2_fold_01.json`. The logged count must not be interpreted as total scalar parameter count.
- Full three-epoch GPU train **job 9729**: `slurm/b2_res_train_9729.out`; selected **epoch 1**, checkpoint `runs/case_b2_residual_h0/b2/fold_01/20261130_104214_011295/best.pt`.
- Full inference-only train/validation evaluation **job 9735**, log `slurm/b2_res_eval_9735.out`, result `runs/case_b2_residual_h0/residual_fold01_generalization.json`; best validation combined MSE reproduced **0.72842503261**.

| Epoch | Train-mode combined loss | Full validation combined MSE | Interpretation |
|---|---:|---:|---|
| 1 | 0.2618 | **0.728425** | Best checkpoint |
| 2 | 0.0887 | 0.782182 | Validation worsens while training improves |
| 3 | 0.0527 | 0.770968 | Still worse than epoch 1 |

**Best-checkpoint inference-mode comparison:**

| Metric | Original B2 H0 Fold 1 | Residual B2 H0 Fold 1 |
|---|---:|---:|
| Train combined MSE (`eval()`) | 0.126498 | **0.090508** |
| Validation combined MSE (`eval()`) | 0.734507 | **0.728425** |
| Val−train combined MSE | 0.608009 | 0.637917 |
| Val/train ratio | 5.806 | 8.048 |
| Forecast valence MSE | 0.220075 | 0.209834 |
| Forecast arousal MSE | 0.160799 | 0.159295 |
| Residual model's recognition-hold valence MSE | — | **0.209498** |
| Residual model's recognition-hold arousal MSE | — | **0.158040** |
| Valence future-change CCC | −0.000322 | 0.000028 |
| Arousal future-change CCC | −0.000056 | −0.000004 |
| Predicted future-change SD, V | 0.002628 | **0.000194** |
| Predicted future-change SD, A | 0.002478 | **0.000098** |

Combined MSE improves by **0.006082**, roughly **0.83%** relative to the original B2, without evidence of repeat-seed significance. This difference is **not** evidence of successful dynamic forecasting. The residual pilot has a larger absolute generalization gap and higher val/train ratio than B2, and is **even flatter** across forecast steps. The new forecast loses to **its own recognition hold** in both channels (V 0.209834 > 0.209498; A 0.159295 > 0.158040). **Decision: mark the specific `recognition + decoder residual`, H0, MSE-only Fold 1 pilot as unsuccessful for forecasting dynamics; do not repeat it unchanged.** Do not generalize this negative result to every conceivable residual architecture or loss.

## 15.7 Physiology-only future-change feasibility probes: Ridge and within-window features

**Question:** Can a simple predictor, without access to any historical or current annotated VA, recover `delta y_(t+k) = y_(t+k) − y_t` on unseen CASE participants? Here *true* `y_t` is used **only to form the training/evaluation change target**, not as a feature or an inference-time baseline accessible to H0.

**Implemented scripts:**

- `tools/diagnostics/probe_case_physio_future_change.py` (first feasibility experiment; SLURM **job 9749**; output `runs/case_forecast_feasibility/fold01_physio_ridge.json`).
- `tools/diagnostics/probe_case_physio_dynamic_ablation.py` (feature ablation; log `slurm/case_change_probe_9911.out`; output `runs/case_forecast_feasibility/fold01_physio_dynamic_ablation.json`; **job 9911** is identifiable from the filename). The derivative SLURM launcher retained the *original* `case_change_probe_%j.out` naming; prevent log/output confusion in future trials.

**Protocol:** same participant-disjoint Fold 1, but a **stride-10 subsample** of the window index: **2,856 train and 714 validation** windows; no sealed subjects; eight physiological channels; hand-built statistics; train-only feature standardization; a fixed **ridge penalty α=100**; comparisons to an always-zero-change prediction. This is a **screening probe**, not a full-window, optimized, or statistically powered deep-model comparison. `original_48` comprises six per-channel statistics; `within_window_dynamic_32` comprises four per-channel features emphasizing variability and within-history changes. Outputs are single-horizon deltas at 2/5/10 s, **not** 20-step learned trajectories. A zero-delta predictor uses no emotion label at inference, although translating a delta back into an absolute-state forecast would still require an estimate of current state.

**Primary Ridge/feature-ablation held-out results (MSE improvement is 1 − model_delta_MSE / zero_delta_MSE):**

| Horizon | Channel | Zero-change MSE | 48-feature MSE | 48-feature improvement | Dynamic-32 MSE | Dynamic-32 improvement | Dynamic-32 change CCC |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 s | Valence | 0.001967 | 0.002034 | **−3.4%** | 0.002046 | **−4.0%** | 0.0160 |
| 2 s | Arousal | 0.004823 | 0.004862 | **−0.8%** | 0.004811 | **+0.3%** | 0.0114 |
| 5 s | Valence | 0.004856 | 0.004848 | **+0.2%** | 0.004855 | **~0.0%** | 0.0287 |
| 5 s | Arousal | 0.011780 | 0.011547 | **+2.0%** | 0.011437 | **+2.9%** | 0.0454 |
| 10 s | Valence | 0.010477 | 0.010503 | **−0.2%** | 0.010458 | **+0.2%** | 0.0421 |
| 10 s | Arousal | 0.023002 | 0.022388 | **+2.7%** | 0.022184 | **+3.6%** | 0.0593 |

**Generalization diagnostic:** Ridge training-versus-validation MSE in the 48-feature run, for 10-s arousal, was **0.011288 vs 0.022388**. For 10-s valence it was **0.014411 vs 0.010503**, showing that train and validation difficulty also varies by channel; a single aggregate train/val ratio is not a universal proof of overfitting. In most of these simple probes, even the training MSE remains appreciable, indicating limited explanation by the chosen linear features, not necessarily a failure of a large-capacity nonlinear learner. The predicted change variance remains much smaller than target variance. Example 10-s dynamic arousal CCC **0.0593** is weak, not a usable forecasting result.

**Decision:** Dynamic features marginally improve arousal generalization relative to these linear summaries, but do not rescue valence or robust future-change estimation. **Do not rerun this exact `alpha=100`, stride-10, 48-vs-32-feature study as though it is new.** The experimental evidence does **not** establish physiological non-predictability: it tests only specified features, a single regularizer, one fold, one seed/method class and limited horizons.

## 15.8 Alignment hypothesis: audit pending; no timing correction authorized yet

After the negative forecasting probes, an alternative hypothesis was raised: **physiological response latency, subjective annotation delay, or misalignment introduced during retrospective resampling** could affect correspondence between current physiology and future VA changes. This is a **hypothesis**, not a found defect.

The repository filename/keyword scan located:

- `datasets/preprocessing/case_author_pipeline.py`, `case_interpolator.py`, `case_harmonizer.py`, `case_segment_extractor.py`, `case_label_generator.py`.
- `datasets/adapters/case_training_adapter.py`, `datasets/wrappers/case_training_dataset.py`, `datasets/loaders/case_loader.py`.
- Existing temporal and preprocessing audits cited earlier as [S3, S4].

The earlier audit verified *internal* CASE-V1 window indices and one recognition/future-boundary sample. It did **not** establish raw physiology-vs-annotation synchronization or the true sensor/label processing latency. **Status: not audited sufficiently; no proven offset, and no label shift/re-export has been performed.** Proposed next safe action: review the complete harmonizer, segment extractor, adapter and training wrapper alongside raw timestamp provenance; verify sampling grids, interpolation offsets, label delay conventions and window end times. If a credible offset is found, design an **isolated development-only lag sensitivity study**, with lag chosen inside the training/development protocol rather than selected using the sealed test; treat any retimed dataset as a distinct protocol, not a silent CASE-V1 replacement.

## 15.9 Experiment duplication-prevention ledger (consult before launching new work)

| Already attempted | Context/protocol | Outcome or constraint | Repeat policy |
|---|---|---|---|
| More dropout (`0.30`) | Earlier B2 split | MSE worsened versus stable checkpoint; §7.1 | **Do not repeat unchanged** |
| Original grouped five-fold B2 | Historical H0-only grouped CV | Fold-wise B2 generalization documented in §4.3 | Reuse artifacts; do not mislabel as new four-method CV |
| Privileged H1 annotation-history B2 | Earlier separate history study | Large level-MSE gain, but oracle annotations; separate history-status MD | Do not present as deployment-compatible H0 solution |
| H1 delta-loss λ=10 | Fold 1 / historical development folds | Mixed or negative meaningful motion, near-zero change CCC; §7.2 and separate B2 history-status record | Do not simply rerun λ=10 unchanged |
| H2 causal teacher/cache and eligible-window experiments | Historical B2 history-status record | 9,937/2,485 eligible windows, validation cache and weak change tracking; **final teacher outcome not supplied here** | Retrieve final teacher artifact first; do not claim H2 student outcome |
| Four matched H0 Fold 1 models | B1/B2/B3/QSAL, 3 epochs, 28,560/7,140 | All completed; B3 lowest level-MSE, no change skill | Do not retrain Fold 1 unchanged |
| Full four-method generalization + trajectory eval | Job 9673 | Exact checkpoint MSE fidelity; change CCC near 0 | Reuse full reports; extend *analysis* without GPU rerun |
| Static synthetic Transformer test | Fixed repeated line | Positive memorization test | Do not interpret as genuine generalization |
| Conditional synthetic Transformer test | Varying slopes/offsets | Passed held-out synthetic inputs | Do not redo same linear synthetic task |
| H0 residual B2 (`recognition + decoder_delta`) | Jobs 9728/9729/9735; same Fold 1 MSE-only | 0.83% lower total MSE, **worse change amplitude** and hold-baseline deficit | **Reject unchanged formulation as a dynamics solution** |
| Physiology→delta Ridge (48 features) | Job 9749; stride-10; α100 | Weak/negative changes, particularly valence | Do not repeat identical feature/penalty setup |
| Physiological dynamic-32 Ridge ablation | Job 9911 | 10-s arousal +3.6% vs zero-change, change CCC 0.0593 | Incremental diagnostic, not model success |
| CASE temporal indexing and source preprocessing audit | 28 Nov records | Local window boundary checked, CASE-V1 frozen; raw sync not established | **Audit raw timing next**, but do not regenerate silently |

**Record discipline:** for every *future* intervention add a row with unique protocol ID; date, hypothesis, exact changed variable, split and participants, N windows, label access (H0/H1/H2), baseline, seed/epochs/budget, job ID, source hash/dirty state, config and checkpoint URI, output JSON, full-split or subsampled evaluation, negative results, and decision. Do not equate loss-only changes, output reparameterization, privileged-history changes, and feature-ablation diagnostics. A missing result remains **PENDING/NOT RECOVERED**, not implicitly unsuccessful.

## 15.10 Scientific interpretation: generalization and forecasting are related, not identical

- **Validation correctness vs predictive error:** global full-validation MSE and correct checkpoint loading have been audited; the numerical validation loss remains high. "Evaluation fixed" does **not** mean "generalization fixed."
- **Absolute affect levels vs future transitions:** held-out level CCC can be moderate while within-window future-change CCC is nearly zero. Include both in the thesis, plus recognition-hold and oracle-persistence baselines labeled by actual available inputs.
- **Possible mechanisms, none proven individually:** individual resting-physiology distributions and affect styles, high model capacity relative to independent participants, slow future-label dynamics, raw sensor information lost in direct 2-Hz interpolation, full-subject retrospective normalization, weak/lagged physiology↔annotation alignment, and direct MSE preference for low-variance conditional forecasts.
- **Do not declare forecasting impossible.** The synthetic positive controls establish temporal decoder capacity only for simple toy trajectories. Weak physiology-only Ridge on 714 validation windows cannot establish a fundamental impossibility bound. Conversely, do not claim a successful forecaster without evidence that predicted changes track real changes on independent participants.
- **Quantum claims:** B3's lower Fold 1 level-MSE and smaller generalization gap than B1/B2 do **not** demonstrate quantum advantage, robust transfer across folds or superior change forecasting. QSAL underperformed in this matched fold.
- **Preprocessing integrity:** the internal CASE-V1 target boundary was checked, but causal online normalization and source-level time synchronization remain distinct unsolved validity questions.

## 15.11 Updated research decision and stop/go gates

1. **NOW — inspect raw temporal alignment** using `datasets/preprocessing/case_harmonizer.py`, `datasets/preprocessing/case_segment_extractor.py`, `datasets/adapters/case_training_adapter.py`, `datasets/wrappers/case_training_dataset.py`, plus author pipeline/interpolator and raw timestamp docs as required. Verify physical sensor-to-annotation conventions without touching the 26–30 seal. Do not assert an offset from file names or grep results alone.
2. **If a meaningful alignment or signal representation defect is verified:** freeze the evidence, define a separately versioned preprocessing or lag-correction ablation on development subjects only, and use matched participants/metrics, retaining original CASE-V1 runs for comparison. Predefine lags/model selection without sealed-test feedback.
3. **If alignment checks out:** stop serial ad-hoc decoder/head tweaks. Design **one pre-registered, physiology-only diagnostic** testing future-change informativeness (e.g. stronger temporal features or a simple temporal model, participant-grouped validation, true changes evaluated on matched horizons, performance against zero-change, no label leakage). Include a controlled shorter horizon only if scientifically motivated; no performance promises.
4. **Freeze completed Fold 1 evidence** (JSON, checkpoints, logs, SLURM scripts, updated Git SHA/source hashes). Archive the negative residual/Ridge findings, not just favorable MSE results.
5. **Complete matched four-method folds 2–5** only after documenting the current failure mode and any bounded diagnostic decision; do not confuse the earlier B2-only five folds with four-method replicated validation. Quantify fold-to-fold variability and, if budget allows, repeat seeds and subject-level uncertainty.
6. **Sealed participants 26–30:** use only after the method, evaluation protocol and model-selection criteria are frozen. Never use these subjects to tune a shift, select a loss or choose a model architecture.

### Updated artifact and job references (additions to §14)

| ID | Exact evidence pointer / purpose |
|---|---|
| **S16** | `runs/case_four_method_cv/b3/fold_01/20261129_155125_017826/{best.pt,summary.json,config_used.json,protocol.json}`; matched B3 best epoch 1, MSE 0.680328 |
| **S17** | `runs/case_four_method_cv/qsal/fold_01/20261129_161338_193989/{best.pt,summary.json,config_used.json,protocol.json}`; matched QSAL best epoch 1, MSE 0.880709 |
| **S18** | `slurm/case_four_eval_9673_{1,2,3,4}.out` and `runs/case_four_method_cv/generalization/*_fold01_full_*.json`; 4/4 checkpoint-fidelity and train/validation/delta evaluations |
| **S19** | `tests/diagnostics/test_temporal_synthetic_forecasting.py`, `tests/diagnostics/test_temporal_conditional_forecasting.py`; positive synthetic tests |
| **S20** | `runs/case_forecast_dynamics/fold_01_20261129T222740_465341Z/dynamics_summary.json`; target-only persistence repeat |
| **S21** | `training/case_b2_residual_h0.py`, `training/train_case_b2_residual_cv.py`, `slurm/b2_res_smoke_9728.out`, `slurm/b2_res_train_9729.out`, `slurm/b2_res_eval_9735.out`, `runs/case_b2_residual_h0/b2/fold_01/20261130_104214_011295/`, `runs/case_b2_residual_h0/residual_fold01_generalization.json` |
| **S22** | `tools/diagnostics/probe_case_physio_future_change.py`, `runs/case_forecast_feasibility/fold01_physio_ridge.json`, `slurm/case_change_probe_9749.out` |
| **S23** | `tools/diagnostics/probe_case_physio_dynamic_ablation.py`, `runs/case_forecast_feasibility/fold01_physio_dynamic_ablation.json`, `slurm/case_change_probe_9911.out` |

**Updated document-control statement (30 November 2026):** §§1–14 preserve the original 28 November research snapshot. This dated amendment records additional completed runs through 30 November, without altering historical evidence. The latest status is: **evaluation pipeline verified; four matched architectures complete for Fold 1; generalization gap measured but unresolved; ten-second physiological future-change prediction unresolved; residual and simple linear-feature ablations negative/weak; raw source-level temporal alignment audit next; test subjects 26–30 still sealed.**
