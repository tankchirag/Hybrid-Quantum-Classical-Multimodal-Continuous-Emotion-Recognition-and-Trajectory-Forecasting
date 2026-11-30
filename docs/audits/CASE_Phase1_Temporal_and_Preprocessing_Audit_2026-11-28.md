# CASE Phase 1 — Temporal Target Verification and Physiological Preprocessing Audit

**Record date:** 2026-11-28  
**Scope:** CASE Phase 1; classical B1/B2 and hybrid B3/QSAL, recognition and 20-step forecasting.  
**Type:** Versioned engineering/scientific audit; distinguish confirmed code facts from open scientific decisions.  
**Source:** User-provided HPC commands/output, `runs/case_preprocessing_audit/20261128/source_inspection.txt`, and the current files cited below.  
**Status:** Temporal slicing and one adapter sample **verified**; CASE-V1 preprocessing and retrospective whole-subject normalization **frozen for the primary benchmark**. Anti-alias limitations remain acknowledged, not resolved.  
**Test subjects 26–30:** Remain sealed for model selection and diagnostic tuning.

> **Source-state note (2026-11-30):** The adapter status described below was
> observed in the earlier audit snapshot. The current adapter and unified
> runner are tracked and clean at HEAD
> `a105fc62e6a6ab62dbcc39309225cca0b817ceb3`. This does not establish which
> adapter revision produced historical checkpoints. No new temporal-alignment
> investigation was performed for this documentation update.

## 1. Active research context

- **Phase 1:** CASE physiological emotion recognition (current valence/arousal) and 10-second, 20-step trajectory forecasting.
- **Phase 2:** OMG-Emotion expressive-domain study.
- Older mentions of RECOLA, SEWA and ULM-TSST are historical plans, not authorization to redirect current work.
- Four fusion approaches: B1, B2, B3 PQC and QSAL. Keep task definitions identical unless a difference is explicitly designated as an ablation.

## 2. CLOSED IN THE CURRENT WORKING TREE — temporal target alignment

### Code contract

In `datasets/preprocessing/temporal_contract.py`, for a start index `s`, history length `L=120` and forecast length `H=20`:

- `history_end = s + L`
- `X_window = features[s:history_end]`
- `label_history_window = targets[s:history_end]`
- `y_window = targets[history_end:history_end+H]`

Because Python slices are end-exclusive, the final observed label is at index `history_end-1` and the first future label is at `history_end`: the two sections do not overlap. At 2 Hz, this is 60 seconds of observation and 10 seconds of forecasting.

The **working-tree** adapter `datasets/adapters/case_training_adapter.py` was changed from using `y[0, :]` for current-time recognition to using `label_history[-1, :]`. The latter correctly refers to the last observed time point. This change is uncommitted in the supplied `git status` output; the last committed history of the adapter does **not** establish when the modification was made.

### Reproduced sample check

The user ran `CaseTrainingDataset` for fold 1 validation (development participants 1–5), resulting in 40 files and 7,140 windows. For the inspected first sample:

| Label | Recognition = last observed | First future target | Horizon |
|---|---:|---:|---:|
| Valence | 0.3125960827 | 0.2935983837 | 20 |
| Arousal | 0.3523785770 | 0.3775788546 | 20 |

Assertions that recognition matched the last observed label passed.

**Decision:** Do not reopen basic recognition-target indexing or temporal-window slicing without new contradictory code evidence or regression-test failure. This is a **current-code** check, **not** proof that all previously trained checkpoints used this adapter revision. Neither does it prove end-to-end alignment between raw physiology and annotations, or absence of other leakage pathways.

### Before final benchmark freeze

1. Use the tracked adapter at current HEAD
   `a105fc62e6a6ab62dbcc39309225cca0b817ceb3` for future runs and capture the
   exact source/config provenance in each run record. Do not assume historical
   checkpoints used this revision.
2. Add/keep a deterministic regression test covering temporal boundary, target shapes, and complete batch tensors for all four models.
3. Record the code revision/provenance of old B1/B2 checkpoints; label uncertain earlier experiments as preliminary.

## 3. FROZEN DECISION — CASE-V1 retrospective preprocessing

**Decision date:** 2026-11-28  
**Decision:** Continue the primary B1/B2/B3/QSAL CASE benchmark using the existing **CASE-V1** preprocessing.

CASE-V1 is defined as:

- eight physiology channels;
- 60-second history represented by 120 steps at 2 Hz;
- direct interpolation from the original high-frequency recordings to the 2-Hz grid;
- full-subject z-score normalization for ECG, BVP, GSR, RESP, SKT and all three EMG channels;
- 20 future VA points representing 10 seconds at 2 Hz;
- subjects 1-25 for grouped development cross-validation;
- subjects 26-30 sealed and excluded from model selection.

This is a **retrospective, subject-normalized benchmark**, not a strict causal online-inference protocol.

The original 1000-Hz raw CASE physiological recordings are confirmed available locally on Windows at:

```text
D:\Datasets\CASE\data\raw\physiological\
```

All 30 participant files are present. They must not be copied to HPC and the existing processed dataset must not be regenerated for the primary benchmark.

CASE-V2 high-resolution waveform preprocessing remains an optional future ablation. It is not a prerequisite for the primary comparison and will not replace or invalidate existing CASE-V1 checkpoints.

### Physiological limitations acknowledged under CASE-V1

- `CaseHarmonizer.resample_physiology()` uses direct `np.interp()` from 1000-Hz/intermediate representations to 500-ms samples.
- No explicit physiological low-pass or anti-alias filter is implemented in the shown processing path.
- A 2-Hz representation has a 1-Hz Nyquist limit and cannot preserve ECG/BVP/EMG rapid morphology.
- The impact of aliasing or lost high-frequency physiology on model performance is unquantified.
- Subject normalization uses mean and standard deviation from the complete subject dataframe and can use future recording information relative to an earlier window.
- These limitations must be reported explicitly, but they do not prevent a controlled four-method comparison using identical CASE-V1 inputs.

The absence of physiological anti-aliasing is **acknowledged**, not resolved. It must not be described as fixed or as an inactive concern.

## 4. PHYSIOLOGICAL PIPELINE — verified facts

**Confirmed from current source inspection:**

- `configs/datasets/case.yaml` specifies native physiology 1,000 Hz and annotation 20 Hz; a target 2-Hz/500-ms common grid; 8 physiology channels: ECG, BVP, GSR, RSP, SKT, and three EMG channels.
- `datasets/preprocessing/case_harmonizer.py::resample_physiology` uses `np.interp(target_time, source_time, waveform)` for each of the eight channels.
- YAML specifies `physiology_processing.smoothing.enabled: false`, `denoising.enabled: false`, `handcrafted_features.enabled: false`.
- YAML includes a boxcar anti-alias configuration under **label_resampling**, which must **not** be assumed to filter physiology.
- The targeted search of `datasets/preprocessing`, `datasets/processors` and `datasets/features` (where present) found no listed calls to `resample_poly`, `decimate`, `butter`, `filtfilt`, `find_peaks`, heart-rate/HRV extraction or bandpass filtering; it did find `np.interp`. This is a scoped search, not proof about the entire repository.
- Source trace in `datasets/processors/case_processor.py` is `CaseAuthorPipeline` → `CaseInterpolator` → `CaseHarmonizer` → `SubjectNormalizer` → `LabelScaler` → temporal windows.

**Scientific interpretation:** The shown harmonizer applies interpolation to sample the native waveforms onto a 2-Hz grid without an explicit anti-alias filter at that step. A 2-Hz representation has Nyquist frequency 1 Hz; it cannot preserve ECG/BVP/EMG waveform morphology and rapid components faithfully. This **may** remove important physiological information and permit aliasing. It does **not** prove the observed validation gap was caused by downsampling. Quantitative information loss remains unmeasured.

These facts are not a reason to reopen or modify CASE-V1 for the primary benchmark. They are required methodology disclosures.

## 5. RETROSPECTIVE NORMALIZATION — verified and frozen

**Confirmed:** `SubjectNormalizer.normalize()` loops over configured physiological columns and computes `mean = df[column].mean()` and `std = df[column].std()` on the supplied dataframe, then applies a z-score. `CaseProcessor._build_scaled_dataframe()` invokes this after harmonization on its subject-level dataframe, before `process_video()` filters by video in the supplied code excerpts.

**Implication:** This may use future portions of a person's recording/session to normalize earlier windows. It is not subject-ID leakage between disjoint train/validation sets by itself, but it is **noncausal at inference time** if real-time forecasting is claimed. The frozen primary benchmark is explicitly retrospective offline analysis.

Future causal normalization work must be retained as a separately labeled ablation. It must not silently replace CASE-V1.

## 6. Previously observed, still OPEN — generalization and true forecasting quality

- Original five-fold **B2** participant-grouped validation combined MSE: **0.515988 ± 0.142375** (sample SD across five folds), with substantial variability between held-out groups.
- Original B2 five-fold within-horizon change CCC: approximately **0.0042** valence, **0.0034** arousal; predicted-change SD about **4-5%** of true change SD on average. These numbers are not evidence of meaningful change forecasting.
- Original B2 forecast-minus-recognition-hold MSE mean: **+0.000879** valence and **+0.005168** arousal (positive = worse than hold).
- Unified-runner B2 Fold 1: train MSE 0.2741 -> 0.0928 -> 0.0510, validation MSE 0.734507 -> 0.757064 -> 0.828997. Best epoch 1, with recognition and forecasting error both worsening later. This is consistent with a generalization/overfitting problem; no causal explanation has been proven.
- Delta-loss is exploratory: improvements in output-change variability do not automatically imply accurate future trajectories or causal resolution of subject generalization.

Do not relabel the B2 generalization or future-change forecasting problem as “solved.” Equally, do not treat poor performance as proof of incorrect training code without evidence.

## 7. Training and benchmark policy

- Preserve all completed runs and reports. Do not overwrite or mix preprocessing versions.
- Maintain 25 development participants (five grouped CV folds), **sealed final-test participants 26–30**, same eight video identities per participant as audited. This tests *unseen participant* transfer, **not unseen-video** generalization.
- Compare B1/B2/B3/QSAL under documented common input information, targets, horizon, primary loss, validation aggregation and checkpoint rule. Record architecture-specific differences and computational cost honestly.
- Evaluate: recognition CCC/RMSE/MSE; forecast CCC/RMSE/MSE; per-horizon error; recognition-hold and constant-mean baselines; within-horizon delta CCC, delta RMSE and predicted/true delta SD; per-subject performance and uncertainty/variability.
- A finished training run is not automatically a meaningful model. Model selection and conclusions should be guided by held-out development evidence and simple baselines, not only decreasing training loss.

## 8. Current benchmark decision

**PROCEED WITH THE CASE-V1 PRIMARY BENCHMARK** once the remaining four-method implementation and provenance gates are satisfied.

- CASE-V1, the existing processed dataset and existing checkpoints must be preserved.
- Raw 1000-Hz data are not to be copied to HPC and CASE-V1 is not to be regenerated for the primary benchmark.
- CASE-V2 high-resolution preprocessing and causal normalization remain future optional ablations.
- Participants 26-30 remain sealed.
- The temporal target contract and no-ground-truth-history condition must be identical for B1, B2, B3 and QSAL.
- The benchmark must report both absolute recognition/forecast metrics and future-change/hold metrics.

## 9. Remaining true blockers to controlled four-method CASE-V1 training

These blockers are independent of the frozen CASE-V1 preprocessing decision:

1. **Adapter and runner provenance**
   - The tracked adapter uses `label_history[-1]`, while historical B1/B2 evaluations may have used another revision.
   - Future runs must record Git/config/NPZ hashes and the adapter/runner revision.
   - Historical checkpoints must be labeled by their source adapter revision; they must not be silently pooled with the unified runner.

2. **Authoritative no-history protocol**
   - Standard CASE configuration and entrypoints still describe emotion history as enabled or ground-truth.
   - The unified four-method runner explicitly disables history and is the strongest candidate for the primary protocol.
   - The selected runner must become the documented authoritative benchmark entrypoint; the remaining standard entrypoints must not be allowed to produce allegedly equivalent comparisons accidentally.

3. **Complete B3/QSAL execution evidence**
   - All four models have pass/fail smoke artifacts, but B3 and QSAL currently lack comparable completed full-fold CASE-V1 training in the saved unified-runner results.
   - Run one matched fold for B1/B2/B3/QSAL before interpreting the cross-method result or expanding to five folds.

4. **Matched budget and repeated-seed protocol**
   - The unified runner supports explicit batch size, epoch, LR, weight decay and clip controls, but a causal four-method interpretation requires a predeclared matched or compute-matched budget and at least one second seed or repeated fold-level verification.
   - A one-seed, three-epoch result is not enough to claim architectural superiority.

5. **Trajectory and baseline reporting**
   - The primary checkpoint selection may use combined MSE, but every method should report per-horizon MSE/RMSE, future-change CCC, delta standard deviation and recognition-hold/constant-mean comparisons.
   - Pooled forecast CCC alone is not sufficient evidence of trajectory forecasting skill.

6. **Historical result provenance**
   - Previously reported five-fold B2 values can support baseline interpretation only if they can be linked to a known dataset, adapter, history policy and checkpoint implementation.
   - Mixed historical configurations must not be averaged with the CASE-V1 unified results.

No remaining preprocessing investigation is required before controlled CASE-V1 training. CASE-V2, causal normalization and possible anti-alias ablations are future work.

## 10. Reproduction and source pointers

- User-saved preprocessing evidence: `runs/case_preprocessing_audit/20261128/source_inspection.txt` (retain with research artifacts).
- `datasets/preprocessing/temporal_contract.py` — history/future slicing.
- `datasets/adapters/case_training_adapter.py` — recognition labels (`label_history[-1]`).
- `datasets/wrappers/case_training_dataset.py` — window loader and adapter.
- `datasets/preprocessing/case_harmonizer.py` — 2-Hz waveform resampling.
- `datasets/preprocessing/subject_normalizer.py` — subject z-scoring.
- `datasets/processors/case_processor.py` — preprocessing order.
- `configs/datasets/case.yaml` — sampling rates, modalities, normalization, window and split configuration.
- Existing CV and trajectory report roots: `runs/case_b2_grouped_cv_summary/20261126/`, `runs/case_b2_grouped_cv_trajectory/20261126/`.

**Evidence standard for Copilot/other reviewers:** Cite exact *current file and line*, indicate checked commit/run, label findings VERIFIED / HYPOTHESIS / CLOSED / HISTORICAL, and do not revive a CLOSED investigation without new evidence. The source snippets in the stored report are not an immutable copy of the full repository or an independent external scientific validation.

## 11. Thesis-ready cautious wording

> The primary CASE benchmark uses the frozen CASE-V1 preprocessing: eight physiological channels, 120 history steps at 2 Hz, 20 future valence/arousal steps, and full-subject z-score normalization. CASE-V1 is therefore a retrospective subject-normalized benchmark. Direct 2-Hz interpolation does not include explicit physiological anti-alias filtering, so ECG/BVP/EMG morphology and rapid components may not be preserved and the impact of aliasing on model performance is unquantified. Temporal target alignment is separately verified in the current working code: recognition uses the final observed label and forecasting begins immediately after the history window. Historical checkpoints require source-provenance review because the adapter changed from first-future recognition to final-observed recognition in the working tree.
