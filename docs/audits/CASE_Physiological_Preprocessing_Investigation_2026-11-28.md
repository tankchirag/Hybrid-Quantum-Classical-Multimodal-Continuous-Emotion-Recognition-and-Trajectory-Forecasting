# CASE Physiological Preprocessing Investigation

**Record date:** 2026-11-28  
**Scope:** CASE Phase 1 physiological preprocessing for B1, B2, B3 and QSAL  
**Status:** Read-only investigation complete; CASE-V1 research decision frozen; no data or code changed  
**Sealed subjects:** Participants 26-30 were not used

## 1. Purpose and conclusion

This report traces the implemented CASE physiological preprocessing and determines whether it is scientifically defensible for the four-method comparison.

**Research decision:** continue the primary controlled B1/B2/B3/QSAL benchmark using the existing CASE-V1 preprocessing.

CASE-V1 is an acknowledged retrospective 2-Hz physiological benchmark. The absence of explicit physiological anti-alias filtering and the use of whole-subject normalization are limitations, but they do not prevent a controlled comparison using identical inputs. CASE-V2 high-resolution preprocessing remains an optional future ablation.

- **Confirmed:** CASE raw physiological signals are intended to be loaded from 1000-Hz DAQ text files.
- **Confirmed:** the implementation converts units, linearly interpolates the physiological data to a 1-ms grid, then linearly interpolates or decimates them to a 2-Hz grid.
- **Confirmed:** no explicit physiological low-pass, anti-alias, smoothing or denoising operation is implemented in the current path.
- **Confirmed:** the 2-Hz X tensors are normalized samples from eight physiological channels, not handcrafted feature vectors.
- **Confirmed:** subject z-score normalization uses mean and standard deviation computed over the complete subject dataframe, before temporal windows are created and in the current video export path before video filtering.
- **Open:** whether raw source files already contain filtered or otherwise derived physiological channels.
- **Open:** how much physiologically relevant information is lost or aliased at 2 Hz.
- **Open:** whether full-subject normalization materially changes generalization.

The existing processed dataset is frozen as the CASE-V1 retrospective preprocessing baseline. Direct claims of real-time deployability or preservation of heartbeat/pulse morphology would not be defensible. No dataset regeneration or code change is required for the primary benchmark.

## 2. Confirmed end-to-end implementation trace

### 2.1 Raw entry point

`CaseProcessor._build_scaled_dataframe()`:

1. Constructs `CaseAuthorPipeline`, `CaseInterpolator`, `CaseHarmonizer`, `SubjectNormalizer` and `LabelScaler`.
2. Reads:
   - physiological: `data_root/physiological/sub{subject_id}_DAQ.txt`
   - annotations: `data_root/annotations/sub{subject_id}_joystick.txt`
3. Runs author processing, interpolation, harmonization, normalization and label scaling.

Exact locations:

- processor construction: [datasets/processors/case_processor.py](../../datasets/processors/case_processor.py:93)
- raw file paths: [datasets/processors/case_processor.py](../../datasets/processors/case_processor.py:135)
- stage sequence: [datasets/processors/case_processor.py](../../datasets/processors/case_processor.py:147)

The dataset generator declares Windows-style source paths, not paths that exist in the current Linux workspace:

- raw data: `D:\Datasets\CASE\data\raw`
- metadata: `D:\Datasets\CASE\metadata`
- processed output: `D:\Datasets\CASE\processed`

See [scripts/generate_case_dataset.py](../../scripts/generate_case_dataset.py:12). No local `sub*_DAQ.txt` or `sub*_joystick.txt` raw files were found in this repository workspace.

**Source availability decision:** the original 1000-Hz CASE physiological files are confirmed available locally on Windows at `D:\Datasets\CASE\data\raw\physiological\`, with all 30 participant files present. They must not be copied to HPC or used to regenerate CASE-V1 for the primary benchmark.

### 2.2 Unit conversion in `CaseAuthorPipeline`

`CaseAuthorPipeline.load_raw_subject()` reads tab-separated physiology and annotation text files with no header.

The physiological conversion applies affine or linear transformations to the eight channels:

- ECG: `(ECG - 2.8) / 50 * 1000`
- BVP: `58.962 * BVP - 115.09`
- GSR: `24 * GSR - 49.2`
- RESP: `58.923 * RESP - 115.01`
- SKT: `21.341 * SKT - 32.085`
- EMG-ZYGO: `(EMG-ZYGO - 2.0) / 4000 * 1,000,000`
- EMG-CORU: `(EMG-CORU - 2.0) / 4000 * 1,000,000`
- EMG-TRAP: `(EMG-TRAP - 2.0) / 4000 * 1,000,000`

This is unit conversion, not denoising or feature extraction:

- loading: [datasets/preprocessing/case_author_pipeline.py](../../datasets/preprocessing/case_author_pipeline.py:56)
- conversions: [datasets/preprocessing/case_author_pipeline.py](../../datasets/preprocessing/case_author_pipeline.py:83)

The pipeline then injects video labels and removes rows whose label is zero:

- [datasets/preprocessing/case_author_pipeline.py](../../datasets/preprocessing/case_author_pipeline.py:210)

This stage does not contain waveform filtering or peak detection.

### 2.3 1-ms interpolation in `CaseInterpolator`

The interpolator creates:

- a 1-ms physiology grid;
- a 50-ms annotation grid.

Both use linear `numpy.interp()` over every dataframe column. For physiology, this is effectively regridding already-sampled signal values to a 1000-Hz grid. It does not add new waveform information and does not apply an anti-alias filter.

Evidence:

- physiology grid: [datasets/preprocessing/case_interpolator.py](../../datasets/preprocessing/case_interpolator.py:47)
- annotation grid: [datasets/preprocessing/case_interpolator.py](../../datasets/preprocessing/case_interpolator.py:63)
- linear interpolation: [datasets/preprocessing/case_interpolator.py](../../datasets/preprocessing/case_interpolator.py:83)
- physiology interpolation call: [datasets/preprocessing/case_interpolator.py](../../datasets/preprocessing/case_interpolator.py:124)

### 2.4 Harmonization to 2 Hz

`CaseHarmonizer.build_target_grid()` uses a 500-ms period.

Every physiological channel is resampled with direct `numpy.interp()`:

```text
ECG, BVP, GSR, RESP, SKT, EMG-ZYGO, EMG-CORU, EMG-TRAP
```

This is direct waveform-grid interpolation. It is not a boxcar-average decimator or an anti-aliased resampler:

- target 500-ms grid: [datasets/preprocessing/case_harmonizer.py](../../datasets/preprocessing/case_harmonizer.py:108)
- channel names: [datasets/preprocessing/case_harmonizer.py](../../datasets/preprocessing/case_harmonizer.py:145)
- direct interpolation: [datasets/preprocessing/case_harmonizer.py](../../datasets/preprocessing/case_harmonizer.py:156)
- merge of physiology and labels: [datasets/preprocessing/case_harmonizer.py](../../datasets/preprocessing/case_harmonizer.py:254)

The emotion annotations are also interpolated at the 2-Hz grid by linear interpolation.

### 2.5 Subject normalization

Normalization is enabled and configured as z-score normalization over each subject.

For every configured channel, `SubjectNormalizer.normalize()` computes:

```text
mean = df[channel].mean()
std  = df[channel].std()
df[channel] = (df[channel] - mean) / (std + epsilon)
```

Both statistics are computed over the complete `harmonized.dataframe` supplied to the normalizer:

- enabled/strategy: [datasets/preprocessing/subject_normalizer.py](../../datasets/preprocessing/subject_normalizer.py:43)
- mean/std computation: [datasets/preprocessing/subject_normalizer.py](../../datasets/preprocessing/subject_normalizer.py:68)
- configured eight channels: [configs/datasets/case.yaml](../../configs/datasets/case.yaml:145)

In `_build_scaled_dataframe()`, normalization occurs before temporal windowing and before video filtering in `process_video()`:

- subject-level normalization call: [datasets/processors/case_processor.py](../../datasets/processors/case_processor.py:167)
- temporal windows are created afterward: [datasets/processors/case_processor.py](../../datasets/processors/case_processor.py:194)
- video export filters only after subject normalization: [datasets/processors/case_processor.py](../../datasets/processors/case_processor.py:220)

This is not the same as participant leakage across folds: the training/validation participant sets remain disjoint. It is a potentially noncausal calibration issue.

### 2.6 Labels and NPZ export

Only labels are independently range-scaled:

- valence/arousal are transformed from `[0.5, 9.5]` to `[-1, 1]`;
- the code operates on the target columns only.

See [datasets/preprocessing/label_scaler.py](../../datasets/preprocessing/label_scaler.py:40).

The processed subject is sliced into:

- `X: [N, 120, 8]`;
- `y: [N, 20, 2]`;
- `label_history: [N, 120, 2]`.

Then `NpzExporter` stores the normalized physiological X, target trajectories and label history, along with subject metadata and sampling/window metadata:

- X export: [datasets/pipelines/dataset_builder.py](../../datasets/pipelines/dataset_builder.py:31)
- NPZ fields: [datasets/export/npz_exporter.py](../../datasets/export/npz_exporter.py:44)

A read-only inspection of existing `sub_01_vid_01.npz` confirmed:

- `X: (232, 120, 8)`;
- `y: (232, 20, 2)`;
- `label_history: (232, 120, 2)`;
- all X values are finite;
- the values are normalized continuous channel amplitudes, not hardcoded handcrafted feature arrays;
- the archive also records eight positional channels but the current legacy archive has no separate `feature_names` array.

The channel-position order is consistent with the CASE mapping: ECG, BVP, GSR, RESP, SKT, EMG-ZYGO, EMG-CORU and EMG-TRAP.

## 3. Confirmed channel-level interpretation

### ECG

**Confirmed implementation fact:** the DAQ ECG column is unit-converted and linearly regridded to 2 Hz.

**Scientific concern:** a 2-Hz/500-ms grid has a Nyquist frequency of 1 Hz. R-peaks and rapid QRS morphology cannot be represented as normal heartbeat waveforms. Most ECG classification and beat-dynamics information lies above 1 Hz.

**Current status:** there is no evidence in this implementation that ECG is converted to heart-rate or HRV features before export.

### BVP/PPG

**Confirmed implementation fact:** BVP is a unit-converted linear resample of a continuous waveform channel.

**Scientific concern:** pulse amplitude and pulse-wave shape require much faster sampling than 2 Hz. Direct interpolation cannot preserve pulse peaks or pulse timing reliably. BVP at 2 Hz should not be interpreted as a raw physiological waveform with preserved beat morphology.

**Current status:** no pulse-detection or BPM/IBI feature extraction is present.

### GSR

GSR changes slowly enough to be potentially representable near 2 Hz, but the current grid still lacks smoothing or tonic/phasic decomposition.

**Confirmed:** direct interpolated waveform.

**Scientific concern:** slow-level and short-response dynamics are intermixed and may be sensitive to interpolation and normalization choices.

### Respiration

Respiratory waveforms are generally slower than ECG/BVP, so 2 Hz may be more acceptable as an amplitude grid than ECG, but the Nyquist limitation may still underrepresent sharp changes.

**Confirmed:** direct interpolated waveform.

**Open:** whether 2 Hz represents enough respiratory phase or depth dynamics for 10-second affect forecasting.

### Skin temperature

Skin temperature is a slow physiological variable. A 2-Hz grid is likely overcomplete rather than a frequency-loss concern.

**Confirmed:** direct interpolated waveform.

**Open:** the value of retaining 120 repeated samples versus coarser trend features.

### EMG

**Confirmed implementation fact:** all three EMG channels are unit-converted raw-amplitude measurements and interpolated to 2 Hz.

**Scientific concern:** direct 2-Hz EMG amplitude sampling does not preserve muscle activation frequency content or meaningful waveforms. It may primarily retain slow envelope-like trends caused by the sampling process or record dynamics.

**Smallest safe interpretation:** the exported EMG channels are very-low-rate amplitude summaries in their current state, not validated EMG spectra or envelopes.

## 4. Anti-aliasing determination

**Confirmed:** physiology is not anti-aliased in the current source.

The YAML declares:

- 1000-Hz native physiology;
- 2-Hz target sampling;
- smoothing disabled;
- denoising disabled;
- handcrafted features disabled;
- a label-resampling anti-aliasing boxcar setting.

See [configs/datasets/case.yaml](../../configs/datasets/case.yaml:48) and [configs/datasets/case.yaml](../../configs/datasets/case.yaml:179).

The label-resampling section is under `label_resampling`, and no implementation call to that setting was found in `CaseHarmonizer`. It must not be interpreted as physiological filtering.

The direct interpolation path in `CaseHarmonizer.resample_physiology()` is not anti-aliased downsampling.

**Aliasing effect is therefore possible, but it is not proven from the final NPZ alone.** Quantitative confirmation requires the raw 1000-Hz recordings and a frequency-domain or spectral-energy comparison.

## 5. Raw waveform versus extracted-feature determination

**Confirmed:**

- smoothing is disabled;
- denoising is disabled;
- handcrafted feature extraction is disabled;
- the author pipeline applies only unit conversion;
- the interpolator and harmonizer resample amplitudes;
- the final NPZ X shape has eight channels and 120 time steps.

**Conclusion:** the final CASE representation is expected to consist of resampled, normalized channel waveforms or slow-amplitude traces, not extracted features.

**Not confirmed:** whether the original DAQ text files were already filtered or derived by source hardware before export. The raw source files are not in the current workspace, so this cannot be determined here.

## 6. Full-subject normalization and information availability

**Confirmed:** `SubjectNormalizer` calculates mean and standard deviation over the complete dataframe passed to it.

**Confirmed:** `_build_scaled_dataframe()` normalizes the entire subject before `process_subject()` creates temporal windows.

**Confirmed:** `process_video()` normalizes the whole subject before selecting only the requested video.

**Implication:** for an earlier window, the normalization parameters include values from later windows, later videos and potentially later recording periods. This is unavailable at a real-time inference timestamp.

**It is not an overlap or participant-split leak:**

- it does not merge training and validation participants;
- it does not use labels to set physiological normalization parameters;
- it does not violate subject-independent CV by itself.

**It is an online-deployment and temporal-information issue:**

- retrospective offline evaluation uses the full session;
- online inference normally has only past and calibration information;
- the statistics can encode subject/session baseline drift;
- the resulting model can learn a representation not reproducible under a strict past-only protocol.

## 7. Effect on scientific validity and model comparison

### 7.1 Generalization

The normalization choice is held constant across all four methods, but it is not fully equivalent to an online protocol.

This may:

- reduce between-window physiological scale variation;
- hide or alter subject/session baseline differences;
- change the apparent difficulty of cross-participant generalization;
- make participant differences appear in within-subject dynamics rather than absolute amplitude.

It does not prove that normalization caused the observed B2 validation gap.

### 7.2 Forecasting

At 2 Hz, direct ECG/BVP/EMG waveforms are likely too sparse to encode rapid changes in beat or muscle dynamics. The network may instead exploit slow trends and nuisance effects.

Any claim that ../../QSAL forecast emotion from high-frequency ECG or BVP dynamics would be unsupported because those dynamics are not represented in a validated form.

### 7.3 Fairness of ../../QSAL

All four methods receive the same existing X tensors, so preprocessing does not create an intrinsic architecture comparison advantage.

However, none of the four should be considered fully validated until the common preprocessing is scientifically frozen and the normalization protocol is documented as retrospective or causal.

## 8. Hypotheses requiring controlled tests

### H1: Aliasing or direct interpolation causes high-frequency information loss

**Classification:** strong scientific concern; weakly supported repository evidence.

**Smallest test:**

1. Obtain or reconstruct the original 1000-Hz raw source.
2. Estimate spectral content in ECG, BVP and EMG above 1 Hz.
3. Compare:
   - direct 2-Hz interpolation;
   - proper low-pass plus 2-Hz decimation;
   - 2-Hz modality features such as ECG/BVP BPM and EMG envelope.
4. Compare only on existing development subjects 1-25.

### H2: Whole-subject normalization exaggerates or masks generalization

**Classification:** verified noncausal implementation; performance effect unverified.

**Smallest test:**

1. Compare full-subject z-score, training-fold statistics, and causal rolling/calibration-prefix normalization.
2. Keep split manifests, seed and model architecture fixed.
3. Use one B2 fold or a small matched B1/B2 smoke before four-method expansion.

### H3: 2 Hz sampling is adequate for GSR, respiration and temperature

**Classification:** plausible hypothesis.

**Smallest test:**

1. Remove or retain each slow channel independently.
2. Compare recognition and forecast MSE/CCC against the eight-channel baseline.
3. Repeat over grouped folds, not one recording-level split.

### H4: 2-Hz EMG amplitudes primarily capture nuisance/session dynamics

**Classification:** hypothesis.

**Smallest test:**

1. Train a channel-ablation baseline using all ECG/BVP/GSR/RSP/SKT but excluding all EMG.
2. Compare per-horizon and subject-level results.
3. Report whether EMG improves validation after accounting for the full subject mean/std normalization.

## 9. Optional future validation checks

These checks are not prerequisites for the primary CASE-V1 benchmark and must not cause dataset regeneration or copy raw files to HPC.

1. Record exact source-data root, raw file checksums, processor commit and NPZ config hash.
2. Reconstruct one subject and one video, and report channel units and time grids.
3. Verify for ECG, BVP and EMG:
   - source samples,
   - 1-ms interpolated samples,
   - 2-Hz samples,
   - spectral energy above 1 Hz.
4. Recompute each subject's normalization parameters and demonstrate whether any future 60-second window changes an earlier window.
5. Compare:
   - existing full-subject normalization;
   - training-fold fixed normalization;
   - causal per-subject rolling or calibration-only normalization.
6. Keep the temporal target contract and subject-disjoint folds unchanged during these checks.
7. Do not evaluate participants 26-30 during preprocessing selection.

## 10. Recommended research protocol

The existing 2-Hz dataset is frozen as **CASE-V1: a retrospective, subject-normalized waveform baseline**, not as a preserved 1000-Hz physiological representation.

For the direct B1/B2/B3/QSAL comparison:

- preserve the existing CASE-V1 data and checkpoints as immutable inputs;
- do not copy raw CASE files to HPC or regenerate NPZ files;
- state clearly that normalization is retrospective;
- retain CASE-V2 high-resolution waveform preprocessing only as a future ablation;
- retain causal normalization only as a future ablation;
- require the same preprocessing and subject normalization across all four methods.

If the thesis claims online forecasting, a separate causal preprocessing protocol would be required. This is not a blocker to the primary retrospective CASE-V1 comparison.

## 11. Final decision

**CASE-V1 preprocessing is frozen and sufficient for the primary controlled retrospective benchmark.**

No physiological anti-aliasing or modality-specific filtering was confirmed. The 2-Hz X tensors must be described as normalized direct-resampled physiology/slow-amplitude traces, not as validated ECG, BVP or EMG waveform representations.

Whole-subject normalization makes the benchmark retrospective. This must be reported, and online claims require a separate causal protocol.

The impact of anti-alias loss and retrospective normalization on model performance is unquantified. CASE-V2 high-resolution preprocessing and causal normalization remain optional future ablations, not prerequisites.
