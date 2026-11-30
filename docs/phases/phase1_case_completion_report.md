# Phase 1 Completion Report: CASE Integration and Benchmark Pipeline

> ## Source synchronization and status boundary (2026-11-30)
>
> This report contains a mixture of the original implementation plan and
> historical integration/test claims. It should not be read as proof that the
> current CASE-V1 four-method scientific benchmark is complete. The current
> source trace is summarized in [phase1_case.md](phase1_case.md) and
> [case_dataset_spec.md](../datasets/case_dataset_spec.md); detailed decisions
> and limitations are in the dated CASE audits.
>
> Source-verified CASE-V1 facts: model input is 8 channels sampled at 2 Hz,
> stored in windows of `(120, 8)`; targets are 20 future VA steps. The model
> receives each channel as a low-rate scalar sequence, not `(T, 500)` waveform
> frames. Physiology is directly interpolated without an explicit anti-alias
> filter and normalized with full-subject statistics. For the frozen primary
> B1/B2/B3/QSAL comparison, the unified runner disables ground-truth VA
> history; standard method YAMLs still enable history unless explicitly
> overridden. Development folds use participants 1–25; participants 26–30
> remain sealed.
>
> The current unified runner and CASE adapter are tracked and clean at HEAD
> `a105fc62e6a6ab62dbcc39309225cca0b817ceb3`. Historical smoke/training/runtime
> claims below are not source-provenance evidence for old checkpoints and do
> not establish a matched four-method CV result. Do not copy raw CASE files to
> HPC, regenerate CASE-V1, or infer online validity from this report.

## Executive Summary

Phase 1 focused on integrating the **Continuous Affect Simulation Environment (CASE)** dataset into the Hybrid Quantum-Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting framework and validating all proposed architectures under a unified experimental pipeline.

Unlike the original implementation plan, the actual integration process required substantial adaptation due to discoveries made during repository inspection, dataset auditing, preprocessing validation, configuration standardization, model compatibility testing, and history-conditioning integration.

The historical integration report recorded the following. Interpret status
as integration evidence reported at the time, not as current four-method
benchmark completion:

| Component | Historical report status / current interpretation |
|------------|----------|
| CASE Dataset Audit | Reported complete; see dated audit evidence and source caveats |
| CASE Dataset Loader | Implemented; current adapter contract described below and in the dataset spec |
| CASE Manifest Pipeline | Historical artifacts reported; current primary protocol is grouped five-fold development CV |
| CASE History Conditioning | Components exist; enabled history is not part of the frozen primary four-method protocol |
| Baseline B1 / B2 / B3 / QSAL | Model wrappers and fusion implementations exist; integration claims do not establish a matched result |
| Unified Training Pipeline | Runner is tracked at the inspected HEAD; old artifact provenance and complete experiment ledger remain unresolved |
| Forward / loss / backward validation | Historical tests reported; current smoke artifacts are separate from full training evidence |
| End-to-end training validation | Historical per-model runs reported; not equivalent to full matched grouped CV |
| Speed benchmarking | Historical measurements below lack enough provenance for current performance claims |

---

# 1. Initial Objective

The original objective of Phase 1 was to integrate the CASE physiological affect dataset into the framework and establish the first benchmark environment for:

- Continuous Emotion Recognition
- Continuous Emotion Forecasting
- History-Aware Prediction
- Classical Fusion
- Quantum Fusion
- Quantum Self-Attention Learning

The planned architectures were:

1. Baseline B1 (Classical Attention Fusion)
2. Baseline B2 (Concatenation Fusion)
3. Baseline B3 (Parameterized Quantum Circuit Fusion)
4. QSAL (Quantum Self-Attention Learning)

---

# 2. Dataset Investigation and Audit

## Original Dataset

Source:

- CASE (Continuous Annotation of Subjective Emotion)
- Figshare Release

Participants:

- 30 Human Subjects

Signals:

| Channel |
|----------|
| ECG |
| BVP |
| GSR |
| RSP |
| SKT |
| EMG-Zygomaticus |
| EMG-Corrugator |
| EMG-Trapezius |

Target Labels:

| Label |
|---------|
| Valence |
| Arousal |

Annotation Device:

- Continuous joystick

Raw source joystick range (prior inventory):

```text
approximately [-26225, 26225]
```

`CaseAuthorPipeline` converts the source values to `[0.5, 9.5]`; the
subsequent label scaler maps them to `[-1, 1]`.

Annotation Rate:

```text
20 Hz
```

Physiology Sampling Rate:

```text
1000 Hz
```

---

# 3. Repository Audit Findings

Before implementation, several assumptions contained in the original Phase-1 specification did not exactly match:

- Repository structure
- Existing preprocessing code
- Dataset contracts
- Universal loader expectations
- History subsystem implementation
- Forecasting subsystem implementation

Additional validation was performed using:

- preprocessing scripts
- MATLAB reference files
- documentation artifacts
- exported manifests
- existing loaders
- training contracts
- historical development notes

The integration strategy was updated to align with the actual framework implementation while preserving thesis objectives.

---

# 4. Dataset Audit Implementation

A dedicated audit process was executed.

Validation checks included:

## File Integrity

Verification of:

```text
physiological/
annotations/
```

for all subjects.

## Channel Validation

Verified:

```text
ECG
BVP
GSR
RSP
SKT
EMG_ZYGO
EMG_CORU
EMG_TRAP
```

for:

- Missing values
- Flat channels
- Corrupt records
- Invalid video identifiers

## Annotation Validation

Verified:

```text
Valence
Arousal
```

ranges remained within:

```text
[0.5, 9.5]
```

before normalization.

---

# 5. Preprocessing Pipeline

## Stage 1

`CaseAuthorPipeline` attaches the metadata-derived video ID and removes rows
with video ID `0`. The dataset configuration declares videos 1–8 included and
10–12 excluded, but that declaration is not by itself proof that every
preprocessing/export entry point enforces the same video policy. The export
path processes a requested video after subject-level normalization.

---

## Stage 2

`SubjectNormalizer` applies channel-wise z-score normalization over the full
harmonized subject dataframe supplied to it. In the current processor this
happens before video filtering/window generation. This is retrospective
normalization; it is not a past-only online transform. Do not claim that the
normalization is computed only on a particular video unless a separate
implementation path proves that.

---

## Stage 3

Label Calibration

Joystick labels transformed:

```text
[0.5, 9.5]
```

to

```text
[-1, 1]
```

using linear scaling.

---

## Stage 4

Temporal alignment uses interpolation, not the boxcar decimator described in
the original design. The code first linearly interpolates physiology onto a
1-ms grid and annotations onto a 50-ms grid, then directly linearly
interpolates both streams onto a 500-ms (2-Hz) grid. No explicit physiological
anti-alias filter is applied. The boxcar anti-alias setting in configuration
is under label resampling and must not be reported as filtering physiology.

---

# 6. Synchronization Strategy

Source rates and model-input rate are distinct:

| Stage | Frequency |
|---|---:|
| Raw physiology | 1000 Hz |
| Raw joystick annotation | approximately 20 Hz |
| CASE-V1 harmonized inputs and labels | 2 Hz (500 ms per step) |

This is the CASE-V1 timeline, not evidence that the high-frequency physiology
waveforms survive in model inputs.

---

# 7. Windowing Strategy

Final implementation:

## Observed context

```text
T = 120
```

Corresponding to 60 seconds of observed context:

```text
60 seconds
```

of input context. This is 120 low-rate values per physiological channel, not
500 samples per time step.

---

## Forecast Horizon

```text
H = 20
```

Corresponding to:

```text
10 seconds
```

future trajectory prediction.

---

## Stored label history

The NPZ and adapter retain:

```text
K = 120
```

observed VA labels. Their presence does not mean they are model inputs in the
frozen primary benchmark; the four-method runner disables the history
encoder/injection modules.

---

# 8. Subject Isolation Strategy

The frozen primary development protocol uses five-fold grouped
cross-validation over participants 1–25. Each fold holds out one disjoint
group of five participants for validation and trains on the other 20.
Participants 26–30 are sealed for final testing and are not accessed by the
development runner.

The static 1–20 training / 21–25 validation / 26–30 test partition described
in the historical plan is not the primary four-method protocol. Do not use
that partition to describe current grouped-CV results.

---

# 9. Manifest Generation

The current grouped-CV runner consumes a fold manifest and per-fold train and
validation manifests. Its default fold manifest is
`runs/case_b2_cv_folds/20261126/fold_manifest.json`; the fold verifier
provides the training and validation participant IDs. The unified runner
does not access the sealed test participants.

These static train/validation/test manifest names are retained from the
historical integration report and are not the current runner's per-fold
manifest contract:

```text
case_train_manifest.csv
case_val_manifest.csv
case_test_manifest.csv
```

Purpose:

- deterministic data loading
- reproducible experiments
- zero runtime file discovery

---

# 10. CASE Training Adapter Contract

The CASE adapter maps each NPZ window to the shared training batch contract:

```python
{
    "modalities": {...},
    "continuous_labels": {...},
    "discrete_labels": {},
    "recognition_targets": {...},
    "forecast_targets": {...},
    "metadata": {...}
}
```

The source-backed per-window input shapes are:

```text
X               (120, 8)   -> eight modality tensors, each (120, 1)
label_history   (120, 2)   -> observed valence/arousal
y               (20, 2)    -> next 20 valence/arousal points
```

The adapter exposes eight `(120, 1)` modality streams, continuous observed
label history, the final observed VA point as recognition targets, and `y`
as the 20-step forecast target. The unified primary runner disables
ground-truth-history model modules; `continuous_labels` being present in a
batch does not mean they are injected as model inputs. This adapter supports
integration with:

- B1
- B2
- B3
- QSAL

without model-specific dataset logic.

---

# 11. History Conditioning Integration

A unified history subsystem was integrated.

This is an available model capability, not the primary CASE-V1 benchmark
input policy. The frozen four-method runner sets both `history.enabled` and
`history_encoder.enabled` false, then checks that no history encoder or
injection module is constructed. Existing `configs/case_b1.yaml`,
`case_b2.yaml`, `case_b3.yaml`, and `case_qsal.yaml` enable history by default;
using those configurations without the unified runner/overrides would define
a different experiment.

Pipeline:

```text
Continuous Labels
        ↓
History Adapter
        ↓
History Representation
        ↓
History Encoder (GRU)
        ↓
History Injection
        ↓
Transformer Input
```

Configuration:

```text
Ratio = 4
```

Resulting:

```text
Transformer = 256
History = 64
```

History representation size:

```text
64-D
```

Final ratio:

```text
80% sensory
20% historical context
```

---

# 12. Architecture Integration Results

The following PASS statements are historical integration claims. They do
not demonstrate equivalent data/history policy, complete grouped CV, or
scientific superiority. The current primary comparison uses a no-ground-truth-
history policy for all four methods; method-specific smoke and training
evidence must be tracked separately.

## Baseline B1

Classical self-attention fusion.

Validated:

```text
Forward
Loss
Backward
Training
```

Status:

✅ PASS

---

## Baseline B2

Concatenation fusion.

Issues Discovered:

- tokenizer order dependency
- history configuration defaults
- forecast horizon parsing

Fixed and validated.

Status:

✅ PASS

---

## Baseline B3

PQC fusion baseline.

Issues Discovered:

- quantum import path
- history configuration defaults
- forecast horizon parsing

Validated:

```text
Forward
Loss
Backward
Training
```

Status:

✅ PASS

---

## QSAL

Main thesis architecture.

Issues Discovered:

- forecast horizon handling
- history encoder defaults

Validated:

```text
Forward
Loss
Backward
Training
```

Status:

✅ PASS

---

# 13. Unified Validation Protocol

The historical validation list mixes component checks and training checks.
The original report claimed that all four models passed its validation
stages; this documentation update does not reproduce those runs or attribute
them to the current source revision.
The current four-method runner uses an MSE-only objective and checks finite
forward/backward results, trainable fusion gradients, parameter registration,
the final-observed recognition target, the 20-step forecast, and complete
validation before selecting a checkpoint. Do not describe CCC/RMSE evaluation
as the training loss for that runner.

Historical report claim:

## Stage A

Forward Pass

```text
dataset
 ↓
fusion
 ↓
transformer
 ↓
heads
```

## Stage B

Loss Computation

```text
CCC
RMSE
Multi-task loss
```

## Stage C

Backward Pass

```text
gradients verified
```

## Stage D

End-to-End Training

```text
optimizer
scheduler
validation
checkpointing
```

---

# 14. Computational Benchmark

The timings below are historical reported measurements. Their exact source
revision, no-history policy, batch/sequence accounting, synchronization
method, and hardware provenance are not established in this report. They are
not current matched B1/B2/B3/QSAL measurements and must not be used for a
performance claim or compute-budget decision without reproducing the profile.

Measured using:

```text
batch size = 2
CUDA
CASE dataset
```

Results:

| Model | sec/batch | hours/epoch |
|---------|---------:|-----------:|
| B1 | TBD |
| B2 | 0.396 | 0.39 |
| B3 | 15.148 | 15.02 |
| QSAL | 32.080 | 31.81 |

Observations:

### B2

The historical report described B2 as fastest. This was not verified as a
matched current-run measurement.

Do not use this statement to infer current compute suitability.

### B3

The historical report attributed a higher cost to quantum simulation.
Comparability and current cost have not been established here.

Approximately:

```text
38× slower in the historical measurements above
```

than B2 in those reported measurements.

### QSAL

The historical report described QSAL as the highest-cost method; current
compute cost has not been measured in this documentation update.

Approximately:

```text
81× slower in the historical measurements above
```

than B2 in those reported measurements.

---

# 15. Key Lessons Learned

The historical integration report identified these implementation concerns:

- configuration incompatibilities
- model-specific assumptions
- history subsystem integration complexity
- quantum simulation overhead

Those historical observations are not evidence of matched performance or
scientific superiority. The current CASE-V1 pipeline and primary runner are
specified in the source-verified summary at the beginning of this report.

---

# 16. Deliverables Produced

The following items were listed as historical integration deliverables;
this list is not a current inventory or verification of generated artifacts.

## Dataset

```text
CASE manifests
CASE processed windows
CASE splits
```

## Framework

```text
History subsystem
Universal loaders
Universal training pipeline
```

## Validation

```text
test_b1_case.py
test_b2_case.py
test_b3_case.py
test_qsal_case.py

test_b2_training_batch.py
test_b3_training_batch.py
test_case_qsal_batch.py

test_training_speed.py
```

## Training

```text
train_case_b1.py
train_case_b2.py
train_case_b3.py
train_case_qsal.py
```

---

# 17. Phase 1 Outcome

**Qualified status:** CASE data/model integration and historical component
validation were reported complete. The reproducible, matched B1/B2/B3/QSAL
CASE-V1 benchmark is a separate outcome and is not established by this
completion report. Refer to the dated [four-method readiness report](../audits/CASE_V1_Four_Method_Benchmark_Readiness_2026-11-28.md)
for source-provenance gates and the current readiness decision.

The historical report records all four architecture integrations as completed.
The current source confirms wrappers and fusion implementations are present,
but the status below distinguishes integration from a reproducible scientific
benchmark.

Final status:

```text
CASE-V1 data/model integration: historically reported complete
B1/B2/B3/QSAL model implementations: present
Current primary no-history runner: tracked at HEAD a105fc62; run provenance still incomplete
Matched four-method grouped CV: not established by this report
Participants 26–30: sealed for development
```

The original integration milestone may be considered complete, but the
primary scientific four-method comparison must not be described as complete
until its source/data provenance, all required folds, and matched evaluations
are recorded.

# Integration milestone: historically reported complete

---

# 18. Phase 2 reuse boundary

Next target:

```text
Phase 2
OMG Emotion Challenge Dataset
```

Potentially reusable after OMG-specific interface validation:

```text
History Engine
Transformer Backbone

Baseline B1
Baseline B2
Baseline B3
QSAL
```

Only dataset-specific components should change:

```text
Audit
Preprocessing
Synchronization
Manifest Generation
Dataset Loader
```

The model/fusion definitions are candidates for reuse, not verified OMG
components. Each of B1, B2, B3, and QSAL requires an OMG batch-contract and
forward/backward smoke test. Keep target definitions, label-history policy,
splits, optimization budget, validation rule, and checkpoint objective
matched across methods. Any required architecture adaptation must be
documented and controlled rather than hidden under a claim that the CASE
architecture works unchanged. The current [Phase 2 OMG blueprint](phase2_omg.md)
records its assumptions as proposals, not implementation facts.