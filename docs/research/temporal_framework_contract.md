# Temporal Framework Contract

> **Implementation synchronization (2026-11-30):** The common temporal
> representation currently verified in CASE is 2 Hz (500 ms per step), but
> observation/history/forecast lengths are not universal frozen values.
> CASE-V1 uses 120 observed steps (60 s) and 20 future VA steps (10 s).
> CASE stores 120 aligned label-history steps, but the frozen primary
> B1/B2/B3/QSAL runner does not feed those labels into the model. > OMG **targets** have now been generated on a configurable 2-Hz grid
> (46,098 PCHIP-reconstructed samples across 291 partition/sequence groups,
> six passing unit tests); OMG model-input **T/K/H windows remain unfrozen**.
> See the [CASE source-aligned specification](../phases/phase1_case.md) and
> [OMG blueprint status note](../phases/phase2_omg.md).

## Purpose

This document records the shared temporal representation and
dataset-specific task configurations. It does not impose identical T/K/H
values on every dataset.

Whereas `emotion_temporal_resolution.md` explains *why* a 2 Hz emotional representation was selected, this document specifies the operational parameters used during preprocessing, dataset generation, multimodal learning, recognition, forecasting, and evaluation.

The objective is to establish a consistent temporal framework that is shared across:

- CASE
- OMG-Emotion
- Baseline B1
- Baseline B2
- Baseline B3
- QSAL

The CASE audit and dataset specification are authoritative for CASE-V1.
OMG canonicalization, transcript integration, media-eligibility auditing and
config-driven target reconstruction have been executed locally. OMG T/K/H,
source-disjoint evaluation and audiovisual synchronization remain unapproved.

---

# 1. Shared representation and dataset-specific settings

```yaml
temporal:
  frequency_hz: 2.0
  step_duration_sec: 0.5

case_v1:
  observation_steps: 120
  observation_seconds: 60
  stored_label_history_steps: 120
  primary_model_uses_label_history: false
  forecast_steps: 20
  forecast_seconds: 10
  stride_steps: 1

omg:
  targets_status: reconstructed_locally_not_native_frame_ground_truth
  targets_frequency_hz: 2.0
  target_reconstruction: utterance_midpoint_pchip
  observation_steps: null  # to be selected after feasibility and gap audit
  label_history_steps: null  # labels not a primary causal model input
  forecast_steps: null
  stride_steps: null

continuous_labels:
  - valence
  - arousal

case_discrete_labels: []
```

---

# 2. Temporal Interpretation

## 2.1 Emotional Representation Frequency

```yaml
frequency_hz: 2.0
step_duration_sec: 0.5
```

Meaning:

```text
1 timestep
=
500 ms
```

CASE-V1 therefore represents emotional state trajectories at:

```text
2 emotional states per second
```

OMG **does** currently produce retrospective VA target samples at 2 Hz with
config-driven PCHIP; its audio/video/text **feature timeline alignment is not
yet verified**. Do not equate smooth reconstructed samples with independent
frame annotations or give model inputs access to future-label information.

---

## 2.2 CASE-V1 observation window (T)

```yaml
observation_window_t: 120
```

Meaning:

```text
120 steps
×
0.5 seconds
=
60 seconds
```

The CASE-V1 model receives 60 seconds of eight physiological channels,
represented by 120 scalar samples per channel. It does not receive 500 raw
physiology samples per temporal step. Do not copy this length to OMG without
dataset-specific validation.

Sources of sensory evidence may include:

- ECG
- EDA
- Respiration
- EMG
- EEG
- Audio
- Video
- Text

depending on dataset availability.

---

## 2.3 Stored label history and model input policy (K)

```yaml
case_stored_label_history_steps: 120
case_primary_label_history_input: false
```

Meaning:

```text
120 steps
×
0.5 seconds
=
60 seconds
```

The CASE NPZ and adapter retain the observed VA sequence. It is used to
derive the recognition target from the final observed sample. In the frozen
primary four-method protocol, the model does not consume ground-truth VA
history; the runner disables the history encoder and injection for all four
methods. History-conditioned experiments are a separate ablation.

Alignment:

```text
observed VA: indices [s, s + 120)
recognition: index s + 119
forecast:    indices [s + 120, s + 140)
```

If an explicitly history-conditioned ablation is run, the stored sequence
could provide context for estimating:

- emotional momentum
- temporal trends
- affective velocity
- affective acceleration

These are possible model uses, not the no-history primary protocol.

---

## 2.4 CASE-V1 forecast horizon (H)

```yaml
forecast_horizon_h: 20
```

Meaning:

```text
20 steps
×
0.5 seconds
=
10.0 seconds
```

The CASE-V1 forecast head predicts 20 future valence/arousal steps. The first
forecast point immediately follows the last observed point. OMG forecast
length remains to be defined from its data and target protocol. At 2 Hz, the
OMG reconstructed sequence length distribution has median 120 frames; only
146/291 reach 120 frames, 127/291 reach 140 and 46/291 reach 260. Any OMG
window policy must explicitly address gaps, effective span and causal history.

The single CASE-V1 model output covers all 20 points. Evaluation may report
the full trajectory and selected prefixes; prefix metrics do not require
training separate models.

```text
prefixes 4, 6, 10, and 20 (full horizon)
```

---

## 2.5 Sliding Window Stride

```yaml
stride: 1
```

Meaning:

```text
1 step
=
0.5 seconds
```

Adjacent training windows overlap heavily.

Example:

```text
Window 1:
0.0s → 70.0s

Window 2:
0.5s → 70.5s

Window 3:
1.0s → 71.0s
```

This maximizes training sample density while preserving temporal continuity.

---

# 3. Evaluation Horizons

The CASE-V1 model outputs the full 20-step future trajectory. Optional prefix
metrics may be calculated for:

```text
4, 6, 10, and 20 steps
```

Performance may be reported at prefixes of 4, 6, 10, and 20 steps. The
prespecified primary checkpoint objective and complete-horizon result must
remain distinguishable from additional prefix metrics.

## Short-Term Prefix

```yaml
prefix_steps: 4
```

Meaning:

```text
2.0 seconds
```

Represents a 2-second prefix of the 10-second CASE-V1 forecast.

---

## Medium-Term Prefix

```yaml
prefix_steps: 6
```

Meaning:

```text
3.0 seconds
```

Represents a 3-second prefix. Whether this is the primary operational horizon
is a research decision, not a fact established by implementation.

The 3-second operational interpretation is a proposal. Any literature-based
claim that it matches intervention or driver-state timescales must be
supported with appropriate sources in the thesis.

---

## Long-Term Prefix

```yaml
prefix_steps: 10
```

Meaning:

```text
5.0 seconds
```

Represents a 5-second prefix of the 10-second CASE-V1 forecast.

This horizon evaluates whether emotional momentum persists over extended future intervals.

---

# 4. Label Space Contract

## Continuous Labels

The primary supervisory targets are:

```yaml
continuous_labels:
  - valence
  - arousal
```

Reason:

```text
CASE:
Valence + Arousal

OMG:
Valence + Arousal
```

The local OMG canonicalization and PCHIP pipeline has produced valence/arousal
targets from author utterance annotations, sampled at 2 Hz. This validates
the *implemented reconstruction*, not physical ground-truth sampling accuracy
or source-video temporal alignment.

---

## Discrete Labels

### CASE

```yaml
discrete_labels: []
```

No native frame-level categorical labels are used.

---

### OMG-Emotion

```yaml
discrete_labels:
  - emotion_class
```

The OMG metadata/transcripts have been audited, but categorical emotion labels
remain optional and are **not yet part of the frozen benchmark target contract**.
Do not silently enable an auxiliary classification head.

---
# 5. Temporal design rationale and evidence limits

The following rationale records the design motivation, not proof that the
selected frequency or window lengths are optimal. Any literature-based
physiological or cognitive claim must be supported by citations in the thesis.

## 5.1 Operational Frequency

```yaml
frequency_hz: 2.0
step_duration_sec: 0.5
```

The selected temporal resolution corresponds to:

```text
1 timestep = 500 ms
```

Earlier design notes motivated this rate with the following claims; verify
each against cited literature before using it as scientific justification:

- Cognitive appraisal typically occurs over 500–1500 ms.
- Conscious emotional awareness develops over several hundred milliseconds to seconds.
- Emotion-related electrodermal responses exhibit onset latencies of approximately 1–3 seconds.
- Cardiac affective regulation occurs on multi-second timescales.
- Continuous affective computing systems commonly employ temporally smoothed affect trajectories rather than raw annotation frequencies.

CASE-V1 uses 2 Hz to align the current data representation and task. It does
not preserve rapid ECG/BVP/EMG morphology; its physiological adequacy is an
acknowledged, unquantified limitation. Cross-dataset use requires separately
verified synchronization.

---

## 5.2 CASE-V1 observation window

```yaml
observation_window_t: 120
```

Equivalent duration:

```text
60.0 seconds
```

The current CASE-V1 input context is 60 seconds. This is a frozen
implementation choice, not a demonstrated optimal context. The original
five-second context proposal is not the implemented CASE window and its
rationale does not establish that 60 seconds is optimal. Evaluate alternatives
only as separately predeclared ablations.

---

## 5.3 Stored label-history length and input policy

```yaml
stored_label_history_steps: 120
primary_model_uses_history: false
```

Equivalent duration:

```text
60.0 seconds
```

CASE-V1 stores 120 aligned observed labels for target alignment and
recognition supervision. The frozen primary benchmark does not provide these
ground-truth labels as model inputs.

If history conditioning is evaluated separately, it may investigate:

- emotional momentum,
- trajectory trends,
- affective velocity,
- affective acceleration.

No claim about diminishing returns or history capacity is established by the
current implementation.

---

## 5.4 CASE-V1 forecast horizon

```yaml
forecast_horizon_h: 20
```

Equivalent duration:

```text
10.0 seconds
```

The current CASE-V1 target contains 20 future points (10 seconds). This is
the frozen task definition, not evidence that a 10-second forecast is
predictable or operationally optimal.

The original five-second justification is retained as design history only;
it does not match the implemented 10-second CASE target.

---

## 5.5 Evaluation prefixes

The CASE-V1 runner trains and selects using the full 20-step future
trajectory. Additional reporting may include prefixes:

```text
4, 6, 10, and 20 steps
```

Supplementary reporting may use these prefixes:

| Prefix | Duration | Interpretation |
|----------|----------|---------------|
| 4 steps | 2.0 s | Short-term prefix |
| 6 steps | 3.0 s | Medium-term prefix |
| 10 steps | 5.0 s | Half of the CASE-V1 forecast |
| 20 steps | 10.0 s | Full CASE-V1 trajectory |

Report prefixes as supplementary metrics unless a separate primary horizon is
pre-registered. Prefix selection alone does not establish forecasting skill.
---


# 6. Scientific Justification Summary

| Parameter | CASE-V1 setting | Meaning / status |
|------------|------------|------------|
| Frequency | 2 Hz | One harmonized sample every 500 ms |
| Observation context (T) | 120 steps | 60 seconds of eight scalar channel streams |
| Stored label history (K) | 120 steps | 60 seconds, retained for target alignment; not a primary model input |
| Forecast horizon (H) | 20 steps | 10 seconds of future valence/arousal |
| Stride | 1 step | 500-ms shift |
| Continuous labels | Valence, arousal | Scaled to `[-1, 1]` in CASE-V1 |
| Discrete labels | None for CASE | OMG optional class task not enabled in the benchmark contract |

---

# 7. Architectural Interpretation

The frozen CASE-V1 primary path operates according to the following logic:

```text
CASE-V1 physiology (8 x 2-Hz channels)
        │
        ▼
 Observation Window
      T = 120
      (60 sec)
        │
        ▼
 Multimodal Fusion
        │
        ▼
 History input: disabled
 (primary benchmark)
        │
        ▼
 Temporal Transformer
        │
        ▼
 Recognition Output
        │
        ├───────────────┐
        ▼               ▼
 Current State     Future Trajectory
 Prediction        H = 20
                   (10 sec)
```

---

# 8. Experimental Freeze Statement

The current CASE-V1 temporal task is frozen as:

```yaml
frequency_hz: 2.0
step_duration_seconds: 0.5
observation_steps: 120
stored_label_history_steps: 120
primary_model_uses_label_history: false
forecast_steps: 20
stride_steps: 1

continuous_labels:
  - valence
  - arousal
```

This freeze applies to CASE-V1, not OMG. The OMG 2-Hz **retrospective target
reconstruction is implemented and tested**, while OMG T/K/H, stride,
permitted history sources, annotation gaps and audio/video/text synchronization
remain open. The primary four-method comparison should match the existing
CASE no-ground-truth-history information-access rule unless explicitly
designated as a separate matched ablation.

Any modification to CASE-V1 parameters is a separately labeled ablation.