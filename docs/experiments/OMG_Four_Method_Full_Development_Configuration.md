# OMG Phase 2 — Four-Method Full-Development Configurations

Date: 2026-12-04

## Objective

Provide full, independently configurable OMG-Emotion development
configurations for classical B1, concatenation B2, quantum B3,
and QSAL fusion methods.

## Configuration sources

Each OMG configuration is derived from its corresponding CASE
configuration, preserving method-specific architectural and
training controls.

| Method | Source | OMG output |
|---|---|---|
| B1 | configs/case_b1.yaml | configs/omg_b1_full_dev.yaml |
| B2 | configs/case_b2.yaml | configs/omg_b2_full_dev.yaml |
| B3 | configs/case_b3.yaml | configs/omg_b3_full_dev.yaml |
| QSAL | configs/case_qsal.yaml | configs/omg_qsal_full_dev.yaml |

## OMG-specific changes

- Video (512D), audio (768D), text (384D).
- Frozen cached pretrained feature input.
- Explicit observation masks and learned missing embeddings.
- Recognition and forecasting of valence and arousal.
- Observation history T=10 and forecast horizon H=10 at 2 Hz.
- No ground-truth VA history predictor inputs (K_input=0).
- Source-disjoint development train/internal-validation only.
- No local-test access.
- Separate model output directories.

## Training and optimization controls

The source CASE configurations supply the method-specific
architecture, optimizer, scheduler, early stopping, gradient
clipping, training, logging and checkpoint controls.

The OMG configurations are generated without modifying the
CASE source configurations.

## Scientific status

These are full-development configuration candidates.

A dedicated OMG runner must validate configuration interpretation,
loss compatibility, mask-aware processing, optimizer parameter
registration and quantum-specific controls before training.

In particular, B2 has a lazily created fusion projection whose
registration in the optimizer needs explicit verification.

Cached-feature missing-value replacement is not equivalent to
structural attention masking.

Encoder checkpoint provenance and final benchmarking approval
remain unresolved.

## Reproducibility

Generator:
tools/configuration/build_omg_full_dev_configs.py

Machine-readable generation record:
reports/omg_full_dev_config_generation.json

Window artifact:
omg_native_va_windows_full_dev_candidate_v2

No full-model benchmark result is claimed by this document.
