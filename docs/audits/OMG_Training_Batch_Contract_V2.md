# OMG Phase 2 — Training Batch Contract V2

Date: 2026-12-04

## Objective

Provide an OMG-specific batch adapter for the existing
CASE Trainer without modifying CASE or CASE-V2 behavior.

## Input policy

- Frozen video, audio and text embeddings.
- Explicit boolean observation masks.
- History T=10 at 2 Hz.
- No ground-truth VA history as predictor input.
- No future modality features as predictor input.

## Recognition objective

The recognition head predicts one valence and one arousal
value per input window.

Supervision is the final timestep of the observed
history window.

Original target shape per dimension: [B,10,1].
Aligned target shape per dimension: [B].

## Forecasting objective

The forecasting head predicts the complete future
ten-step valence and arousal trajectory.

Original target shape per dimension: [B,10,1].
Aligned target shape per dimension: [B,10].

## Reproducibility

Adapter:
datasets/adapters/omg_training_batch.py

Regression tests:
tests/test_omg_training_batch.py

Exhaustive validation:
tools/audit/audit_omg_training_batch_contract.py

Machine-readable results:
reports/omg_training_batch_contract_v2.json

## Scope and limitations

Target alignment is applied only to the OMG training
batch interface.

The original CASE collate function and Trainer remain
unchanged.

This alignment audit does not establish full Trainer
training-epoch compatibility, validation-metric correctness,
attention-level masking or benchmark approval.

The native OMG VA targets remain retrospective
utterance-level annotations, not framewise
continuously observed ground truth.
