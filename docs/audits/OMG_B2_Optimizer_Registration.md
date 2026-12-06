# OMG Phase 2 — B2 Optimizer Registration Audit

Date: 2026-12-04

## Problem

The B2 concatenation fusion module creates its
to_transformer projection during the first forward pass.

If the optimizer is initialized before that forward pass,
the newly created weight and bias parameters are omitted
from its parameter groups.

## Correct initialization order

1. Construct the model.
2. Transfer the model and example batch to the target device.
3. Run a no-gradient initialization forward pass.
4. Construct the optimizer.
5. Verify complete trainable-parameter registration.
6. Start training.

## Regression validation

The test deliberately creates an optimizer too early
and verifies that the missing parameters are detected.

The corrected sequence verifies:

- Complete optimizer parameter registration.
- Valid forward and backward propagation.
- Finite loss.
- Gradients on the lazily created projection.
- A successful optimizer weight update.

## Reproducibility

Implementation:
training/omg_optimizer_safety.py

Tests:
tests/test_omg_optimizer_registration.py

Audit:
tools/audit/audit_omg_optimizer_registration.py

Machine-readable results:
reports/omg_b2_optimizer_registration.json

## Scope and limitations

The current test covers the B2 fusion submodule.

Full BaselineB2 construction, observation-mask semantics,
recognition and forecasting losses, checkpoint behavior
and shared Trainer integration require separate testing.

This result does not authorize full benchmark training.
