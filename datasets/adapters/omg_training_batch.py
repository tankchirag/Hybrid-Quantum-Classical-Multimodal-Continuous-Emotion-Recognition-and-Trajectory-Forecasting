"""OMG-specific CASE Trainer batch contract.

Recognition: final historical VA target [B].
Forecasting: complete future VA trajectory [B,H].

No ground-truth VA history is supplied as predictor input.
The original collated batch is not mutated.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from datasets.adapters.omg_to_case_batch import omg_case_collate

TARGETS = ("valence", "arousal")


def _continuous(mapping, name):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping")

    values = mapping.get("continuous")
    if not isinstance(values, Mapping):
        raise ValueError(f"{name}.continuous missing")

    if set(values) != set(TARGETS):
        raise ValueError(
            f"{name}: expected {TARGETS}, got {list(values)}"
        )

    if mapping.get("discrete", {}) != {}:
        raise ValueError(f"{name}: unexpected discrete targets")

    return values


def align_omg_training_batch(batch, *, T=10, H=10):
    """Align a collated OMG batch for the shared Trainer's loss interface."""
    if not isinstance(batch, dict):
        raise TypeError("Expected a collated batch dictionary")

    # Predictor inputs must contain NO retrospective VA ground truth.
    if batch.get("continuous_labels"):
        raise ValueError("Ground-truth VA history in predictor batch")

    if batch.get("discrete_labels"):
        raise ValueError("Unexpected discrete predictor labels")

    modalities = batch.get("modalities")
    masks = batch.get("modality_masks")

    expected_modalities = {"video", "audio", "text"}
    if not isinstance(modalities, Mapping) or set(modalities) != expected_modalities:
        raise ValueError("Unexpected OMG modalities")

    if not isinstance(masks, Mapping) or set(masks) != expected_modalities:
        raise ValueError("Explicit observation masks are required")

    B = next(iter(modalities.values())).shape[0]

    for name in expected_modalities:
        x = modalities[name]
        mask = masks[name]
        if x.ndim != 3 or x.shape[:2] != (B, T):
            raise ValueError(f"Incorrect input shape: {name}")
        if mask.shape != (B, T) or mask.dtype != torch.bool:
            raise ValueError(f"Incorrect observation mask: {name}")
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite input: {name}")

    rec_raw = _continuous(
        batch.get("recognition_targets"), "recognition_targets"
    )
    fore_raw = _continuous(
        batch.get("forecast_targets"), "forecast_targets"
    )

    rec_aligned = {}
    fore_aligned = {}

    for name in TARGETS:
        rec = rec_raw[name]
        fore = fore_raw[name]

        if not torch.is_tensor(rec) or rec.shape != (B, T, 1):
            raise ValueError(
                f"{name}: recognition target must have shape [B,{T},1]"
            )

        if not torch.is_tensor(fore) or fore.shape != (B, H, 1):
            raise ValueError(
                f"{name}: forecast target must have shape [B,{H},1]"
            )

        if not torch.isfinite(rec).all() or not torch.isfinite(fore).all():
            raise ValueError(f"{name}: nonfinite targets")

        # Recognition head produces one prediction per example.
        rec_aligned[name] = rec[:, -1, 0].contiguous()

        # Forecast head produces H predictions per example.
        fore_aligned[name] = fore[:, :, 0].contiguous()

    # Copy the outer mapping: preserve input tensors and metadata, but
    # never alter the source batch's target dictionaries in place.
    result = dict(batch)

    result["recognition_targets"] = {
        "continuous": rec_aligned,
        "discrete": {},
    }
    result["forecast_targets"] = {
        "continuous": fore_aligned,
        "discrete": {},
    }

    return result


def omg_training_collate(samples):
    """DataLoader collate function for OMG-specific Trainer integration."""
    batch = omg_case_collate(samples)
    return align_omg_training_batch(batch)
