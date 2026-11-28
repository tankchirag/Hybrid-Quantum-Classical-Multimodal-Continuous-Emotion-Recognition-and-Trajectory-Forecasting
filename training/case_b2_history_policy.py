"""Target-safe emotion-history conditioning for CASE B2.

Research modes
--------------
H0:
    Physiology-only B2 (existing unified runner).

H1:
    Physiology plus oracle historical VA, excluding the current
    recognition target. Preserves the existing GRU and ratio scaling.

This module does not change the CASE dataset, loss functions,
temporal forecast targets, or existing B2 checkpoints.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from training.train_case_b2_fixed_no_history import FixedNoHistoryB2


def prepare_lagged_emotion_history(
    batch: Mapping[str, Any],
    *,
    expected_steps: int = 120,
) -> dict[str, Any]:
    """Create a model-input batch with current VA labels excluded.

    Parameters
    ----------
    batch:
        Standard CASE training batch with ``continuous_labels``.
    expected_steps:
        Number of annotation-history steps stored per window.

    Returns
    -------
    dict
        Shallow copy of the batch with new history tensors.

    Notes
    -----
    Recognition and forecast targets remain unmodified.
    Input tensors are not modified in place.
    """
    if "continuous_labels" not in batch:
        raise KeyError("Missing continuous_labels in CASE batch")

    labels = batch["continuous_labels"]
    if not isinstance(labels, Mapping):
        raise TypeError("continuous_labels must be a mapping")

    lagged: dict[str, torch.Tensor] = {}

    for name in ("valence", "arousal"):
        if name not in labels:
            raise KeyError(f"Missing historical label: {name}")

        values = labels[name]

        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{name} history must be a torch.Tensor")

        if values.ndim != 2 or values.shape[1] != expected_steps:
            raise ValueError(
                f"{name}: expected [batch,{expected_steps}], "
                f"received {tuple(values.shape)}"
            )

        if not torch.isfinite(values).all():
            raise ValueError(f"{name}: nonfinite history")

        # Only timestamps strictly preceding the current recognition
        # target are provided to the auxiliary GRU.
        lagged[name] = values[:, :-1].contiguous()

    model_batch = dict(batch)
    model_batch["continuous_labels"] = lagged
    return model_batch


class TargetSafeHistoryB2(FixedNoHistoryB2):
    """B2 with an enabled, target-safe historical VA GRU.

    Uses the existing fusion projection registration correction.
    The supplied configuration must enable the history encoder.
    """

    def __init__(self, config: Any) -> None:
        super().__init__(config)

        if not self.history_enabled:
            raise ValueError("History encoder must be enabled for H1")

        if self.history_encoder is None:
            raise RuntimeError("HistoryEncoder was not constructed")

        if self.history_injection is None:
            raise RuntimeError("HistoryInjection was not constructed")

    def forward(self, batch: Mapping[str, Any]) -> Any:
        """Predict using only historical VA strictly before current t."""
        model_batch = prepare_lagged_emotion_history(batch)
        return super().forward(model_batch)
