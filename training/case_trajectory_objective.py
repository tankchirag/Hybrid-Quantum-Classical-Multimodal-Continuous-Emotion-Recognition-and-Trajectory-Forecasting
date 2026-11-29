"""Trajectory-aware loss for continuous CASE emotion forecasting.

Adds adjacent-future-step difference MSE to the original four-term
recognition/forecasting MSE objective.

No modifications to model architecture, targets or dataset.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from training.train_case_b2_fixed_mse_safe import (
    GlobalMSETrainer,
    MSEMultiTaskLoss,
)

CHANNELS = ("valence", "arousal")


class TrajectoryDeltaLoss(nn.Module):
    """MSE objective plus weighted adjacent-step trajectory loss.

    Parameters
    ----------
    delta_weight:
        Nonnegative coefficient for temporal-difference MSE.

    Notes
    -----
    All forecasting outputs must have shape [B, K], K >= 2.

    Delta supervision uses only forecast targets:
    target[:, 1:] - target[:, :-1].

    It never uses validation annotations as model inputs.
    """

    def __init__(self, delta_weight: float = 10.0):
        super().__init__()

        if not math.isfinite(delta_weight) or delta_weight < 0:
            raise ValueError("delta_weight must be finite and >= 0")

        self.delta_weight = float(delta_weight)
        self.base = MSEMultiTaskLoss()

    def forward(
        self,
        outputs: dict,
        recognition_targets: dict,
        forecast_targets: dict,
    ) -> dict[str, torch.Tensor]:
        base_losses = self.base(
            outputs,
            recognition_targets,
            forecast_targets,
        )

        delta_loss = base_losses["total_loss"].new_zeros(())

        for label in CHANNELS:
            pred = outputs["forecasting"]["continuous"][label]
            truth = forecast_targets["continuous"][label]

            if pred.shape != truth.shape:
                raise ValueError(
                    f"{label}: prediction/target shape mismatch"
                )

            if pred.ndim != 2 or pred.shape[1] < 2:
                raise ValueError(
                    f"{label}: expected forecast [B,K], K >= 2"
                )

            if not torch.isfinite(pred).all():
                raise FloatingPointError(
                    f"Nonfinite forecast prediction: {label}"
                )

            if not torch.isfinite(truth).all():
                raise FloatingPointError(
                    f"Nonfinite forecast target: {label}"
                )

            predicted_change = pred[:, 1:] - pred[:, :-1]
            target_change = truth[:, 1:] - truth[:, :-1]

            delta_loss = delta_loss + F.mse_loss(
                predicted_change,
                target_change,
            )

        total = (
            base_losses["total_loss"]
            + self.delta_weight * delta_loss
        )

        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite combined loss")

        return {
            "total_loss": total,
            "recognition_loss": base_losses["recognition_loss"],
            "forecasting_loss": base_losses["forecasting_loss"],
            "delta_loss": delta_loss,
        }


class DeltaAwareTrainer(GlobalMSETrainer):
    """Use the verified H1 trainer with a trajectory-aware objective.

    Keeps its optimizer, gradient clipping, validation aggregator,
    checkpoint selection and scheduler behavior unchanged.

    The inherited validation loss remains the original four-term
    global MSE, not the augmented training objective.
    """

    def __init__(self, *args, delta_weight: float = 10.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = TrajectoryDeltaLoss(
            delta_weight=delta_weight
        )
