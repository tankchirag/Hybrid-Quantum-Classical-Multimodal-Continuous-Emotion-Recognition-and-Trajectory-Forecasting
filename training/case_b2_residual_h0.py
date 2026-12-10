"""Isolated H0 B2 residual forecasting ablation.

The base B2 forecaster estimates a horizon-dependent residual, which is added
only to the model's own current-time recognition estimate. No label history or
future ground truth is read in forward().
"""
from __future__ import annotations

import torch

from training.train_case_b2_fixed_no_history import FixedNoHistoryB2


class ResidualNoHistoryB2(FixedNoHistoryB2):
    """Forecast y(t+k) = recognition_hat(t) + decoder_delta_hat(t+k)."""

    def forward(self, batch):
        out = super().forward(batch)
        recognition = out['recognition']['continuous']
        forecast = out['forecasting']['continuous']
        for name in ('valence', 'arousal'):
            current = recognition[name]
            delta = forecast[name]
            if current.ndim != 1 or delta.ndim != 2:
                raise RuntimeError(f'{name}: expected recognition [B], delta [B,H]')
            if current.shape[0] != delta.shape[0] or delta.shape[1] != self.forecast_horizon:
                raise RuntimeError(f'{name}: recognition/delta dimension mismatch')
            forecast[name] = current.unsqueeze(1) + delta
        return out
