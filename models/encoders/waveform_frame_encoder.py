"""Lightweight causal-input CASE waveform frame encoder. Input B,T,500 -> B,T,D."""
from __future__ import annotations

import torch
from torch import nn


class WaveformFrameEncoder(nn.Module):
    def __init__(self, input_samples: int = 500, embedding_dim: int = 128):
        super().__init__()
        self.input_samples = input_samples
        self.morphology = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=11, padding=5), nn.GELU(),
            nn.AvgPool1d(4),
            nn.Conv1d(16, 32, kernel_size=7, padding=3), nn.GELU(),
            nn.AvgPool1d(4),
            nn.Conv1d(32, 48, kernel_size=5, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )
        # Raw-frame level preserved alongside learnt local morphology.
        self.level = nn.Sequential(nn.Linear(2, 16), nn.GELU())
        self.projection = nn.Sequential(nn.Linear(48 * 4 + 16, embedding_dim), nn.LayerNorm(embedding_dim))

    def forward(self, x: torch.Tensor):
        if x.ndim != 3 or x.size(-1) != self.input_samples:
            raise ValueError(f'Expected (B,T,{self.input_samples}), got {tuple(x.shape)}')
        b, t, s = x.shape
        flat = x.reshape(b * t, 1, s)
        encoded = self.morphology(flat)
        mean = flat.mean(-1)
        std = flat.std(-1, unbiased=False)
        level = self.level(torch.cat((mean, std), dim=-1))
        return self.projection(torch.cat((encoded, level), -1)).reshape(b, t, -1)
