"""CASE-V2 B2: reuse the existing fixed no-history B2; replace ONLY sensor encoders.

No edits to BaselineB2, fusion, tokenization, Transformer, heads or losses.
All encoders are registered during __init__ before optimizer construction.
"""
from __future__ import annotations

from torch import nn

from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from models.encoders.waveform_frame_encoder import WaveformFrameEncoder

CHANNELS = ('ecg', 'bvp', 'gsr', 'rsp', 'skt', 'emg_zygo', 'emg_coru', 'emg_trap')


class CaseV2B2(FixedNoHistoryB2):
    def __init__(self, config):
        super().__init__(config)
        active = self.modalities if isinstance(self.modalities, dict) else vars(self.modalities)
        enabled = tuple(name for name, value in active.items() if value)
        if set(enabled) != set(CHANNELS) or len(enabled) != len(CHANNELS):
            raise ValueError(f'CASE-V2 expects exactly eight physiological channels, got {enabled}')
        if self.history_enabled or self.history_encoder is not None or self.history_injection is not None:
            raise RuntimeError('No-history requirement violated')
        if set(self.extractors.encoders.keys()) != set(CHANNELS):
            raise RuntimeError('Existing B2 extractor registration disagrees with CASE channels')
        embedding_dim = int(self.embedding_dim)
        for name in CHANNELS:
            self.extractors.encoders[name] = WaveformFrameEncoder(
                input_samples=500, embedding_dim=embedding_dim
            )
        if not isinstance(self.extractors.encoders, nn.ModuleDict):
            raise RuntimeError('Waveform encoders were not registered')
