"""Dataset-agnostic feature-input factory.

Default raw mode preserves legacy CASE encoder construction.
Cached mode accepts frozen [B,T,D] embeddings with explicit observed-step masks.
"""
from collections.abc import Mapping
import torch
from torch import nn

from models.encoders.multimodal_feature_extractors_v2 import MultimodalFeatureExtractorsV2


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


class CachedFeatureProjector(nn.Module):
    def __init__(self, feature_dims, embedding_dim, modalities, missing_observation_encoding="zero"):
        super().__init__()
        selected = {k: int(d) for k, d in feature_dims.items() if bool(_get(modalities, k, False))}
        enabled = {k for k in (modalities if isinstance(modalities, Mapping) else vars(modalities)) if _get(modalities, k)}
        if set(selected) != enabled or not selected:
            raise ValueError(f'feature_dims must match enabled modalities exactly: expected={enabled}, got={set(selected)}')
        if any(d <= 0 for d in selected.values()) or embedding_dim <= 0:
            raise ValueError('feature dimensions must be positive')
        if missing_observation_encoding not in ("zero", "learned"):
            raise ValueError("missing_observation_encoding must be 'zero' or 'learned'")
        self.missing_observation_encoding = missing_observation_encoding
        self.modalities = {k: True for k in selected}
        # Only cached mode uses these. Legacy CASE raw extractor is untouched.
        self.missing_embeddings = nn.ParameterDict(
            {k: nn.Parameter(torch.zeros(embedding_dim)) for k in selected}
        ) if missing_observation_encoding == "learned" else nn.ParameterDict()
        self.projections = nn.ModuleDict({k: nn.Linear(dim, embedding_dim, bias=False) for k, dim in selected.items()})

    def forward(self, modalities, modality_masks=None):
        if modality_masks is None:
            raise ValueError('Cached embeddings require explicit modality_masks')
        if set(modalities) != set(self.projections) or set(modality_masks) != set(self.projections):
            raise ValueError('Cached embeddings and masks must match enabled modalities exactly')
        result = {}
        bt = None
        for name, linear in self.projections.items():
            x, mask = modalities[name], modality_masks[name]
            if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[-1] != linear.in_features:
                raise ValueError(f'Invalid feature shape: {name}')
            if mask.shape != x.shape[:2] or mask.dtype != torch.bool or mask.device != x.device:
                raise ValueError(f'Invalid mask shape, dtype or device: {name}')
            if bt is not None and x.shape[:2] != bt:
                raise ValueError('Time and batch dimensions must match all modalities')
            bt = x.shape[:2]
            if not torch.isfinite(x).all():
                raise ValueError(f'Non-finite features: {name}')
            # Zero invalid values BEFORE projection and AFTER projection.
            # Never mistake this for attention-level key masking in the fusion modules.
            observed = x * mask.unsqueeze(-1).to(x.dtype)
            projected = linear(observed)
            if self.missing_observation_encoding == "learned":
                # Explicit missingness information, without leaking the hidden value.
                # This is NOT a replacement for structural attention masking.
                missing = self.missing_embeddings[name].to(dtype=projected.dtype)
                result[name] = torch.where(mask.unsqueeze(-1), projected, missing)
            else:
                # Preserve the exact old cached-input zero-fill path.
                result[name] = projected * mask.unsqueeze(-1).to(x.dtype)
        return result


def build_feature_input(config, embedding_dim, modalities):
    model_cfg = _get(config, 'model', config)
    mode = _get(model_cfg, 'feature_input_mode', 'raw')
    if mode == 'raw':
        return MultimodalFeatureExtractorsV2(embedding_dim=embedding_dim, modalities=modalities)
    if mode == 'pretrained_cached':
        dims = _get(model_cfg, 'cached_feature_dims', None)
        if dims is None:
            raise ValueError('cached_feature_dims must be supplied for pretrained_cached mode')
        if not isinstance(dims, Mapping):
            dims = vars(dims)
        missing_mode = _get(model_cfg, 'missing_observation_encoding', 'zero')
        return CachedFeatureProjector(dims, embedding_dim, modalities, missing_mode)
    raise ValueError(f'Unknown feature_input_mode: {mode}')


def extract_from_batch(extractors, batch):
    modalities = batch['modalities']
    if isinstance(extractors, CachedFeatureProjector):
        return extractors(modalities, batch.get('modality_masks'))
    # Preserve the original CASE raw-input behavior exactly.
    return extractors(modalities)
