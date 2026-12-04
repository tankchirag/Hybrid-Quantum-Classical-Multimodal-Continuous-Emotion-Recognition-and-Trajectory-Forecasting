"""Development-only bridge into the existing CASE collate contract.

This adapts *batch structure*, not pretrained feature semantics. Current CASE
wrappers do not demonstrably consume these modality masks; do not train a
benchmark by passing this output directly to an unmodified wrapper.
"""
from __future__ import annotations

from typing import Mapping
import torch
from datasets.loaders.collate import collate as case_collate


def to_case_sample(sample: Mapping) -> dict:
    """Convert one validated OMG window sample to CASE's WindowSample schema."""
    if set(sample) != {'inputs', 'targets', 'metadata'}:
        raise ValueError('Unexpected OMG sample fields')
    inputs, targets = sample['inputs'], sample['targets']
    required = {'video', 'audio', 'text'}
    if set(inputs) != required | {f'{m}_mask' for m in required}:
        raise ValueError('Expected exactly three features and three masks')
    if set(targets) != {'recognition', 'forecast'}:
        raise ValueError('Unexpected target keys')
    if sample['metadata'].get('partition') not in ('train', 'validation'):
        raise ValueError('Local test cannot enter development adapter')
    recognition, forecast = targets['recognition'], targets['forecast']
    if recognition.ndim != 2 or recognition.shape[-1] != 2 or forecast.ndim != 2 or forecast.shape[-1] != 2:
        raise ValueError('Expected [T,2] and [H,2] valence/arousal targets')
    history = recognition.shape[0]
    modalities, masks = {}, {}
    for mod in sorted(required):
        x = inputs[mod]
        mask = inputs[f'{mod}_mask']
        if x.ndim != 2 or x.shape[0] != history or mask.shape != (history,) or mask.dtype != torch.bool:
            raise ValueError(f'Bad {mod} feature or mask shape')
        if not torch.isfinite(x).all() or torch.any(x[~mask] != 0):
            raise ValueError(f'Bad/missing {mod} embeddings')
        modalities[mod] = x
        masks[mod] = mask
    if not torch.isfinite(recognition).all() or not torch.isfinite(forecast).all():
        raise ValueError('Nonfinite VA target')
    return {
        'modalities': modalities,
        # IMPORTANT: no retrospective ground-truth VA history as predictor input
        'continuous_labels': {}, 'discrete_labels': {},
        'recognition_targets': {'continuous': {'valence': recognition[:, 0:1], 'arousal': recognition[:, 1:2]}, 'discrete': {}},
        'forecast_targets': {'continuous': {'valence': forecast[:, 0:1], 'arousal': forecast[:, 1:2]}, 'discrete': {}},
        'metadata': dict(sample['metadata']),
        '_history_masks': masks,
    }


def omg_case_collate(samples: list[Mapping]) -> dict:
    """Reuse CASE collate, retain masks separately and refuse silent mask loss."""
    converted = [to_case_sample(s) for s in samples]
    batch = case_collate(converted)
    batch['modality_masks'] = {m: torch.stack([x['_history_masks'][m] for x in converted]) for m in sorted(converted[0]['_history_masks'])}
    return batch


def assert_mask_aware_model_contract(model) -> None:
    """Block accidental training with an unverified, mask-blind CASE model.

    A future vetted model adapter may expose `supports_observation_masks=True`
    after its forward pass is tested to use the masks throughout the network.
    """
    if getattr(model, 'supports_observation_masks', False) is not True:
        raise RuntimeError('Model has not proven mask-aware handling of OMG missing observations; training blocked')
