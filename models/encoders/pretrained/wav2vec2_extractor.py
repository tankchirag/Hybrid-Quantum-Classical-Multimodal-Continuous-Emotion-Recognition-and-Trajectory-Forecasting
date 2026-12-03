"""Frozen wav2vec2 waveform encoder; dataset- and task-independent.

Checkpoint compatibility: the CTC model checkpoint may contain legacy
weight_g/weight_v for its positional convolution.  Modern torch stores these as
parametrizations.weight.original0/original1.  Verify *and repair* from the
original checkpoint; never accept an accidentally random positional kernel.
"""
from __future__ import annotations

import numpy as np


def verify_position_conv_from_checkpoint(model, checkpoint_tensors):
    """Repair positional convolution from legacy checkpoint tensors, fail closed.

    Parameters
    ----------
    model: HuggingFace Wav2Vec2Model
    checkpoint_tensors: mapping of checkpoint keys to CPU torch tensors
    """
    import torch

    conv = model.encoder.pos_conv_embed.conv
    state = conv.state_dict()
    mappings = {
        'parametrizations.weight.original0': 'wav2vec2.encoder.pos_conv_embed.conv.weight_g',
        'parametrizations.weight.original1': 'wav2vec2.encoder.pos_conv_embed.conv.weight_v',
    }
    # The checkpoint may be of the bare Wav2Vec2Model rather than ForCTC.
    repaired = []
    for dest, key in mappings.items():
        if dest not in state:
            raise RuntimeError(f'Cannot locate positional convolution tensor {dest}')
        source = checkpoint_tensors.get(key)
        if source is None:
            source = checkpoint_tensors.get(key.removeprefix('wav2vec2.'))
        if source is None:
            raise RuntimeError(f'Pretrained checkpoint lacks {key}; do not accept random weights')
        if tuple(source.shape) != tuple(state[dest].shape):
            raise RuntimeError(f'Position convolution {key}: checkpoint {tuple(source.shape)} != model {tuple(state[dest].shape)}')
        # Save verified values in a copy; Conv1d parametrization uses two originals.
        state[dest] = source.detach().to(dtype=state[dest].dtype, device=state[dest].device)
        repaired.append(dest)
    conv.load_state_dict(state, strict=True)
    post = conv.state_dict()
    for dest in repaired:
        if not torch.equal(post[dest].cpu(), state[dest].cpu()):
            raise RuntimeError(f'Positional convolution verification failed for {dest}')
    return {'legacy_position_conv_verified': True, 'verified_parameters': repaired}


def load_position_conv_checkpoint(model_id, revision=None):
    """Read required tensor pair from original safetensors; no pickle files."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(repo_id=model_id, filename='model.safetensors', revision=revision)
    tensor_keys = (
        'wav2vec2.encoder.pos_conv_embed.conv.weight_g',
        'wav2vec2.encoder.pos_conv_embed.conv.weight_v',
        'encoder.pos_conv_embed.conv.weight_g',
        'encoder.pos_conv_embed.conv.weight_v',
    )
    result = {}
    with safe_open(path, framework='pt', device='cpu') as src:
        available = set(src.keys())
        for k in tensor_keys:
            if k in available:
                result[k] = src.get_tensor(k)
    return result


class Wav2Vec2Extractor:
    modality = 'audio'

    def __init__(self, model_id, device='cpu', revision=None):
        import torch
        from transformers import AutoProcessor, Wav2Vec2Model
        self.torch = torch
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = Wav2Vec2Model.from_pretrained(model_id, revision=revision)
        # The checkpoint is a CTC model, hence lm_head is intentionally ignored.
        # masked_spec_embed is used only for training-time masking; eval() disables it.
        # Positional convolution, however, MUST come from pretrained weights.
        tensors = load_position_conv_checkpoint(model_id, revision)
        self.checkpoint_verification = verify_position_conv_from_checkpoint(self.model, tensors)
        self.model.eval().to(self.device)
        self.dim = int(self.model.config.hidden_size)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def encode(self, samples, sample_rate):
        with self.torch.inference_mode():
            z = self.processor(samples, sampling_rate=sample_rate, return_tensors='pt', padding=True)
            z = {k: v.to(self.device) for k, v in z.items()}
            output = self.model(**z).last_hidden_state.mean(dim=1).squeeze(0)
        result = output.detach().float().cpu().numpy()
        if result.shape != (self.dim,) or not np.isfinite(result).all():
            raise RuntimeError('wav2vec2 produced invalid feature vector')
        return result
