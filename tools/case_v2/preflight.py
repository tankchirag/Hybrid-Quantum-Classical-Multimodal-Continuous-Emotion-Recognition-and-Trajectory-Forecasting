"""Read-only CASE-V2 indexed loader and waveform encoder preflight.
Usage: python -m tools.case_v2.preflight --root D:\\Datasets\\CASE
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
from models.encoders.waveform_frame_encoder import WaveformFrameEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(r'D:\Datasets\CASE'))
    p.add_argument('--batch-size', type=int, default=2)
    args = p.parse_args()
    ds = CaseV2IndexedDataset(args.root, split='train', cache_size=2)
    val = CaseV2IndexedDataset(args.root, split='validation', cache_size=0)
    print(f'Indexed development windows: train={len(ds)} validation={len(val)}')
    if (len(ds), len(val)) != (28400, 7100):
        raise AssertionError('Unexpected Fold-1 window count')
    batch = next(iter(DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)))
    enc = WaveformFrameEncoder()
    shape = batch['modalities']['ecg'].shape
    output = enc(batch['modalities']['ecg'])
    if output.shape != (args.batch_size, 120, 128):
        raise AssertionError('Encoder output contract mismatch')
    loss = output.square().mean()
    loss.backward()
    if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in enc.parameters()):
        raise AssertionError('Encoder gradient missing/nonfinite')
    print('PASS: indexed batches, train/validation isolation, shared target contract, encoder backward')
    print('ecg:', tuple(shape), 'encoded:', tuple(output.shape), 'recognition:',
          tuple(batch['recognition_targets']['continuous']['valence'].shape), 'forecast:',
          tuple(batch['forecast_targets']['continuous']['valence'].shape))
    print('NOTE: this is not yet a full B2 training-runner integration test')


if __name__ == '__main__':
    main()
