"""Read-only inspection or one real CASE-V2 B2 forward/loss/backward smoke.

python -m tools.case_v2.b2_integration --check-only --root D:\\Datasets\\CASE
python -m tools.case_v2.b2_integration --smoke --root D:\\Datasets\\CASE --device cpu

Never trains across epochs, writes checkpoints, changes datasets or touches test cohort.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

CHANNELS = ('ecg', 'bvp', 'gsr', 'rsp', 'skt', 'emg_zygo', 'emg_coru', 'emg_trap')


def check_manifest(root: Path) -> tuple[int, int]:
    sizes = []
    for split, allowed in (('train', set(range(6, 26))), ('validation', set(range(1, 6)))):
        path = root / 'processed_v2' / 'manifests' / f'fold1_{split}.csv'
        if not path.is_file():
            raise FileNotFoundError(path)
        count = 0
        with path.open(newline='', encoding='utf-8-sig') as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not {'subject_id', 'video_id', 'v1_window_start', 'frame_start'} <= set(reader.fieldnames):
                raise ValueError(f'Unexpected manifest columns in {path}')
            for row in reader:
                sub = int(row['subject_id']); vid = int(row['video_id']); start = int(row['v1_window_start'])
                if sub not in allowed or vid not in range(1, 9) or start < 1 or int(row['frame_start']) != start - 1:
                    raise ValueError(f'Invalid Fold-1 subject/video/window in {path}: {row}')
                count += 1
        sizes.append(count)
    if tuple(sizes) != (28400, 7100):
        raise ValueError(f'Wrong Fold-1 eligible windows: {sizes}')
    return tuple(sizes)


def move(value, device):
    import torch
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(v, device) for key, v in value.items()}
    if isinstance(value, list):
        return [move(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move(v, device) for v in value)
    return value


def run_smoke(root: Path, device_name: str):
    import torch
    from torch.utils.data import DataLoader
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.train_case_b2_fixed_no_history import build_ablation_config
    from training.base_training_script import to_namespace
    from training.optimizer import build_optimizer
    from training.train_case_b2_fixed_mse_safe import MSEMultiTaskLoss

    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.manual_seed(42)
    device = torch.device(device_name)
    ds = CaseV2IndexedDataset(root, split='train', cache_size=1)
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))
    batch = move(batch, device)
    for name in CHANNELS:
        assert batch['modalities'][name].shape == (1, 120, 500)
    for name in ('valence', 'arousal'):
        assert torch.allclose(batch['recognition_targets']['continuous'][name], batch['continuous_labels'][name][:, -1])
        assert batch['forecast_targets']['continuous'][name].shape == (1, 20)
    cfg = build_ablation_config()
    if {key for key, val in cfg['modalities'].items() if val} != set(CHANNELS):
        raise AssertionError('CASE-B2 reference config has changed modal inputs')
    if cfg['forecasting']['horizon'] != 20:
        raise AssertionError('CASE-B2 forecast horizon changed')
    cfg.setdefault('history', {})['enabled'] = False
    cfg.setdefault('history_encoder', {})['enabled'] = False
    ns = to_namespace(cfg)
    model = CaseV2B2(ns).to(device)
    if model.history_enabled is not False:
        raise AssertionError('Privileged VA history enabled')
    initial_names = set(dict(model.named_parameters()))
    optimizer = build_optimizer(model, ns)
    registered = {id(p) for group in optimizer.param_groups for p in group['params']}
    missed = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in registered]
    if missed:
        raise AssertionError(f'Parameters not registered with optimizer: {missed[:8]}')
    model.train()
    outputs = model(batch)
    if set(dict(model.named_parameters())) != initial_names:
        raise AssertionError('Parameters added dynamically during forward AFTER optimizer creation')
    for task, target_key in (('recognition','recognition_targets'), ('forecasting','forecast_targets')):
        for name in ('valence', 'arousal'):
            pred = outputs[task]['continuous'][name]
            target = batch[target_key]['continuous'][name]
            if pred.shape != target.shape or not torch.isfinite(pred).all():
                raise AssertionError(f'Invalid {task}/{name}: {tuple(pred.shape)} versus {tuple(target.shape)}')
    losses = MSEMultiTaskLoss()(outputs, batch['recognition_targets'], batch['forecast_targets'])
    if not torch.isfinite(losses['total_loss']):
        raise FloatingPointError('Nonfinite B2 total loss')
    optimizer.zero_grad(set_to_none=True)
    losses['total_loss'].backward()
    for scope in ('extractors.', 'fusion.', 'temporal_model.', 'recognition_head.', 'forecasting_head.'):
        gradients = [p.grad for name,p in model.named_parameters() if name.startswith(scope)]
        if not gradients or not any(g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0 for g in gradients):
            raise AssertionError(f'Missing finite nonzero gradients: {scope}')
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'Nonfinite gradient: {name}')
    print('PASS: full existing B2 fusion/Transformer/heads + V2 encoders, real data, real MSE, backward')
    print('Input:', tuple(batch['modalities']['ecg'].shape), 'loss:', float(losses['total_loss'].detach()),
          'trainable_params:', sum(p.numel() for p in model.parameters() if p.requires_grad))
    print('No optimizer step, checkpoint, validation evaluation or dataset write performed')


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    parser.add_argument('--root', type=Path, default=Path(r'D:\Datasets\CASE'))
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args()
    train, val = check_manifest(args.root)
    print(f'PASS: CASE-V2 Fold1 manifests train={train} validation={val}')
    if args.smoke:
        run_smoke(args.root, args.device)
    else:
        print('CHECK-ONLY PASS: no model or data loaded')


if __name__ == '__main__':
    main()
