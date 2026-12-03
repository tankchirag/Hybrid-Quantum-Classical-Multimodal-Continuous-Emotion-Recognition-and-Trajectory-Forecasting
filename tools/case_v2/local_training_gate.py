"""Bounded real-data CASE-V2 B2 optimizer-step and validation gate.

Does not alter existing model/training code, create checkpoints, or run full epochs.
Works on Windows or Linux, using the existing training config and V1 targets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(root: Path, device_name: str, train_steps: int, val_steps: int, batch_size: int, lr: float, seed: int):
    import torch
    from torch.utils.data import DataLoader
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
    from models.wrappers.case_v2_b2 import CaseV2B2
    from tools.case_v2.b2_integration import check_manifest, move
    from training.train_case_b2_fixed_no_history import build_ablation_config
    from training.base_training_script import to_namespace
    from training.optimizer import build_optimizer
    from training.train_case_b2_fixed_mse_safe import MSEMultiTaskLoss

    check_manifest(root)
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.manual_seed(seed)
    device = torch.device(device_name)
    cfg = build_ablation_config()
    cfg['history']['enabled'] = False
    cfg['history_encoder']['enabled'] = False
    cfg['optimizer'].update({'name': 'adamw', 'lr': lr})
    cfg['model']['dropout'] = 0.1
    ns = to_namespace(cfg)
    model = CaseV2B2(ns).to(device)
    optimizer = build_optimizer(model, ns)
    loss_fn = MSEMultiTaskLoss()
    before_ids = {name: id(p) for name, p in model.named_parameters()}
    registered = {id(p) for group in optimizer.param_groups for p in group['params']}
    missing = [name for name, p in model.named_parameters() if p.requires_grad and id(p) not in registered]
    if missing:
        raise RuntimeError(f'Unregistered parameters: {missing[:10]}')
    if model.history_enabled or model.history_encoder is not None or model.history_injection is not None:
        raise RuntimeError('Privileged VA history unexpectedly enabled')
    train_ds = CaseV2IndexedDataset(root, split='train', cache_size=2)
    val_ds = CaseV2IndexedDataset(root, split='validation', cache_size=2)
    # Deliberately sample only a bounded prefix. Do not interpret metrics as CV results.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    losses, gradients, updated = [], [], False
    model.train()
    for i, batch in enumerate(train_loader):
        if i >= train_steps:
            break
        batch = move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch)
        validate_outputs(outputs, batch)
        loss = loss_fn(outputs, batch['recognition_targets'], batch['forecast_targets'])['total_loss']
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite train loss at batch {i}')
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError(f'Nonfinite gradient: {name}')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        if not torch.isfinite(norm) or norm.item() <= 0:
            raise RuntimeError('No finite nonzero global gradient')
        # Prove at least one optimizer step actually changes a parameter.
        parameter = next((p for p in model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0), None)
        if parameter is None:
            raise RuntimeError('No trainable gradient-bearing parameter')
        old = parameter.detach().clone()
        optimizer.step()
        updated |= not torch.equal(parameter.detach(), old)
        losses.append(float(loss.detach().item()))
        gradients.append(float(norm.detach().item()))
    if len(losses) != train_steps or not updated:
        raise RuntimeError('Missing training batch or optimizer did not update weights')
    if {name: id(p) for name, p in model.named_parameters()} != before_ids:
        raise RuntimeError('Parameters dynamically replaced/added after optimizer construction')
    model.eval()
    validation = []
    with torch.inference_mode():
        for i, batch in enumerate(val_loader):
            if i >= val_steps:
                break
            batch = move(batch, device)
            outputs = model(batch)
            validate_outputs(outputs, batch)
            loss = loss_fn(outputs, batch['recognition_targets'], batch['forecast_targets'])['total_loss']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite val loss at batch {i}')
            validation.append(float(loss.item()))
    if len(validation) != val_steps:
        raise RuntimeError('Missing validation batch')
    report = {
        'status': 'PASS', 'purpose': 'LOCAL_BOUNDed_GATE_NOT_SCIENTIFIC_EVALUATION',
        'device': str(device), 'seed': seed,
        'train_windows_available': len(train_ds), 'validation_windows_available': len(val_ds),
        'train_steps': train_steps, 'validation_steps': val_steps, 'batch_size': batch_size,
        'training_losses': losses, 'validation_losses': validation,
        'unclipped_gradient_norms': gradients, 'optimizer_updated_weights': updated,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'history_enabled': False,
        'checkpoint_written': False,
    }
    print(json.dumps(report, indent=2))
    print('PASS: real optimizer update + independent validation pass; no checkpoints or data writes')
    print('CAUTION: bounded-prefix losses are diagnostics, NOT generalization or forecasting findings')
    return report


def validate_outputs(outputs, batch):
    import torch
    for label in ('valence', 'arousal'):
        current = batch['recognition_targets']['continuous'][label]
        last = batch['continuous_labels'][label][:, -1]
        if not torch.allclose(current, last, atol=1e-6):
            raise ValueError(f'Last observed recognition target mismatch: {label}')
        for task, key in (('recognition', 'recognition_targets'), ('forecasting', 'forecast_targets')):
            prediction = outputs[task]['continuous'][label]
            truth = batch[key]['continuous'][label]
            if prediction.shape != truth.shape or not torch.isfinite(prediction).all():
                raise ValueError(f'Invalid model output for {task}/{label}')
        if batch['forecast_targets']['continuous'][label].shape[1] != 20:
            raise ValueError('Forecast horizon changed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(r'D:\Datasets\CASE'))
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--train-steps', type=int, default=2)
    ap.add_argument('--val-steps', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if not (1 <= args.train_steps <= 10 and 1 <= args.val_steps <= 10 and 1 <= args.batch_size <= 8):
        ap.error('Safety limits: 1–10 train/val steps, batch size 1–8')
    if not 0 < args.lr <= 1e-2:
        ap.error('Learning rate must be in (0, 0.01]')
    run(args.root, args.device, args.train_steps, args.val_steps, args.batch_size, args.lr, args.seed)


if __name__ == '__main__':
    main()
