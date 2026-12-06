"""Read-only CASE B2 no-history: train-vs-validation and subject-level diagnostics.

Run on an HPC GPU compute node. No training, optimizer, or test-set access.
Example:
python -u tools/diagnostics/evaluate_case_b2_subject_generalization.py \
  --run runs/case_b2_fixed_mse_stability/20261122_224553_104391 \
  --splits train val --batch-size 8 --max-batches 0 \
  --output runs/case_b2_fixed_mse_stability/20261122_224553_104391/generalization_subjects.json
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from datasets.wrappers.case_training_dataset import CaseTrainingDataset
from datasets.loaders.collate import collate
from training.train_case_four_method_cv import make_model, check_model_no_history
from training.base_training_script import to_namespace

LABELS = ('valence', 'arousal')
TASKS = ('recognition', 'forecasting', 'recognition_hold')


def move(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move(v, device) for v in obj)
    return obj


def metrics(target, pred):
    y, p = np.concatenate(target, axis=0).astype(np.float64).reshape(-1), np.concatenate(pred, axis=0).astype(np.float64).reshape(-1)
    if y.size == 0 or y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Empty, unequal or nonfinite metric arrays')
    my, mp = y.mean(), p.mean()
    vy, vp = np.mean((y-my)**2), np.mean((p-mp)**2)
    cov = np.mean((y-my)*(p-mp))
    ccc = 2*cov/(vy+vp+(my-mp)**2+1e-8)
    pcc = cov/math.sqrt(vy*vp) if vy > 1e-12 and vp > 1e-12 else None
    return {'n': int(y.size), 'ccc': float(ccc), 'pcc': None if pcc is None else float(pcc),
            'mse': float(np.mean((y-p)**2)), 'rmse': float(np.sqrt(np.mean((y-p)**2))),
            'mae': float(np.mean(np.abs(y-p))), 'target_mean': float(my),
            'prediction_mean': float(mp), 'target_std': float(np.sqrt(vy)),
            'prediction_std': float(np.sqrt(vp))}


def new_records():
    return {task: {label: {'truth': [], 'pred': []} for label in LABELS} for task in TASKS}


def append(records, task, label, truth, pred):
    records[task][label]['truth'].append(np.asarray(truth))
    records[task][label]['pred'].append(np.asarray(pred))


def summarize(records):
    return {task: {label: metrics(rec['truth'], rec['pred']) for label, rec in labels.items()}
            for task, labels in records.items()}


def process_split(model, device, cfg, split, batch_size, max_batches):
    ds = CaseTrainingDataset(dataset_root=cfg.dataset.root_dir, split=split)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate)
    # Obtain subject ids from manifest-backed file metadata once, rather than
    # guessing how metadata is batched by the collate implementation.
    subject_by_file = [int(ds.base_dataset.get_metadata(i)['subject_id'])
                       for i in range(len(ds.base_dataset))]
    global_records = new_records()
    by_subject = defaultdict(new_records)
    horizon = {label: [{'truth': [], 'pred': []} for _ in range(20)] for label in LABELS}
    changes = {label: {'truth': [], 'pred': []} for label in LABELS}
    example_count = 0
    batches = 0
    with torch.inference_mode():
        for batch in loader:
            if max_batches and batches >= max_batches:
                break
            n = len(batch['recognition_targets']['continuous']['valence'])
            file_idx = [ds.window_index[j][0] for j in range(example_count, example_count+n)]
            sids = [subject_by_file[j] for j in file_idx]
            batch = move(batch, device)
            output = model(batch)
            for label in LABELS:
                rec = output['recognition']['continuous'][label]
                rec_true = batch['recognition_targets']['continuous'][label]
                fore = output['forecasting']['continuous'][label]
                fore_true = batch['forecast_targets']['continuous'][label]
                if rec.shape != rec_true.shape or fore.shape != fore_true.shape:
                    raise RuntimeError(f'Shape mismatch for {label}: {rec.shape}/{rec_true.shape} {fore.shape}/{fore_true.shape}')
                if fore.ndim != 2 or fore.shape[1] != 20:
                    raise RuntimeError(f'Expected forecast [batch,20], got {fore.shape}')
                hold = rec.unsqueeze(1).expand_as(fore)
                arrays = {
                    'recognition': (rec_true.detach().cpu().numpy(), rec.detach().cpu().numpy()),
                    'forecasting': (fore_true.detach().cpu().numpy(), fore.detach().cpu().numpy()),
                    'recognition_hold': (fore_true.detach().cpu().numpy(), hold.detach().cpu().numpy()),
                }
                for task, (truth, pred) in arrays.items():
                    append(global_records, task, label, truth, pred)
                    for i, sid in enumerate(sids):
                        append(by_subject[sid], task, label, truth[i:i+1], pred[i:i+1])
                fy, fp = arrays['forecasting']
                for h in range(20):
                    horizon[label][h]['truth'].append(fy[:, h])
                    horizon[label][h]['pred'].append(fp[:, h])
                changes[label]['truth'].append(fy - fy[:, :1])
                changes[label]['pred'].append(fp - fp[:, :1])
            example_count += n
            batches += 1
            if batches <= 2 or batches % 250 == 0:
                print(f'{split}: {batches} batches, {example_count} windows', flush=True)
    if not batches:
        raise RuntimeError(f'No {split} batches')
    global_metrics = summarize(global_records)
    subject_metrics = {str(sid): summarize(record) for sid, record in sorted(by_subject.items())}
    summary = {'split': split, 'batches': batches, 'windows': example_count,
               'partial': bool(max_batches), 'subjects': sorted(by_subject),
               'global': global_metrics, 'per_subject': subject_metrics,
               'forecast_per_horizon': {label: [metrics(e['truth'], e['pred']) for e in horizon[label]] for label in LABELS},
               'forecast_change_from_first_horizon': {label: metrics(changes[label]['truth'], changes[label]['pred']) for label in LABELS}}
    summary['mean_subject_ccc'] = {
        task: {label: float(np.mean([v[task][label]['ccc'] for v in subject_metrics.values()]))
               for label in LABELS} for task in ('recognition', 'forecasting')
    }
    summary['checkpoint_objective_mse'] = sum(global_metrics[task][label]['mse']
                                             for task in ('recognition', 'forecasting') for label in LABELS)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--method', required=True, choices=('b1', 'b2', 'b3', 'qsal'))
    p.add_argument('--splits', nargs='+', choices=('train', 'val'), default=['train', 'val'])
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-batches', type=int, default=0, help='0 = full split; nonzero = smoke test')
    p.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.batch_size <= 0 or args.max_batches < 0:
        p.error('batch-size must be positive and max-batches nonnegative')
    run = args.run if args.run.is_absolute() else ROOT / args.run
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    if output_path.exists():
        raise FileExistsError(f'Refusing to overwrite {output_path}')
    cfg_data = json.loads((run / 'config_used.json').read_text())
    if cfg_data['history']['enabled'] or cfg_data['history_encoder']['enabled']:
        raise RuntimeError('Expected H0 configuration')
    cfg = to_namespace(cfg_data)
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else
                          'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not present')
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    from training.case_b2_residual_h0 import ResidualNoHistoryB2
    model = ResidualNoHistoryB2(cfg)
    check_model_no_history(model)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model = model.to(device).eval()
    print('Loaded checkpoint', run / 'best.pt', 'epoch', checkpoint.get('epoch'), 'device', device, flush=True)
    report = {
        'method': args.method,
        'checkpoint': str(run / 'best.pt'), 'checkpoint_epoch': checkpoint.get('epoch'),
        'no_ground_truth_label_history_input': True,
        'baseline': 'forecast hold of model-recognized current VA (input-matched)',
        'warning': 'Pooled metrics over highly overlapping windows; subjects are the unit of independent generalization.',
        'splits': {},
    }
    for split in args.splits:
        report['splits'][split] = process_split(model, device, cfg, split, args.batch_size, args.max_batches)
    if 'train' in report['splits'] and 'val' in report['splits']:
        tr, va = report['splits']['train'], report['splits']['val']
        report['gap'] = {
            'validation_mse_minus_training_mse': va['checkpoint_objective_mse'] - tr['checkpoint_objective_mse'],
            'validation_to_training_mse_ratio': va['checkpoint_objective_mse'] / max(tr['checkpoint_objective_mse'], 1e-12),
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print('\nSUMMARY', flush=True)
    for split, result in report['splits'].items():
        print(split, 'windows', result['windows'], 'subjects', result['subjects'], 'combined_MSE',
              round(result['checkpoint_objective_mse'], 6), flush=True)
        for sid, subj in result['per_subject'].items():
            vals = [(task, label, round(subj[task][label]['ccc'], 4), round(subj[task][label]['rmse'], 4))
                    for task in ('recognition', 'forecasting') for label in LABELS]
            print('  subject', sid, vals, flush=True)
    if 'gap' in report:
        print('TRAIN/VALIDATION GAP', report['gap'], flush=True)
    print('Saved', output_path, flush=True)

if __name__ == '__main__':
    main()
