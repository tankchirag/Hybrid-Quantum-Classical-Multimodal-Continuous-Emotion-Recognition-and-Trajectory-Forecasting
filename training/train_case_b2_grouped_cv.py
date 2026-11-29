"""CASE B2 subject-grouped development cross-validation: safe preflight or one-fold train.

Existing baseline code is imported, not edited. By default this program only
validates fold manifests. Training requires explicit --train and --fold N.
Execute from repository root: python -m training.train_case_b2_grouped_cv ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {'file_name', 'subject_id'} <= set(reader.fieldnames):
            raise ValueError(f'Invalid CSV schema: {path}')
        return list(reader)


def verify_fold(manifest_path: Path, fold: int) -> dict:
    manifest_path = manifest_path.resolve(strict=True)
    doc = json.loads(manifest_path.read_text(encoding='utf-8'))
    if doc.get('test_set_accessed') is not False:
        raise ValueError('Fold manifest does not attest that test set is untouched')
    folds = doc.get('folds', [])
    if len(folds) != 5:
        raise ValueError('Expected exactly 5 prepared folds')
    for idx, item in enumerate(folds, 1):
        if item.get('fold') != idx:
            raise ValueError('Unexpected fold numbering')
    record = folds[fold-1]
    expected_val = set(range((fold-1)*5+1, fold*5+1))
    expected_train = set(range(1,26)) - expected_val
    if set(record['validation_subject_ids']) != expected_val or set(record['training_subject_ids']) != expected_train:
        raise ValueError('Fold subject IDs differ from pre-registered protocol')
    root = Path(record['dataset_root']).resolve(strict=True)
    if root != (manifest_path.parent / f'fold_{fold:02d}').resolve(strict=True):
        raise ValueError('Fold root is not under expected fold-manifest directory')
    source_samples = (Path(doc['source_dataset_root']).resolve(strict=True) / 'samples')
    link = root / 'samples'
    if not link.is_symlink() or link.resolve(strict=True) != source_samples:
        raise ValueError('Fold samples symlink does not resolve to original dataset samples')
    result = {'fold':fold, 'fold_root':str(root), 'training_subject_ids':sorted(expected_train),
              'validation_subject_ids':sorted(expected_val), 'manifest_sha256':sha256(manifest_path)}
    seen = set()
    for split, expected_subjects, expected_count in [('train', expected_train,160),('validation',expected_val,40)]:
        path = root / 'manifests' / f'{split}_manifest.csv'
        if sha256(path) != record[f'{split}_manifest_sha256']:
            raise ValueError(f'{split} CSV checksum differs from fold manifest')
        rr = rows(path)
        ids = {int(r['subject_id']) for r in rr}
        names = {r['file_name'] for r in rr}
        if ids != expected_subjects or len(rr) != expected_count or len(names) != expected_count:
            raise ValueError(f'{split}: unexpected subject/file counts')
        if seen & names:
            raise ValueError('Training/validation file leakage')
        seen |= names
        for name in names:
            if Path(name).name != name or not (source_samples / name).is_file():
                raise ValueError(f'Unsafe/missing sample reference: {name}')
        result[f'{split}_file_count'] = len(rr)
        result[f'{split}_manifest_sha256'] = sha256(path)
    if len(seen) != 200:
        raise ValueError('Not exactly 200 unique files')
    return result


def build_config(fold_info, args):
    from training.train_case_b2_fixed_no_history import build_ablation_config
    cfg = build_ablation_config()
    cfg['dataset']['root_dir'] = fold_info['fold_root']
    cfg['training'].update({'epochs':args.epochs, 'batch_size':args.batch_size,
                            'max_train_batches':None, 'max_val_batches':None,
                            'gradient_clip':args.clip})
    cfg['optimizer']['lr'] = args.lr
    cfg['loss']['method'] = 'mse_only'
    cfg['experiment']['name'] = 'case_b2_grouped_cv'
    cfg['experiment']['description'] = 'Fixed no-history B2, subject-grouped CASE development CV, global MSE validation selection'
    cfg['validation_selection'] = 'global_sum_of_channel_mse_all_windows'
    return cfg


def train_one_fold(fold_info, args, manifest_path):
    import torch
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
    from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
    from training.base_training_script import build_dataloaders, to_namespace
    from training.optimizer import build_optimizer
    from training.scheduler import build_scheduler
    from utils.seed import set_seed

    cfg = build_config(fold_info, args)
    ns = to_namespace(cfg)
    set_seed(seed=ns.runtime.seed, deterministic=ns.runtime.deterministic)
    device = torch.device('cuda' if torch.cuda.is_available() and ns.runtime.device in ('auto','cuda') else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('Refusing full training without CUDA; submit via SLURM GPU partition')
    run_base = args.output_dir / f"fold_{fold_info['fold']:02d}"
    run_dir = run_base / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir/'config_used.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    metadata = {'created_utc':datetime.now(timezone.utc).isoformat(),
                'fold_info':fold_info, 'source_fold_manifest':str(manifest_path.resolve()),
                'trainer_module':'training.train_case_b2_grouped_cv',
                'baseline_trainer_module':'training.train_case_b2_fixed_mse_safe',
                'seed':ns.runtime.seed,'epochs_requested':args.epochs,
                'checkpoint_selection':'minimum global combined validation MSE',
                'test_set_accessed':False}
    (run_dir/'protocol.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print(f'Run={run_dir} fold={fold_info["fold"]} device={device}',flush=True)
    train_loader,val_loader = build_dataloaders(ns, device)
    if len(train_loader.dataset) != 28560 or len(val_loader.dataset) != 7140:
        raise RuntimeError(f'Unexpected window counts: {len(train_loader.dataset)}, {len(val_loader.dataset)}')
    probe = next(iter(train_loader))
    for name in ('valence','arousal'):
        expected = probe['continuous_labels'][name][:,-1]
        observed = probe['recognition_targets']['continuous'][name]
        if expected.shape != observed.shape or not torch.allclose(expected, observed,atol=1e-6):
            raise RuntimeError(f'Recognition target alignment failed for {name}')
    model = FixedNoHistoryB2(ns)
    if getattr(model,'history_enabled',True) is not False:
        raise RuntimeError('Forbidden ground-truth label history injection')
    optimizer = build_optimizer(model,ns)
    registered = {id(p) for group in optimizer.param_groups for p in group['params']}
    missing = [name for name,p in model.named_parameters() if p.requires_grad and id(p) not in registered]
    if missing: raise RuntimeError(f'Missing optimizer parameters: {missing}')
    trainer = GlobalMSETrainer(model=model,optimizer=optimizer,scheduler=build_scheduler(optimizer,ns),
                              device=device,patience=ns.training.patience,
                              save_path=str(run_dir/'best.pt'), use_tqdm=True,
                              gradient_clip=ns.training.gradient_clip,
                              max_train_batches=None,max_val_batches=None)
    history = trainer.fit(train_loader=train_loader,val_loader=val_loader,epochs=args.epochs)
    (run_dir/'history_final.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
    if not (run_dir/'best.pt').is_file():
        raise RuntimeError('No best checkpoint written')
    best = min(history,key=lambda x:x['val']['loss'])
    summary={'fold':fold_info['fold'],'best_epoch':best['epoch'],
             'best_val_combined_mse':best['val']['loss'],
             'best_val_metrics':best['val']['metrics'],
             'train_at_best_epoch':best['train'],
             'run_dir':str(run_dir),'training_subject_ids':fold_info['training_subject_ids'],
             'validation_subject_ids':fold_info['validation_subject_ids'],
             'test_set_accessed':False}
    (run_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['# CASE-B2 grouped cross-validation: fold '+str(fold_info['fold']),'',
           f"Run: `{run_dir}`",'',f"Best epoch: {best['epoch']}",
           f"Best validation combined MSE: {best['val']['loss']:.6f}",
           '', '| Task | Label | CCC | RMSE | MSE |','|---|---|---:|---:|---:|']
    for task,vals in best['val']['metrics'].items():
        for name,m in vals.items():
            lines.append(f"| {task} | {name} | {m['ccc']:.4f} | {m['rmse']:.4f} | {m['mse']:.6f} |")
    lines.extend(['','Subject-disjoint development CV, full validation; subjects 26–30 were not accessed.',
                  'This fold alone cannot establish overall generalization; aggregate independent fold results.',''])
    (run_dir/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('SUCCESS:',run_dir,'best_val_combined_MSE=',summary['best_val_combined_mse'],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fold-manifest',type=Path,default=Path('runs/case_b2_cv_folds/20261126/fold_manifest.json'))
    ap.add_argument('--fold',type=int,required=True,choices=range(1,6))
    ap.add_argument('--train',action='store_true',help='EXPLICITLY start one full GPU fold run; default only verifies fold protocol')
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--clip',type=float,default=0.5)
    ap.add_argument('--output-dir',type=Path,default=Path('runs/case_b2_grouped_cv/20261126'))
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1 or not math.isfinite(args.lr) or args.lr<=0 or not math.isfinite(args.clip) or args.clip<=0:
        ap.error('Invalid training hyperparameters')
    info=verify_fold(args.fold_manifest,args.fold)
    print('PREFLIGHT PASS:',json.dumps(info,sort_keys=True),flush=True)
    if not args.train:
        print('READ-ONLY: no training, no GPU allocation, no output created.',flush=True)
        return
    train_one_fold(info,args,args.fold_manifest)

if __name__=='__main__':
    main()
