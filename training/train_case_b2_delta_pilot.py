"""Controlled CASE B2 forecast-dynamics loss ablation (single development CV fold).

Default: read-only fold preflight. --train launches an isolated GPU run.
Base architecture, dataset, MSE recognition/forecast losses, optimizer and global-
MSE checkpoint selection are unchanged; only a weighted future-delta loss is added.

Repository location: training/train_case_b2_delta_pilot.py
Run: python -m training.train_case_b2_delta_pilot --fold 5
     python -m training.train_case_b2_delta_pilot --fold 5 --train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def make_delta_loss(delta_weight: float):
    """Construct loss with MSE on forecast changes relative to future step 1."""
    import torch
    import torch.nn.functional as F
    from training.train_case_b2_fixed_mse_safe import MSEMultiTaskLoss

    class DeltaRegularizedMSE(MSEMultiTaskLoss):
        def forward(self, outputs, recognition_targets, forecast_targets):
            base = super().forward(outputs, recognition_targets, forecast_targets)
            delta_loss = torch.zeros_like(base['total_loss'])
            for name in ('valence', 'arousal'):
                p = outputs['forecasting']['continuous'][name]
                y = forecast_targets['continuous'][name]
                if p.ndim != 2 or y.shape != p.shape or p.shape[1] != 20:
                    raise ValueError(f'{name}: expected [batch,20] forecast; got {tuple(p.shape)}, {tuple(y.shape)}')
                # Step one is t+0.5 s; compare the remaining 19 steps relative to it.
                dp = p[:, 1:] - p[:, :1]
                dy = y[:, 1:] - y[:, :1]
                delta_loss = delta_loss + F.mse_loss(dp, dy)
            total = base['total_loss'] + delta_weight * delta_loss
            if not torch.isfinite(total):
                raise FloatingPointError('Nonfinite delta-regularized total loss')
            return {'total_loss': total, 'recognition_loss': base['recognition_loss'],
                    'forecasting_loss': base['forecasting_loss']}

    return DeltaRegularizedMSE()


def run(args, fold_info):
    import torch
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
    from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
    from training.train_case_b2_grouped_cv import build_config
    from training.base_training_script import build_dataloaders, to_namespace
    from training.optimizer import build_optimizer
    from training.scheduler import build_scheduler
    from utils.seed import set_seed

    cfg = build_config(fold_info, args)
    cfg['experiment']['name'] = 'case_b2_delta_pilot'
    cfg['experiment']['description'] = 'Fold 5 pilot: same B2, MSE + weighted future-delta supervision; checkpoint selected by original full-validation combined MSE'
    cfg['loss']['method'] = 'mse_plus_future_delta_relative_to_step1'
    cfg['loss']['delta_weight'] = args.delta_weight
    cfg['loss']['delta_definition'] = 'sum_over_valence_arousal(mean((pred[:,1:]-pred[:,:1] - (true[:,1:]-true[:,:1]))**2))'
    cfg['validation_selection'] = 'global_sum_of_channel_mse_all_windows_UNCHANGED'
    ns = to_namespace(cfg)
    set_seed(seed=ns.runtime.seed, deterministic=ns.runtime.deterministic)
    if not torch.cuda.is_available() or ns.runtime.device not in ('auto', 'cuda'):
        raise RuntimeError('Pilot training requires CUDA through a SLURM GPU job')
    device = torch.device('cuda')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    run_dir = args.output_dir / f'fold_{args.fold:02d}' / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir/'config_used.json').write_text(json.dumps(cfg, indent=2)+'\n')
    provenance = {
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'fold':args.fold,'fold_info':fold_info,
        'fold_manifest_path':str(args.fold_manifest.resolve()),
        'trainer':'training.train_case_b2_delta_pilot',
        'baseline_trainer':'training.train_case_b2_fixed_mse_safe.GlobalMSETrainer',
        'delta_weight':args.delta_weight,'epochs_requested':args.epochs,
        'checkpoint_selection':'original minimum full validation combined MSE',
        'seed':int(ns.runtime.seed), 'test_set_accessed':False,
        'source_checksums':{
            name:sha256(Path(name)) for name in (
                'training/train_case_b2_delta_pilot.py',
                'training/train_case_b2_grouped_cv.py',
                'training/train_case_b2_fixed_mse_safe.py',
                'training/train_case_b2_fixed_no_history.py',
            )
        }
    }
    (run_dir/'protocol.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'PILOT RUN={run_dir} fold={args.fold} delta_weight={args.delta_weight}',flush=True)
    train_loader, val_loader = build_dataloaders(ns, device)
    if (len(train_loader.dataset),len(val_loader.dataset)) != (28560,7140):
        raise RuntimeError('Unexpected train/validation window counts')
    batch = next(iter(train_loader))
    for name in ('valence','arousal'):
        if not torch.allclose(batch['continuous_labels'][name][:,-1],
                              batch['recognition_targets']['continuous'][name],atol=1e-6):
            raise RuntimeError(f'Recognition alignment failed: {name}')
    model = FixedNoHistoryB2(ns)
    if model.history_enabled:
        raise RuntimeError('No ground-truth target history allowed')
    optimizer = build_optimizer(model,ns)
    registered = {id(p) for group in optimizer.param_groups for p in group['params']}
    missing = [name for name,p in model.named_parameters() if p.requires_grad and id(p) not in registered]
    if missing:
        raise RuntimeError(f'Missing optimizer registration: {missing}')
    trainer = GlobalMSETrainer(
        model=model,optimizer=optimizer,scheduler=build_scheduler(optimizer,ns),
        device=device,patience=ns.training.patience,save_path=str(run_dir/'best.pt'),
        use_tqdm=True,gradient_clip=ns.training.gradient_clip,
        max_train_batches=None,max_val_batches=None)
    trainer.loss_fn = make_delta_loss(args.delta_weight)
    # Evaluate using inherited unchanged eval_one_epoch, ensuring the pilot's
    # model selection objective is exactly comparable with the original model.
    history = trainer.fit(train_loader=train_loader,val_loader=val_loader,epochs=args.epochs)
    (run_dir/'history_final.json').write_text(json.dumps(history, indent=2)+'\n')
    if not (run_dir/'best.pt').is_file():
        raise RuntimeError('No best checkpoint saved')
    best = min(history,key=lambda item:item['val']['loss'])
    summary = {
        'fold':args.fold,'delta_weight':args.delta_weight,
        'best_epoch':best['epoch'],'best_val_combined_mse':best['val']['loss'],
        'best_val_metrics':best['val']['metrics'],'run_dir':str(run_dir),
        'training_subject_ids':fold_info['training_subject_ids'],
        'validation_subject_ids':fold_info['validation_subject_ids'],
        'comparison_baseline':'runs/case_b2_grouped_cv/20261126/fold_05',
        'test_set_accessed':False,
    }
    (run_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (run_dir/'summary.md').write_text(
        '# CASE B2: fold-5 supervised future-delta pilot\n\n'
        f"Delta loss coefficient: {args.delta_weight:g}. Best epoch: {best['epoch']}. "
        f"Validation combined MSE: {best['val']['loss']:.6f}.\n\n"
        'This is one exploratory development-fold ablation. Original baseline MSE checkpoint selection is unchanged.\n'
        'A separate trajectory/recognition-hold evaluation is required; MSE alone does not show improved change forecasting.\n'
        'Test subjects 26–30 have not been accessed.\n',encoding='utf-8')
    print('PILOT SUCCESS:',run_dir,'best_original_objective_MSE=',best['val']['loss'],flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fold',type=int,default=5,choices=range(1,6))
    ap.add_argument('--fold-manifest',type=Path,default=Path('runs/case_b2_cv_folds/20261126/fold_manifest.json'))
    ap.add_argument('--train',action='store_true',help='Actually train; default preflight is read-only')
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--clip',type=float,default=0.5)
    ap.add_argument('--delta-weight',type=float,default=10.0)
    ap.add_argument('--output-dir',type=Path,default=Path('runs/case_b2_delta_pilot/20261127'))
    args = ap.parse_args()
    if not (args.epochs>0 and args.batch_size>0 and math.isfinite(args.lr) and args.lr>0
            and math.isfinite(args.clip) and args.clip>0
            and math.isfinite(args.delta_weight) and args.delta_weight>0):
        ap.error('Invalid training or loss hyperparameters')
    from training.train_case_b2_grouped_cv import verify_fold
    fold_info = verify_fold(args.fold_manifest,args.fold)
    print('PREFLIGHT PASS:',json.dumps(fold_info,sort_keys=True),flush=True)
    print('Original MSE checkpoint selection preserved. Future delta term weight:',args.delta_weight,flush=True)
    if not args.train:
        print('READ-ONLY: no training, no GPU allocation, no output created.',flush=True)
        return
    run(args,fold_info)


if __name__ == '__main__':
    main()
