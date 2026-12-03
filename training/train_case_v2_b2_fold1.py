"""CASE-V2 B2 Fold-1 train: existing B2, GlobalMSETrainer, V1 supervision.

Read-only preflight (default): python -m training.train_case_v2_b2_fold1 --root D:\\Datasets\\CASE
Short local GPU gate: python -m training.train_case_v2_b2_fold1 --root D:\\Datasets\\CASE --smoke --device cuda
Full experiment: python -m training.train_case_v2_b2_fold1 --root /path/to/CASE --train --device cuda --epochs 3

Scientific runs use every train and validation batch. Short smoke runs never save checkpoints.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random

EXPECTED = (28400, 7100)


def sha256(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def partition_batches(rows, batch_size, seed):
    """Group indices by subject-video, shuffle within and among groups.

    This prevents decompression of a new 500Hz waveform NPZ on every random
    window when using a very small sequence cache. No labels are consulted.
    """
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row[4], row[5])].append(i)
    rng = random.Random(seed)
    chunks = []
    for _, indices in sorted(groups.items()):
        rng.shuffle(indices)
        chunks.extend(indices[i:i + batch_size] for i in range(0, len(indices), batch_size))
    rng.shuffle(chunks)
    return chunks


class GroupedWindowBatchSampler:
    """Each epoch uses a new deterministic ordering without mixing folds."""
    def __init__(self, dataset, batch_size, seed):
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self.epoch = 0

    def __iter__(self):
        chunks = partition_batches(self.dataset.rows, self.batch_size, self.seed + self.epoch)
        self.epoch += 1
        yield from chunks

    def __len__(self):
        return sum(math.ceil(size / self.batch_size) for size in self._group_sizes())

    def _group_sizes(self):
        sizes = defaultdict(int)
        for row in self.dataset.rows:
            sizes[(row[4], row[5])] += 1
        return sizes.values()


def preflight(root):
    from tools.case_v2.b2_integration import check_manifest
    counts = check_manifest(root)
    if counts != EXPECTED:
        raise RuntimeError(f'Unexpected Fold1 windows {counts} != {EXPECTED}')
    paths = [root / 'processed_v2' / 'manifests' / f'fold1_{s}.csv' for s in ('train', 'validation')]
    result = {'status':'PASS', 'fold':1, 'train_subjects':list(range(6,26)),
              'validation_subjects':list(range(1,6)), 'train_windows':counts[0],
              'validation_windows':counts[1], 'no_privileged_history':True,
              'forecast_steps':20, 'causal_window_start_exclusion':True,
              'manifest_sha256': {s:sha256(p) for s,p in zip(('train','validation'),paths)},
              'test_subjects_accessed':False}
    return result


def build_config(args):
    from training.train_case_b2_fixed_no_history import build_ablation_config
    cfg = build_ablation_config()
    cfg['history']['enabled'] = False
    cfg['history_encoder']['enabled'] = False
    cfg['training'].update({'epochs': args.epochs, 'batch_size':args.batch_size,
                            'max_train_batches':None,'max_val_batches':None,
                            'gradient_clip':args.clip})
    cfg['model']['dropout'] = 0.1
    cfg['optimizer'].update({'name':'adamw','lr':args.lr,'weight_decay':args.weight_decay})
    cfg['scheduler'].update({'name':'reduce_on_plateau','patience':3})
    cfg.setdefault('runtime',{})['seed'] = args.seed
    cfg.setdefault('runtime',{})['device'] = args.device
    cfg.setdefault('loss',{})['method']='mse_only'
    cfg.setdefault('experiment',{})['name']='case_v2_b2_fold1'
    if set(k for k, enabled in cfg['modalities'].items() if enabled) != {
        'ecg','bvp','gsr','rsp','skt','emg_zygo','emg_coru','emg_trap'}:
        raise RuntimeError('CASE modality config changed')
    if cfg['history']['history_length'] != 120 or cfg['forecasting']['horizon'] != 20:
        raise RuntimeError('CASE temporal contract changed')
    return cfg


def run(args, provenance):
    import torch
    from torch.utils.data import DataLoader
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.base_training_script import to_namespace
    from training.optimizer import build_optimizer
    from training.scheduler import build_scheduler
    from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
    from training.train_case_four_method_cv import check_registration, check_model_no_history
    from tools.case_v2.local_training_gate import validate_outputs
    from tools.case_v2.b2_integration import move
    from utils.seed import set_seed

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    cfg = build_config(args)
    ns = to_namespace(cfg)
    set_seed(seed=ns.runtime.seed, deterministic=ns.runtime.deterministic)
    # PyTorch 2.1 CUDA adaptive_avg_pool2d backward is not deterministic.
    # Keep deterministic checks on, but warn instead of raising for unsupported ops.
    # This is not a guarantee of bitwise-identical reproducibility.
    if args.device == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
        cfg['runtime']['cuda_determinism_policy'] = 'warn_only_unsupported_ops'
    else:
        cfg['runtime']['cuda_determinism_policy'] = 'not_applicable_cpu'
    device = torch.device(args.device)
    train_ds = CaseV2IndexedDataset(args.root, 'train', cache_size=1)
    val_ds = CaseV2IndexedDataset(args.root, 'validation', cache_size=1)
    if (len(train_ds), len(val_ds)) != EXPECTED:
        raise RuntimeError('Dataset count mismatch')
    train_loader = DataLoader(train_ds, batch_sampler=GroupedWindowBatchSampler(train_ds,args.batch_size,args.seed),num_workers=0)
    val_loader = DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model = CaseV2B2(ns).to(device)
    check_model_no_history(model)
    optimizer = build_optimizer(model,ns)
    check_registration(model,optimizer)
    before_ids = {name:id(p) for name,p in model.named_parameters()}

    # Always exercise one real batch on the exact model before trainer starts.
    train_batch = move(next(iter(train_loader)),device)
    with torch.no_grad():
        model.eval()
        validate_outputs(model(train_batch), train_batch)
    if before_ids != {name:id(p) for name,p in model.named_parameters()}:
        raise RuntimeError('Parameters registered dynamically during forward')
    check_registration(model,optimizer)
    if args.smoke:
        # Bounded optimizer gate already exercised separately; here ensure same trainer path.
        t = GlobalMSETrainer(model, optimizer, scheduler=None, device=device,
                             use_tqdm=False, gradient_clip=args.clip,
                             max_train_batches=1,max_val_batches=1,save_path=None,patience=3)
        print(json.dumps({'status':'SMOKE_PASS','train':t.train_one_epoch(train_loader,1,1),
              'val':t.eval_one_epoch(val_loader,1,1), 'no_checkpoints':True,
              'not_scientific_evaluation':True},indent=2),flush=True)
        return

    out = args.output_dir / 'b2' / 'fold_01' / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    source_paths = ['training/train_case_v2_b2_fold1.py','models/wrappers/case_v2_b2.py',
                    'models/encoders/waveform_frame_encoder.py',
                    'datasets/wrappers/case_v2_indexed_dataset.py',
                    'training/train_case_b2_fixed_mse_safe.py',
                    'training/train_case_b2_fixed_no_history.py']
    provenance['source_sha256'] = {p:sha256(p) for p in source_paths}
    provenance.update({'config':cfg, 'device':args.device,
                       'selection':'sum of four global channel MSE terms over all validation windows',
                       'train_batches_per_epoch':len(train_loader),
                       'validation_batches_per_epoch':len(val_loader),
                       'parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
                       'batching':'subject-video grouped shuffled training; sequential full validation',
                       'first_v1_window_excluded_from_both_splits':True,
                       'comparability_note':'V1 results must be re-evaluated on the matching 35500 window subset.'})
    (out / 'protocol.json').write_text(json.dumps(provenance,indent=2)+'\n', encoding='utf8')
    trainer = GlobalMSETrainer(model=model,optimizer=optimizer,scheduler=build_scheduler(optimizer,ns),
                               device=device,patience=ns.training.patience,
                               save_path=str(out/'best.pt'),use_tqdm=False,
                               gradient_clip=args.clip,max_train_batches=None,max_val_batches=None)
    history = trainer.fit(train_loader=train_loader,val_loader=val_loader,epochs=args.epochs)
    if not (out/'best.pt').is_file():
        raise RuntimeError('Missing best.pt')
    for rec in history:
        if rec['val'].get('validation_batches') != len(val_loader):
            raise RuntimeError('Validation coverage was truncated')
    best = min(history,key=lambda rec:rec['val']['loss'])
    summary = {'status':'TRAIN_COMPLETE','fold':1,'best_epoch':best['epoch'],
               'best_validation_combined_mse':best['val']['loss'],
               'best_validation_metrics':best['val']['metrics'],
               'completed_epochs':len(history),'run_dir':str(out),
               'test_subjects_accessed':False,
               'forecast_dynamic_skill_tested':False}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print('TRAIN COMPLETE:',json.dumps(summary,indent=2),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--smoke',action='store_true',help='One real train batch + one val batch; no checkpoint')
    modes.add_argument('--train',action='store_true',help='Full training and complete validation/checkpoints')
    p.add_argument('--root',type=Path,default=Path(r'D:\Datasets\CASE'))
    p.add_argument('--output-dir',type=Path,default=Path('runs/case_v2_b2_fold1'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--clip',type=float,default=0.5)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args(argv)
    if args.epochs<=0 or not 1<=args.batch_size<=64 or not 0<args.lr<=0.01 or args.weight_decay<0 or args.clip<=0:
        p.error('Invalid training hyperparameters')
    report=preflight(args.root)
    print('PREFLIGHT:',json.dumps(report,indent=2),flush=True)
    if not args.smoke and not args.train:
        print('READ-ONLY: no model construction, data load, GPU allocation or writes')
        return
    run(args,report)

if __name__ == '__main__':
    main()
