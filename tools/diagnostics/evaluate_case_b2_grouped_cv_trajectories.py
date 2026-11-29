#!/usr/bin/env python3
"""Evaluate all 5 CASE-B2 CV checkpoints for genuine future-trajectory skill.

No model training, optimization, dataset transformation or sealed-test access.
Reuses the validated original subject-generalization evaluator and reports
recognition-hold vs forecast, per-horizon errors, and within-horizon changes.

Run from repository root on a GPU compute node:
 python tools/diagnostics/evaluate_case_b2_grouped_cv_trajectories.py \
   --runs-root runs/case_b2_grouped_cv/20261126 \
   --fold-manifest runs/case_b2_cv_folds/20261126/fold_manifest.json \
   --output-dir runs/case_b2_grouped_cv_trajectory/20261126
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ('valence', 'arousal')
TASKS = ('recognition', 'forecasting')

def check(ok, why):
    if not ok:
        raise ValueError(why)

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_csv(path, rows, fields):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def find_run(root, fold, explicit):
    if explicit is not None:
        return explicit.resolve(strict=True)
    folder = root / f'fold_{fold:02d}'
    candidates = sorted(p for p in folder.iterdir() if p.is_dir() and (p/'summary.json').is_file())
    check(len(candidates)==1,
          f'Need exactly one completed run for fold {fold} under {folder}; found {len(candidates)}. '
          f'Pass --run-fold-{fold} for an explicit run.')
    return candidates[0].resolve(strict=True)

def canonical_config(cfg):
    v = copy.deepcopy(cfg)
    v['dataset']['root_dir'] = '<FOLD_DATASET>'
    return v

def number(v, label):
    check(isinstance(v,(int,float)) and math.isfinite(v), f'Invalid {label}: {v}')
    return float(v)

def fold_record(fold, run, manifest, manifest_digest, reference_cfg, device, batch_size):
    import torch
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
    from tools.diagnostics.evaluate_case_b2_subject_generalization import process_split

    entry = manifest['folds'][fold-1]
    cfg = read_json(run/'config_used.json')
    protocol = read_json(run/'protocol.json')
    summary = read_json(run/'summary.json')
    check(summary['fold']==fold and protocol['fold_info']['fold']==fold, f'Fold {fold}: wrong run')
    expected_val = set(range(5*(fold-1)+1,5*fold+1))
    expected_train = set(range(1,26))-expected_val
    for field, desired in [('training_subject_ids',expected_train),('validation_subject_ids',expected_val)]:
        check(set(summary[field])==desired and set(protocol['fold_info'][field])==desired and set(entry[field])==desired,
              f'Fold {fold}: {field} disagreement')
    check(protocol.get('test_set_accessed') is False and summary.get('test_set_accessed') is False,
          f'Fold {fold}: test split protection not verified')
    check(protocol['fold_info']['manifest_sha256']==manifest_digest,
          f'Fold {fold}: fold-manifest hash changed')
    check(Path(cfg['dataset']['root_dir']).resolve(strict=True)==Path(entry['dataset_root']).resolve(strict=True),
          f'Fold {fold}: dataset root disagreement')
    check(cfg['loss']['method']=='mse_only' and cfg['validation_selection']=='global_sum_of_channel_mse_all_windows',
          f'Fold {fold}: incompatible training objective')
    check(cfg['training']['max_val_batches'] is None and cfg['training']['max_train_batches'] is None,
          f'Fold {fold}: incomplete training configuration')
    check(reference_cfg is None or canonical_config(cfg)==reference_cfg,
          f'Fold {fold}: configuration mismatch between folds')
    ds_root = Path(cfg['dataset']['root_dir'])
    check((ds_root/'manifests'/'validation_manifest.csv').is_file(), f'Fold {fold}: missing validation manifest')
    check(sha(ds_root/'manifests'/'validation_manifest.csv')==protocol['fold_info']['validation_manifest_sha256'],
          f'Fold {fold}: validation CSV changed')
    check((run/'best.pt').is_file(),f'Fold {fold}: missing checkpoint')

    # Trusted local research checkpoint. Only load checkpoints created by this project.
    ckpt = torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    check(int(ckpt['epoch'])==int(summary['best_epoch']),f'Fold {fold}: checkpoint epoch mismatch')
    ns = to_namespace(cfg)
    model = FixedNoHistoryB2(ns)
    check(getattr(model,'history_enabled',True) is False,f'Fold {fold}: forbidden label-history pathway')
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.to(device).eval()
    print(f'FOLD {fold}: evaluating held-out subjects {sorted(expected_val)} using epoch {ckpt["epoch"]}',flush=True)
    result = process_split(model,device,ns,'val',batch_size,max_batches=0)
    check(result['partial'] is False and result['windows']==7140 and set(result['subjects'])==expected_val,
          f'Fold {fold}: unexpected validation size or subject set')
    for task in TASKS:
        for label in LABELS:
            observed = result['global'][task][label]['mse']
            recorded = summary['best_val_metrics'][task][label]['mse']
            check(math.isclose(observed,recorded,rel_tol=3e-5,abs_tol=3e-6),
                  f'Fold {fold}: recomputed {task}/{label} MSE {observed:.8g} differs from '
                  f'checkpoint selection metric {recorded:.8g}')
    combined = result['checkpoint_objective_mse']
    check(math.isclose(combined,summary['best_val_combined_mse'],rel_tol=3e-5,abs_tol=3e-6),
          f'Fold {fold}: recomputed combined MSE does not match training summary')
    del model,ckpt
    if device.type=='cuda': torch.cuda.empty_cache()
    return result,{
        'fold':fold,'run':str(run),'checkpoint_sha256':sha(run/'best.pt'),
        'summary_sha256':sha(run/'summary.json'), 'validation_subjects':sorted(expected_val),
        'checkpoint_epoch':int(summary['best_epoch']), 'combined_mse':combined,
        'hold_baseline':'model-estimated current VA repeated for all future steps (sensor-input-matched)',
    },canonical_config(cfg)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root',type=Path,default=Path('runs/case_b2_grouped_cv/20261126'))
    ap.add_argument('--fold-manifest',type=Path,default=Path('runs/case_b2_cv_folds/20261126/fold_manifest.json'))
    ap.add_argument('--output-dir',type=Path,default=Path('runs/case_b2_grouped_cv_trajectory/20261126'))
    ap.add_argument('--device',choices=('cuda','cpu','auto'),default='auto')
    ap.add_argument('--batch-size',type=int,default=8)
    for i in range(1,6):
        ap.add_argument(f'--run-fold-{i}',type=Path,default=None)
    args=ap.parse_args()
    check(args.batch_size>=1,'batch-size must be positive')
    check(not args.output_dir.exists(),f'Refusing to overwrite existing directory: {args.output_dir}')
    import torch
    choice = 'cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    check(choice!='cuda' or torch.cuda.is_available(),'CUDA selected but not available')
    device=torch.device(choice)
    manifest_path=args.fold_manifest.resolve(strict=True)
    manifest=read_json(manifest_path)
    check(manifest.get('test_set_accessed') is False and len(manifest['folds'])==5,
          'Require the original 5-fold dev-only manifest')
    manifest_digest=sha(manifest_path)
    folds=[]; rows=[]; horizon=[]; subject_rows=[]; provenance=[]; config_ref=None
    for fold in range(1,6):
        run=find_run(args.runs_root,fold,getattr(args,f'run_fold_{fold}'))
        result, source, config_ref=fold_record(fold,run,manifest,manifest_digest,config_ref,device,args.batch_size)
        folds.append(result);provenance.append(source)
        for label in LABELS:
            fm=result['global']['forecasting'][label]
            hold=result['global']['recognition_hold'][label]
            rec=result['global']['recognition'][label]
            delta=result['forecast_change_from_first_horizon'][label]
            rows.append({'fold':fold,'label':label,'forecast_ccc':fm['ccc'],'forecast_mse':fm['mse'],
                'hold_ccc':hold['ccc'],'hold_mse':hold['mse'],'forecast_minus_hold_mse':fm['mse']-hold['mse'],
                'relative_mse_improvement_vs_hold':(hold['mse']-fm['mse'])/hold['mse'] if hold['mse'] else None,
                'recognition_ccc':rec['ccc'],'change_ccc':delta['ccc'],'change_rmse':delta['rmse'],
                'true_within_horizon_delta_std':delta['target_std'],
                'pred_within_horizon_delta_std':delta['prediction_std'],
                'delta_std_ratio':delta['prediction_std']/delta['target_std'] if delta['target_std'] else None})
            for idx,hm in enumerate(result['forecast_per_horizon'][label],1):
                horizon.append({'fold':fold,'label':label,'horizon_step':idx,'time_s':idx*0.5,
                    'mse':hm['mse'],'rmse':hm['rmse'],'ccc':hm['ccc'],
                    'target_std':hm['target_std'],'prediction_std':hm['prediction_std']})
            for sid, subj in sorted(result['per_subject'].items(),key=lambda kv:int(kv[0])):
                sf=subj['forecasting'][label];sh=subj['recognition_hold'][label]
                subject_rows.append({'fold':fold,'subject_id':int(sid),'label':label,
                    'forecast_mse':sf['mse'],'hold_mse':sh['mse'],
                    'forecast_minus_hold_mse':sf['mse']-sh['mse'],
                    'forecast_ccc':sf['ccc'],'hold_ccc':sh['ccc']})
        print(f'PASS fold {fold}: recomputed combined MSE={source["combined_mse"]:.6f}',flush=True)
    # Fold is the unit of aggregation; no overlapping window is treated as an independent subject.
    averages={}
    for label in LABELS:
        r=[x for x in rows if x['label']==label]
        keys=['forecast_mse','hold_mse','forecast_minus_hold_mse','forecast_ccc','hold_ccc',
              'change_ccc','true_within_horizon_delta_std','pred_within_horizon_delta_std','delta_std_ratio']
        averages[label]={key:{'mean':statistics.mean(x[key] for x in r),
                               'sample_sd':statistics.stdev(x[key] for x in r)} for key in keys}
        averages[label]['folds_model_better_than_hold']=sum(x['forecast_minus_hold_mse']<0 for x in r)
    doc={'generated_utc':datetime.now(timezone.utc).isoformat(),'device':str(device),
        'fold_manifest_sha256':manifest_digest,'definition':{
          'forecast':'Predicted future VA for each of 20 0.5-second steps',
          'recognition_hold':'Sensor-input-matched baseline: recognized current VA repeated for 20 steps',
          'within_horizon_delta':'Future at each step minus first predicted/true future step; first step has zero delta',
          'delta_std_ratio':'Prediction change SD / ground-truth change SD pooled over windows and horizon',
          'ccc_caution':'Pooled CCC is not a measure of change forecasting; use within-horizon change and hold comparison',
          'sample_caution':'Overlapping windows and steps are correlated; fold SD is descriptive, not confidence interval'},
        'provenance':provenance,'folds':rows,'aggregate':averages,'test_set_accessed':False}
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    (out/'trajectory_summary.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write_csv(out/'trajectory_by_fold.csv',rows,list(rows[0]))
    write_csv(out/'trajectory_by_subject.csv',subject_rows,list(subject_rows[0]))
    write_csv(out/'trajectory_by_horizon.csv',horizon,list(horizon[0]))
    lines=['# CASE-B2 — Five-fold held-out-participant trajectory diagnostics','',
       '## Scope and definitions','',
       'Five development-only folds; 25 out-of-training participants, five per model. Test participants 26–30 were not loaded.','',
       '- **Model forecast**: 20-step future prediction at 2 Hz.',
       '- **Recognition hold**: repeat the model’s physiology-derived current-time valence/arousal estimate for all future steps. No ground-truth emotion-label history is supplied as input.',
       '- **Within-horizon delta**: each future point minus the first future point; this tests whether the **shape changes**, not just absolute VA alignment.',
       '- **MSE difference**: forecast MSE minus hold MSE; negative means the forecast improves on the hold baseline.',
       '- Checkpoint objective MSE was recomputed on all 7,140 windows in each fold and cross-checked against the original fold summary.','',
       '## Fold results','',
       '| Fold | Label | Forecast MSE | Hold MSE | Forecast − hold | Change CCC | Pred/true delta SD |',
       '|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['fold']} | {row['label']} | {row['forecast_mse']:.5f} | {row['hold_mse']:.5f} | "
                     f"{row['forecast_minus_hold_mse']:+.5f} | {row['change_ccc']:.4f} | {row['delta_std_ratio']:.4f} |")
    lines += ['','## Mean ± sample SD across 5 folds','',
         '| Label | Forecast MSE | Hold MSE | Forecast − hold | Change CCC | Delta SD ratio | Folds better than hold |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for label in LABELS:
        a=averages[label]
        def f(key):return f"{a[key]['mean']:.4f} ± {a[key]['sample_sd']:.4f}"
        lines.append(f"| {label} | {f('forecast_mse')} | {f('hold_mse')} | {f('forecast_minus_hold_mse')} | "
                     f"{f('change_ccc')} | {f('delta_std_ratio')} | {a['folds_model_better_than_hold']}/5 |")
    lines += ['','## Scientific interpretation limits','',
         'The 20-step pooled CCCs from the training reports cannot establish trajectory forecasting skill. Within-horizon delta CCC and standard-deviation ratio are distinct tests of time evolution; the recognition-hold comparison tests whether the full forecast improves on a physiology-only constant future baseline. Neither metric alone demonstrates useful anticipatory forecasting.',
         'The hold baseline has exactly zero within-horizon change, but it may still outperform an inaccurate moving forecast. Because the model and hold use the same recognized current value, this is an input-matched comparison; ground-truth last-observed VA persistence would be an **oracle-information** comparator and is not included here.',
         'Validation folds are chosen for checkpoint selection, so evaluation is model-selection-conditioned; treat results as developmental, not unbiased final-test performance. Five folds are not five independent training datasets, and overlapping windows are heavily correlated. Report descriptive fold summaries, not window-based significance tests.',
         'All folds share the eight CASE stimulus-video identities; this assesses unseen subjects, not unseen stimuli. No test-set subjects were accessed.','',
         '## Outputs','',
         '- `trajectory_summary.json`: definitions, checksums, full fold metrics and descriptive aggregation',
         '- `trajectory_by_fold.csv`: full-forecast and within-horizon metrics',
         '- `trajectory_by_subject.csv`: per-participant forecast versus hold',
         '- `trajectory_by_horizon.csv`: horizon-dependent forecast MSE, CCC and variability','']
    (out/'trajectory_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'PASS all five held-out folds; output={out}',flush=True)
    for label in LABELS:
        a=averages[label];print(f"{label}: mean forecast-minus-hold MSE={a['forecast_minus_hold_mse']['mean']:+.6f}; "
               f"mean within-horizon CCC={a['change_ccc']['mean']:.5f}; "
               f"mean delta-SD ratio={a['delta_std_ratio']['mean']:.5f}",flush=True)
    for p in sorted(out.iterdir()): print('Saved:',p,flush=True)

if __name__=='__main__':
    main()
