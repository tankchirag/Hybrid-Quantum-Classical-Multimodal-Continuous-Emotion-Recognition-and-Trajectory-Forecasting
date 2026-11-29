#!/usr/bin/env python3
"""Reproducible descriptive CASE B2 subject-level physiology/error cross-analysis.

Inputs: 2 JSON reports created by existing read-only diagnostics.
Outputs: CSV, JSON, Markdown. Does not inspect dataset, test subjects or checkpoint.
All associations are exploratory; five validation subjects cannot establish causality.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

CHANNELS = ('ecg','bvp','gsr','rsp','skt','emg_zygo','emg_coru','emg_trap')
FEATURES = ('mean','sd','mean_abs_step','sd_step')
LABELS = ('valence','arousal')

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def pearson(xs, ys):
    n=len(xs)
    if n<3: return None
    ax=sum(xs)/n; ay=sum(ys)/n
    a=sum((x-ax)*(y-ay) for x,y in zip(xs,ys))
    b=sum((x-ax)**2 for x in xs); c=sum((y-ay)**2 for y in ys)
    return a/math.sqrt(b*c) if b>1e-16 and c>1e-16 else None

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--physiology',type=Path,required=True)
    ap.add_argument('--evaluation',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args()
    phys=read(args.physiology); ev=read(args.evaluation)
    if ev.get('no_ground_truth_label_history_input') is not True: raise ValueError('Expected no-history checkpoint')
    if ev['splits']['val'].get('partial') or ev['splits']['train'].get('partial'): raise ValueError('Requires full evaluation')
    if any('test' in str(k).lower() for k in phys.get('splits',{})): raise ValueError('Unexpected test data')
    expected_train=set(ev['splits']['train']['subjects']); expected_val=set(ev['splits']['val']['subjects'])
    if expected_train & expected_val: raise ValueError('Training and validation subjects overlap')
    p_index={(r['split'],int(r['subject_id']),r['channel']):r for r in phys['per_subject']}
    expected_keys={(sp,sid,ch) for sp,ids in [('train',expected_train),('validation',expected_val)] for sid in ids for ch in CHANNELS}
    if set(p_index)!=expected_keys: raise ValueError('Mismatch in physiology participants/channels')
    compare_index={(int(r['subject_id']),r['channel'],r['statistic']):r for r in phys['validation_vs_train']}
    expected_compare={(sid,ch,stat) for sid in expected_val for ch in CHANNELS for stat in FEATURES}
    if set(compare_index)!=expected_compare: raise ValueError('Mismatch in physiology comparison entries')
    rows=[]
    for sid in sorted(expected_val):
        subject=ev['splits']['val']['per_subject'][str(sid)]
        for ch in CHANNELS:
            for stat in FEATURES:
                p=compare_index[(sid,ch,stat)]
                base=dict(subject_id=sid,channel=ch,statistic=stat,physiology_value=float(p['validation_value']),
                          training_min=float(p['training_min']),training_max=float(p['training_max']),
                          training_mean=float(p['training_mean']),outside_training_range=bool(p['outside_training_range']),
                          physiology_train_z=(None if p['z_relative_to_training'] is None else float(p['z_relative_to_training'])))
                for label in LABELS:
                    f=subject['forecasting'][label]; rec=subject['recognition'][label]; hold=subject['recognition_hold'][label]
                    rows.append(dict(**base,label=label,forecast_ccc=float(f['ccc']),forecast_rmse=float(f['rmse']),
                                     forecast_mse=float(f['mse']),forecast_prediction_bias=float(f['prediction_mean']-f['target_mean']),
                                     recognition_ccc=float(rec['ccc']),recognition_rmse=float(rec['rmse']),
                                     hold_rmse=float(hold['rmse']),forecast_minus_hold_mse=float(f['mse']-hold['mse'])))
    associations=[]
    for ch in CHANNELS:
        for stat in FEATURES:
            for label in LABELS:
                subset=[r for r in rows if r['channel']==ch and r['statistic']==stat and r['label']==label]
                subset.sort(key=lambda x:x['subject_id'])
                z=[r['physiology_train_z'] for r in subset]
                rmse=[r['forecast_rmse'] for r in subset]
                ccc=[r['forecast_ccc'] for r in subset]
                associations.append(dict(channel=ch,statistic=stat,label=label,n_subjects=len(subset),
                                         pearson_physiology_z_vs_forecast_rmse=pearson(z,rmse) if all(v is not None for v in z) else None,
                                         pearson_physiology_z_vs_forecast_ccc=pearson(z,ccc) if all(v is not None for v in z) else None))
    flags=[r for r in rows if r['outside_training_range'] and r['label']=='valence']
    lines=['# CASE-B2 — Physiological features versus unseen-subject errors','',
           'Generated UTC: '+datetime.now(timezone.utc).isoformat(),'','## Sources','',
           f'- Physiology: `{args.physiology}`',f'- Checkpoint evaluation: `{args.evaluation}`',
           f'- Checkpoint: `{ev.get("checkpoint","unknown")}`','','## Study design','',
           f'- {len(expected_train)} train and {len(expected_val)} validation subjects; *no test subjects*.','- All channels measured from reconstructed 2-Hz, normalized signals.',
           '- Each validation subject contributes one observation per channel/feature; the same subject contributes both emotion labels.',
           '- Out-of-range is defined against the range of 20 training-participant summary statistics.','',
           '## Out-of-range physiological features and associated forecasting outcomes','',
           '| Subject | Channel | Statistic | Validation value | Training range | Valence RMSE | Arousal RMSE |','|---:|---|---|---:|---|---:|---:|']
    for r in sorted(flags,key=lambda r:(r['subject_id'],r['channel'],r['statistic'])):
        ar=next(x for x in rows if x['subject_id']==r['subject_id'] and x['channel']==r['channel'] and x['statistic']==r['statistic'] and x['label']=='arousal')
        lines.append(f'| {r["subject_id"]} | {r["channel"]} | {r["statistic"]} | {r["physiology_value"]:.4f} | [{r["training_min"]:.4f}, {r["training_max"]:.4f}] | {r["forecast_rmse"]:.3f} | {ar["forecast_rmse"]:.3f} |')
    lines+=['','## Validation subjects: error and baseline','',
            '| ID | Forecast V CCC | Forecast V RMSE | Forecast A CCC | Forecast A RMSE | V minus hold MSE | A minus hold MSE |','|---:|---:|---:|---:|---:|---:|---:|']
    for sid in sorted(expected_val):
        v=ev['splits']['val']['per_subject'][str(sid)]['forecasting']['valence']; a=ev['splits']['val']['per_subject'][str(sid)]['forecasting']['arousal']
        hv=ev['splits']['val']['per_subject'][str(sid)]['recognition_hold']['valence']; ha=ev['splits']['val']['per_subject'][str(sid)]['recognition_hold']['arousal']
        lines.append(f'| {sid} | {v["ccc"]:.3f} | {v["rmse"]:.3f} | {a["ccc"]:.3f} | {a["rmse"]:.3f} | {v["mse"]-hv["mse"]:+.4f} | {a["mse"]-ha["mse"]:+.4f} |')
    lines+=['','## Exploratory associations','',
            'Pearson coefficients are saved in `physiology_error_associations.csv` to support **hypothesis generation only**. '
            'There are only five validation participants and 64 exploratory comparisons (8 channels × 4 features × 2 labels). '
            'Do **not** use uncorrected correlations as evidence of effects or identify top coefficients as discoveries.','',
            '## Interpretation','',
            '- GSR step dynamics for subjects 21 and 23 merit follow-up, but this does not show they caused poor forecasting.',
            '- Subject 24 shows unusual physiology without being the worst validation performer.',
            '- Post-hoc normalization with whole-subject statistics can obscure between-person effects.',
            '- These summary statistics do not test whether physiological patterns are informative about labels; they only describe marginal signals.',
            '- A controlled evaluation (e.g. pre-specified channel ablation and participant-grouped validation) would be required to test a mechanism.','',
            '## Next decision','',
            'Keep the existing B2 checkpoint and evaluate whether the generalization gap persists across participant-grouped folds before changing preprocessing or loss. '
            'A separate controlled channel ablation can test whether GSR specifically affects transfer.','']
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    destinations=[out/'physiology_vs_errors.json',out/'physiology_vs_errors.csv',out/'physiology_error_associations.csv',out/'physiology_vs_errors_report.md']
    for p in destinations:
        if p.exists(): raise FileExistsError(f'Will not overwrite: {p}')
    destinations[0].write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),physiology_source=str(args.physiology),evaluation_source=str(args.evaluation),validation_rows=rows,exploratory_correlations=associations),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    def save_csv(path,rs):
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    save_csv(destinations[1],rows)
    save_csv(destinations[2],associations)
    destinations[3].write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'PASS: {len(expected_train)} train, {len(expected_val)} validation subjects; {len(rows)} feature/error rows')
    print('Outside-range feature findings:',len(flags),'(one per subject/channel/statistic)')
    for p in destinations: print('Saved:',p)

if __name__=='__main__': main()
