#!/usr/bin/env python3
"""Read-only CASE physiological shift audit, excluding test split.

Reconstructs unique 2-Hz samples from stride-one window NPZ archives.
Outputs CSV/JSON/Markdown; does not train models or modify inputs.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

DEFAULT_CHANNELS = ['ecg','bvp','gsr','rsp','skt','emg_zygo','emg_coru','emg_trap']

def reconstruct(X, y, hist):
    if X.ndim != 3 or X.shape[1:] != (120,8):
        raise ValueError(f'Unexpected input window shape {X.shape}')
    if y.shape != (len(X),20,2) or hist.shape != (len(X),120,2):
        raise ValueError('Unexpected target shapes')
    if not all(np.isfinite(a).all() for a in (X,y,hist)):
        raise ValueError('Nonfinite arrays')
    if len(X)>1:
        # First observation in window 1 onward reconstructs the 120+N-1 observed values.
        if not np.allclose(X[:-1,1:,:],X[1:,:-1,:],rtol=1e-5,atol=1e-6):
            raise ValueError('Window continuity mismatch')
    return np.concatenate([X[0], X[1:,-1,:]],axis=0)

def read_rows(root, split):
    manifest=root/'manifests'/f'{split}_manifest.csv'
    with manifest.open(newline='',encoding='utf-8') as fh:
        rows=list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f'Empty manifest {manifest}')
    if 'file_name' not in rows[0]:
        raise ValueError('Expected file_name field in manifest')
    return rows

def describe(seq, channel, split, subject, video):
    x=np.asarray(seq,dtype=np.float64)
    delta=np.diff(x)
    return dict(split=split,subject_id=subject,video_id=video,channel=channel,
                n_samples=len(x),mean=float(x.mean()),sd=float(x.std()),
                mean_abs_step=float(np.abs(delta).mean()) if len(delta) else None,
                sd_step=float(delta.std()) if len(delta) else None,
                p05=float(np.quantile(x,.05)),p95=float(np.quantile(x,.95)))

def fmt(v): return 'n/a' if v is None else f'{v:.3f}'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset-root',type=Path,default=Path('datasets/case_processed'))
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args()
    root=args.dataset_root
    per_video=[]
    subject_channel=defaultdict(list)
    summary={}
    for split in ('train','validation'):
        rows=read_rows(root,split)
        subjects=set(); videos=defaultdict(set)
        for row in rows:
            path=root/'samples'/row['file_name']
            with np.load(path,allow_pickle=True) as d:
                X=np.asarray(d['X']); y=np.asarray(d['y']); hist=np.asarray(d['label_history'])
                sid=int(np.asarray(d['subject_id']).item())
                vid=int(np.asarray(d['video_id']).item())
                seq=reconstruct(X,y,hist)
                if 'subject_id' in row and str(row['subject_id']).strip():
                    assert sid==int(row['subject_id']),path
                if 'video_id' in row and str(row['video_id']).strip():
                    assert vid==int(row['video_id']),path
            subjects.add(sid)
            if vid in videos[sid]: raise ValueError(f'Duplicate subject/video: {sid}/{vid}')
            videos[sid].add(vid)
            for i,ch in enumerate(DEFAULT_CHANNELS):
                record=describe(seq[:,i],ch,split,sid,vid)
                per_video.append(record)
                subject_channel[(split,sid,ch)].append(seq[:,i].astype(np.float64))
        summary[split]={'subjects':sorted(subjects),'files':len(rows),'videos_per_subject':{str(k):len(v) for k,v in sorted(videos.items())}}
    if set(summary['train']['subjects']) & set(summary['validation']['subjects']):
        raise ValueError('Subjects shared between train and validation')
    per_subject=[]
    for (split,sid,ch),parts in sorted(subject_channel.items()):
        # Aggregate whole video signals; do not create spurious first-difference at video boundaries.
        values=np.concatenate(parts)
        steps=np.concatenate([np.diff(x) for x in parts if len(x)>1])
        per_subject.append(dict(split=split,subject_id=sid,channel=ch,n_samples=len(values),
                                mean=float(values.mean()),sd=float(values.std()),
                                mean_abs_step=float(np.abs(steps).mean()),sd_step=float(steps.std()),
                                p05=float(np.quantile(values,.05)),p95=float(np.quantile(values,.95))))
    comparisons=[]
    for ch in DEFAULT_CHANNELS:
        for key in ('mean','sd','mean_abs_step','sd_step'):
            train=np.array([r[key] for r in per_subject if r['split']=='train' and r['channel']==ch])
            val=np.array([r[key] for r in per_subject if r['split']=='validation' and r['channel']==ch])
            for r in (x for x in per_subject if x['split']=='validation' and x['channel']==ch):
                comparisons.append(dict(subject_id=r['subject_id'],channel=ch,statistic=key,
                                        validation_value=r[key],training_mean=float(train.mean()),
                                        training_sd=float(train.std()),training_min=float(train.min()),
                                        training_max=float(train.max()),outside_training_range=bool(r[key]<train.min() or r[key]>train.max()),
                                        z_relative_to_training=float((r[key]-train.mean())/train.std()) if train.std()>1e-12 else None))
    result={'created_utc':datetime.now(timezone.utc).isoformat(),
            'purpose':'descriptive 2-Hz normalized physiology distribution diagnostic; not a causal or model performance test',
            'caveats':['Inputs are postprocessed 2-Hz samples, not original sensor data.',
                       'Full-subject normalization can mask global mean/variance shifts and use future information.',
                       'Subject-level observations, not overlapping windows, are the independent units.',
                       'The five validation subjects provide limited precision; do not infer significance from this report.',
                       'Test subjects 26-30 are not read.'],
            'dataset_root':str(root),'splits':summary,'per_video':per_video,'per_subject':per_subject,'validation_vs_train':comparisons}
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    def write_csv(path,data):
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    (out/'physiology_shift.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write_csv(out/'physiology_subject_features.csv',per_subject)
    write_csv(out/'physiology_video_features.csv',per_video)
    write_csv(out/'physiology_validation_comparison.csv',comparisons)
    lines=['# CASE-B2 — Physiological distribution diagnostic','',
           f'Created UTC: {result["created_utc"]}','',
           '## Design','',
           'Read-only evaluation of reconstructed **unique** 2-Hz, normalized physiology samples. '
           'No test subjects, new training, checkpoint modification, or interpretation of model causality.','',
           '## Dataset','',
           f'- Train: {len(summary["train"]["subjects"])} participants, {summary["train"]["files"]} video files',
           f'- Validation: {len(summary["validation"]["subjects"])} participants, {summary["validation"]["files"]} video files','',
           '## Validation deviations from training subject range','',
           '| Channel | Statistic | Outside-range subjects / 5 | IDs |','|---|---|---:|---|']
    for ch in DEFAULT_CHANNELS:
        for key in ('mean','sd','mean_abs_step','sd_step'):
            sub=[x for x in comparisons if x['channel']==ch and x['statistic']==key and x['outside_training_range']]
            lines.append(f'| {ch} | {key} | {len(sub)}/5 | {", ".join(str(x["subject_id"]) for x in sub) or "—"} |')
    lines+=['','## Interpretation','',
            'Outside-range means only that a validation participant statistic fell outside the minimum and maximum '
            'observed among 20 training participants. It does **not** prove distribution shift, model error, or causation.',
            'Global normalization may make the overall channel mean and SD artificially similar; within-video '
            'fluctuations and step-dynamics may be more informative.',
            'Follow up by relating input features to per-subject recognition/forecast errors, then testing controlled interventions.','',
            '## Limitations','']+[f'- {x}' for x in result['caveats']]
    (out/'physiology_shift_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('PASS:',summary['train']['files'],'train files,',summary['validation']['files'],'validation files')
    print('Saved:',out/'physiology_shift_report.md')
    print('Saved:',out/'physiology_shift.json')
    print('Saved:',out/'physiology_subject_features.csv')
    print('Saved:',out/'physiology_video_features.csv')
    print('Saved:',out/'physiology_validation_comparison.csv')
    for ch in DEFAULT_CHANNELS:
        diff=[r for r in comparisons if r['channel']==ch and r['statistic']=='mean_abs_step' and r['outside_training_range']]
        print(ch,'validation outside training range for mean_abs_step:',[r['subject_id'] for r in diff])
if __name__=='__main__': main()
