#!/usr/bin/env python3
"""Prepare five subject-grouped CASE CV folds without touching original data.

Reads only train/validation manifests (subjects 1..25). Builds separate fold
roots with read-only sample symlinks and original-schema train/validation CSVs.
Does NOT load test manifest, alter samples, or launch model training.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def read_manifest(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames is None or not {'subject_id','file_name'}.issubset(reader.fieldnames):
            raise ValueError(f'Missing subject_id/file_name headers in {path}')
        fields=list(reader.fieldnames)
        rows=list(reader)
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    return fields, rows


def save_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=Path('datasets/case_processed'))
    p.add_argument('--output-dir', type=Path, default=Path('runs/case_b2_cv_folds/20261126'))
    args=p.parse_args()
    source=args.dataset_root.resolve(strict=True)
    samples=source/'samples'
    if not samples.is_dir(): raise FileNotFoundError(samples)
    train_path=source/'manifests/train_manifest.csv'
    valid_path=source/'manifests/validation_manifest.csv'
    ftrain,rtrain=read_manifest(train_path)
    fval,rval=read_manifest(valid_path)
    if ftrain != fval: raise ValueError('Manifest column schemas differ; no output created')
    rows=rtrain+rval
    group=defaultdict(list)
    for r in rows:
        sid=int(r['subject_id'])
        if not 1 <= sid <= 25: raise ValueError(f'Unexpected development subject {sid}; no output created')
        filename=r['file_name']
        if Path(filename).name!=filename: raise ValueError(f'Unsafe sample filename: {filename}')
        if not (samples/filename).is_file(): raise FileNotFoundError(samples/filename)
        group[sid].append(r)
    if set(group)!=set(range(1,26)):
        raise ValueError(f'Expected exactly subjects 1..25, got {sorted(group)}')
    if len(rows)!=200 or len(set(r['file_name'] for r in rows))!=200:
        raise ValueError('Expected 200 distinct development files; inspect manifest')
    for sid, rr in group.items():
        if len(rr)!=8: raise ValueError(f'Subject {sid} has {len(rr)} files, expected 8')
    expected_train={int(x['subject_id']) for x in rtrain}
    expected_val={int(x['subject_id']) for x in rval}
    if expected_train!=set(range(1,21)) or expected_val!=set(range(21,26)):
        raise ValueError('Original train/validation subject assignments differ from expected')
    output=args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    output.mkdir(parents=True)
    fold_records=[]
    for fold in range(1,6):
        val=set(range(5*(fold-1)+1,5*fold+1))
        train=set(range(1,26))-val
        fold_root=output/f'fold_{fold:02d}'
        m=fold_root/'manifests'
        m.mkdir(parents=True)
        (fold_root/'samples').symlink_to(samples, target_is_directory=True)
        train_rows=[r for r in rows if int(r['subject_id']) in train]
        val_rows=[r for r in rows if int(r['subject_id']) in val]
        save_csv(m/'train_manifest.csv',ftrain,train_rows)
        save_csv(m/'validation_manifest.csv',ftrain,val_rows)
        assert len(train_rows)==160 and len(val_rows)==40
        fold_records.append({
            'fold':fold,'dataset_root':str(fold_root),
            'training_subject_ids':sorted(train),'validation_subject_ids':sorted(val),
            'training_files':len(train_rows),'validation_files':len(val_rows),
            'train_manifest_sha256':digest(m/'train_manifest.csv'),
            'validation_manifest_sha256':digest(m/'validation_manifest.csv'),
        })
    summary={
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'purpose':'five-fold subject-disjoint development-only CASE cross-validation',
        'source_dataset_root':str(source),'source_train_manifest_sha256':digest(train_path),
        'source_validation_manifest_sha256':digest(valid_path),
        'test_set_accessed':False,
        'samples_copied':False,
        'notes':['Five folds of 20 training and 5 validation subjects from subjects 1..25',
                 'Each fold points to the SAME original sample NPZ files using a symlink',
                 'No models trained; cross-validation results are not yet available',
                 'Existing trainer must be modified in a separate copy to accept each fold root'],
        'folds':fold_records,
    }
    (output/'fold_manifest.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['# CASE-B2 development cross-validation: fold manifest','',
           f"Generated: {summary['created_utc']}",
           '', '| Fold | Validation subjects | Training files | Validation files |',
           '|---|---|---:|---:|']
    for fr in fold_records:
        lines.append(f"| {fr['fold']} | {', '.join(map(str,fr['validation_subject_ids']))} | {fr['training_files']} | {fr['validation_files']} |")
    lines.extend(['','**Methods:** Subject-grouped 5-fold development CV using CASE subjects 1–25. '
                  'No original NPZ file is copied or modified. Each fold has its own CSV manifests. '
                  'Test subjects 26–30 are not read or used. No model training occurred.','',
                  '**Important:** Generated folds are a plan, not performance evidence. '
                  'A separate CV-enabled trainer must be verified before any GPU runs.',''])
    (output/'fold_manifest.md').write_text('\n'.join(lines),encoding='utf-8')
    print('PASS: 25 development subjects; 200 original files; 5 disjoint validation groups')
    for fr in fold_records:
        print(f"fold {fr['fold']}: val={fr['validation_subject_ids']} train_files=160 val_files=40")
    print('Saved:',output/'fold_manifest.json')
    print('Saved:',output/'fold_manifest.md')
    print('Test split not accessed. No training launched. No existing data modified.')

if __name__=='__main__':
    main()
