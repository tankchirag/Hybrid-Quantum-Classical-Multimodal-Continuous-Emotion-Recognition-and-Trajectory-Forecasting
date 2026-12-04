"""Read-only CASE-V2 development-cohort preprocessing audit.

Checks stored waveform/target alignment and summarizes participant signal/target
statistics. Does NOT establish raw-sensor filtering, physiological signal quality,
or causal online normalization: inspect original exporter/source for those claims.

python -m tools.diagnostics.audit_case_v2_preprocessing \
  --root /hpc/faststorage/chandrayan/thesis_case_v2/dataset \
  --out runs/case_v2/diagnostics/preprocessing_audit_20261204_v1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CHANNELS = ('ecg', 'bvp', 'gsr', 'rsp', 'skt', 'emg_zygo', 'emg_coru', 'emg_trap')


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sample_indices(n, limit):
    ensure(n > 0 and limit > 0, 'Nonempty sequence and positive limit required')
    return np.linspace(0, n-1, num=min(n, limit), dtype=np.int64)


def stats(values):
    a = np.asarray(values, dtype=np.float64).ravel()
    ensure(a.size > 0 and np.isfinite(a).all(), 'Empty or nonfinite observations')
    return {'n': int(a.size), 'mean': float(a.mean()), 'std': float(a.std()),
            'p01': float(np.percentile(a, 1)), 'p50': float(np.percentile(a, 50)),
            'p99': float(np.percentile(a, 99)), 'minimum': float(a.min()),
            'maximum': float(a.max())}


def parse_manifests(root):
    manifest_dir = root / 'processed_v2' / 'manifests'
    records = []
    digests = {}
    for split in ('train', 'validation'):
        path = manifest_dir / f'fold1_{split}.csv'
        ensure(path.is_file(), f'Missing {path}')
        digests[split] = sha256(path)
        with path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                sid, vid = int(row['subject_id']), int(row['video_id'])
                ensure(1 <= sid <= 25 and 1 <= vid <= 8, f'Sealed or invalid identity {sid}/{vid}')
                ensure(row['split'] == split, 'Split mismatch')
                ensure((split == 'train') == (sid >= 6), f'Wrong Fold1 cohort {sid}')
                ensure(int(row['frame_start']) == int(row['v1_window_start']) - 1,
                       'Causal index contract mismatch')
                ensure(int(row['v1_window_start']) >= 1, 'Excluded first window included')
                ensure((int(row['observation_steps']), int(row['forecast_steps'])) == (120, 20),
                       'Window contract changed')
                records.append((sid, vid, split))
    files = sorted(set(records))
    ensure(len(records) == 35500, f'Unexpected Fold1 windows {len(records)}')
    ensure(len(files) == 200, f'Expected 25 subjects * 8 videos, got {len(files)}')
    ensure(set(s for s, _, _ in files) == set(range(1, 26)), 'Missing/invalid development subject')
    ensure(all(len([x for x in files if x[0] == sid]) == 8 for sid in range(1, 26)),
           'Missing subject videos')
    return files, digests, {'train': sum(x[2] == 'train' for x in records),
                            'validation': sum(x[2] == 'validation' for x in records)}


def inspect_file(root, sid, vid, cap):
    stem = f'sub_{sid:02d}_vid_{vid:02d}.npz'
    sp = root / 'processed_v2' / 'sequences' / stem
    tp = root / 'processed' / 'samples' / stem
    rp = root / 'processed_v2' / 'reports' / stem.replace('.npz', '.json')
    ensure(sp.is_file() and tp.is_file() and rp.is_file(), f'Missing source/target/report {stem}')
    report = json.loads(rp.read_text(encoding='utf-8'))
    ensure(report.get('status') == 'PASS' and report.get('target_equivalence') is True
           and report.get('v1_waveform_endpoint_equivalence') is True, f'Exporter report invalid: {stem}')
    ensure((report.get('subject_id'), report.get('video_id')) == (sid, vid), 'Report identity mismatch')
    with np.load(sp, allow_pickle=False) as z:
        x = z['physiology']
        t = z['timestamps_ms']
        names = tuple(z['channel_names'].tolist())
        offset = int(z['v1_frame_index_offset'])
        ensure(x.ndim == 3 and x.shape[1:] == (8, 500), f'Invalid waveform dims {stem}: {x.shape}')
        ensure(len(t) == len(x) and np.all(np.diff(t) == 500), f'Bad time grid {stem}')
        ensure(names == CHANNELS and offset == 1, f'Channel/index mismatch {stem}')
        ids = sample_indices(len(x), cap)
        sample = x[ids].astype(np.float64)
    ensure(np.isfinite(sample).all(), f'Nonfinite waveform {stem}')
    with np.load(tp, allow_pickle=False) as z:
        h = z['label_history']
        y = z['y']
        ensure(h.ndim == 3 and h.shape[1:] == (120, 2), f'Invalid history {stem}')
        ensure(y.ndim == 3 and y.shape[1:] == (20, 2), f'Invalid forecast {stem}')
        ensure(len(h) == len(y) and len(x) == len(h) - 1 + 119,
               f'V2/V1 length mismatch {stem}: frames={len(x)}, windows={len(h)}')
        rec = h[1:, -1, :]
        # Sample target values without repeatedly storing overlapping future windows.
        targets = rec[sample_indices(len(rec), min(cap, len(rec)))]
    ensure(np.isfinite(targets).all(), f'Nonfinite targets {stem}')
    return sample, targets, {'subject': sid, 'video': vid, 'frames': int(len(x)),
                             'v1_windows': int(len(h)), 'sampled_frames': len(ids),
                             'report_sha256': sha256(rp)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path, help='CASE root containing processed/ and processed_v2/')
    p.add_argument('--out', required=True, type=Path, help='New output directory, never overwritten')
    p.add_argument('--max-frames-per-video', type=int, default=128)
    args = p.parse_args()
    ensure(not args.out.exists(), f'Refusing overwrite {args.out}')
    ensure(args.max_frames_per_video > 0, 'Frame cap must be positive')
    files, digests, counts = parse_manifests(args.root)
    per_subject = defaultdict(lambda: {'wave': [], 'targets': [], 'files': []})
    for k, (sid, vid, split) in enumerate(files, 1):
        wave, target, info = inspect_file(args.root, sid, vid, args.max_frames_per_video)
        per_subject[sid]['wave'].append(wave)
        per_subject[sid]['targets'].append(target)
        per_subject[sid]['files'].append(info)
        if k % 20 == 0:
            print(f'Validated {k}/{len(files)} development video files', flush=True)
    subjects = {}
    for sid, v in sorted(per_subject.items()):
        a = np.concatenate(v['wave'])  # (sampled frames, channel, 500)
        y = np.concatenate(v['targets'])  # (sampled frames, valence/arousal)
        subjects[str(sid)] = {
            'split': 'validation' if sid <= 5 else 'train',
            'waveform': {name: stats(a[:, i, :]) for i, name in enumerate(CHANNELS)},
            'recognition_target': {name: stats(y[:, i]) for i, name in enumerate(('valence', 'arousal'))},
            'files': v['files'],
        }
    doc = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'CASE-V2 development participants 1-25; no source raw files or sealed subjects accessed',
        'manifest_sha256': digests, 'manifest_windows': counts,
        'analysis': 'Descriptive sampled high-resolution waveform and reused V1 recognition-target distributions',
        'sampling': {'max_frames_per_video': args.max_frames_per_video,
                     'selection': 'linspace evenly distributed frame indices per video',
                     'caution': 'Frame sample is descriptive; not a statistically independent sample'},
        'cannot_establish': [
            'Explicit low-pass/anti-alias filtering in upstream exporter (requires code audit)',
            'Spectral fidelity against 1-kHz raw source (requires raw waveforms)',
            'Annotation anti-aliasing (requires source preprocessing code)',
            'Real-time/causal participant normalization (current contract uses full-subject statistics)',
            'Cause of generalisation or forecasting failures',
        ],
        'subjects': subjects, 'sealed_test_accessed': False,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'audit.json').write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (args.out / 'subject_summary.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['subject', 'split', 'kind', 'channel', 'n', 'mean', 'std', 'p01', 'p50', 'p99', 'minimum', 'maximum'])
        for sid, result in subjects.items():
            for kind, fields in (('waveform', result['waveform']), ('recognition_target', result['recognition_target'])):
                for name, value in fields.items():
                    writer.writerow([sid, result['split'], kind, name] + [value[k] for k in ('n','mean','std','p01','p50','p99','minimum','maximum')])
    print(f'PASS: saved {args.out / "audit.json"} and {args.out / "subject_summary.csv"}', flush=True)
    print('NOTE: No claim of anti-alias filtering or matched V1-V2 improvement', flush=True)


if __name__ == '__main__':
    main()
