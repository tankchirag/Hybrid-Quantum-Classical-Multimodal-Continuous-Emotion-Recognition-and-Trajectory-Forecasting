"""Read-only audit for already-exported CASE-V2 development sequences.

Usage:
  python -m tools.case_v2.inspect --check
  python -m tools.case_v2.inspect --check --subjects 1-25
  python -m tools.case_v2.inspect --check --root D:\\Datasets\\CASE

Does not load raw DAQ files, does not regenerate frames, and never opens
subjects 26-30. Needs only NumPy and the standard library.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

CHANNELS = ("ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap")
T, H = 120, 20


def subjects_arg(text: str) -> list[int]:
    if '-' in text:
        left, right = text.split('-', 1)
        values = list(range(int(left), int(right) + 1))
    else:
        values = [int(x) for x in text.split(',')]
    if not values or len(set(values)) != len(values) or any(x < 1 or x > 25 for x in values):
        raise argparse.ArgumentTypeError('Only unique development subjects 1..25 are allowed')
    return values


def audit_one(root: Path, subject: int, video: int, *, deep: bool = True) -> dict:
    if not (1 <= subject <= 25 and 1 <= video <= 8):
        raise ValueError('Development subjects 1..25 and emotional videos 1..8 only')
    stem = f'sub_{subject:02d}_vid_{video:02d}'
    seq_path = root / 'processed_v2' / 'sequences' / f'{stem}.npz'
    v1_path = root / 'processed' / 'samples' / f'{stem}.npz'
    report_path = root / 'processed_v2' / 'reports' / f'{stem}.json'
    for p in (seq_path, v1_path, report_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('status') != 'PASS' or report.get('target_equivalence') is not True:
        raise AssertionError(f'{stem}: export report not PASS / targets not verified')
    if report.get('subject_id') != subject or report.get('video_id') != video:
        raise AssertionError(f'{stem}: report identity mismatch')
    with np.load(seq_path, allow_pickle=False) as data, np.load(v1_path, allow_pickle=False) as v1:
        needed = {'physiology', 'timestamps_ms', 'v1_frame_index_offset', 'subject_id', 'video_id', 'channel_names'}
        if not needed.issubset(data.files):
            raise AssertionError(f'{stem}: missing sequence keys: {sorted(needed-set(data.files))}')
        shape = data['physiology'].shape
        v1_x_shape, v1_y_shape, hist_shape = v1['X'].shape, v1['y'].shape, v1['label_history'].shape
        if len(shape) != 3 or shape[1:] != (8, 500):
            raise AssertionError(f'{stem}: incorrect sequence shape {shape}')
        if len(v1_x_shape) != 3 or v1_x_shape[1:] != (120, 8):
            raise AssertionError(f'{stem}: unexpected V1 X shape {v1_x_shape}')
        if v1_y_shape != (v1_x_shape[0], H, 2) or hist_shape != (v1_x_shape[0], T, 2):
            raise AssertionError(f'{stem}: invalid V1 supervision shapes')
        if shape[0] != v1_x_shape[0] - 1 + T - 1:
            raise AssertionError(f'{stem}: frame and matched V1 window counts differ')
        if int(data['v1_frame_index_offset']) != 1:
            raise AssertionError(f'{stem}: incorrect causal frame offset')
        if int(data['subject_id']) != subject or int(data['video_id']) != video:
            raise AssertionError(f'{stem}: sequence identity mismatch')
        if tuple(data['channel_names'].tolist()) != CHANNELS:
            raise AssertionError(f'{stem}: channel order mismatch')
        if report.get('eligible_window_count') != v1_x_shape[0] - 1:
            raise AssertionError(f'{stem}: report eligible-window count mismatch')
        if report.get('physiology_shape') != list(shape):
            raise AssertionError(f'{stem}: report shape mismatch')
        stamps = data['timestamps_ms']
        if stamps.shape != (shape[0],) or len(stamps) > 1 and not np.all(np.diff(stamps) == 500):
            raise AssertionError(f'{stem}: invalid 2-Hz timestamps')
        if deep:
            if not np.all(np.isfinite(data['physiology'])):
                raise AssertionError(f'{stem}: nonfinite physiology')
            if not np.all(np.isfinite(v1['y'][1:])) or not np.all(np.isfinite(v1['label_history'][1:])):
                raise AssertionError(f'{stem}: nonfinite target values')
    return {
        'subject_id': subject, 'video_id': video,
        'sequence_path': str(seq_path), 'v1_target_path': str(v1_path),
        'frame_count': int(shape[0]), 'eligible_windows': int(v1_x_shape[0] - 1),
        'status': 'PASS'
    }


def run_audit(root: Path, subjects: list[int], deep: bool = True) -> list[dict]:
    rows = []
    for subject in subjects:
        for video in range(1, 9):
            row = audit_one(root, subject, video, deep=deep)
            rows.append(row)
        print(f'Subject {subject:02d}: 8/8 PASS', flush=True)
    print(f'PASS: {len(rows)} V2 subject/video sequences; {sum(x["eligible_windows"] for x in rows)} eligible windows.')
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', required=True, help='Run read-only validation')
    p.add_argument('--root', type=Path, default=Path(r'D:\Datasets\CASE'))
    p.add_argument('--subjects', type=subjects_arg, default=list(range(1, 26)))
    p.add_argument('--fast', action='store_true', help='Skip full-array finite-value scan')
    args = p.parse_args(argv)
    run_audit(args.root, args.subjects, deep=not args.fast)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
