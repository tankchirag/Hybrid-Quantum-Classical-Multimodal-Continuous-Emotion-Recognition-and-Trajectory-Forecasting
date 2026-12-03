"""Generate indexed CASE-V2 Fold-1 manifests from verified existing sequences.

DOES NOT duplicate waveform windows and DOES NOT generate new signals.

Usage:
  python -m tools.case_v2.manifests --check-only
  python -m tools.case_v2.manifests --write

The manifests use original V1 window starts 1..N-1 (start 0 excluded for
causal framing) and load original V1 target arrays by path and index.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys

from .inspect import run_audit

FIELDNAMES = (
    'split', 'subject_id', 'video_id', 'sequence_path', 'v1_target_path',
    'v1_window_start', 'frame_start', 'observation_steps', 'forecast_steps',
)


def manifest_rows(audit_rows: list[dict], split: str):
    for entry in audit_rows:
        subject = entry['subject_id']
        if split == 'train' and subject not in range(6, 26):
            continue
        if split == 'validation' and subject not in range(1, 6):
            continue
        for original_start in range(1, entry['eligible_windows'] + 1):
            yield {
                'split': split, 'subject_id': subject, 'video_id': entry['video_id'],
                'sequence_path': entry['sequence_path'], 'v1_target_path': entry['v1_target_path'],
                'v1_window_start': original_start, 'frame_start': original_start - 1,
                'observation_steps': 120, 'forecast_steps': 20,
            }


def write_csv_text(rows) -> str:
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=FIELDNAMES, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def build(root: Path, write: bool):
    checked = run_audit(root, list(range(1, 26)), deep=False)
    train = list(manifest_rows(checked, 'train'))
    validation = list(manifest_rows(checked, 'validation'))
    assert all(6 <= r['subject_id'] <= 25 for r in train)
    assert all(1 <= r['subject_id'] <= 5 for r in validation)
    print(f'Fold 1 indexed windows: train={len(train)}, validation={len(validation)}')
    out = root / 'processed_v2' / 'manifests'
    if not write:
        print('CHECK-ONLY: no files written.')
        return
    if any((out / f'fold1_{split}.csv').exists() for split in ('train', 'validation')):
        raise FileExistsError('Fold-1 manifest already exists; refusing overwrite. Review existing artifacts first.')
    out.mkdir(parents=True, exist_ok=True)
    # Path/indices only: no waveforms copied into manifests.
    for split, rows in (('train', train), ('validation', validation)):
        path = out / f'fold1_{split}.csv'
        path.write_text(write_csv_text(rows), encoding='utf-8')
        print('WROTE:', path)
    (out / 'fold1_contract.json').write_text(json.dumps({
        'dataset': 'CASE-V2-waveform', 'fold': 1,
        'train_subjects': list(range(6, 26)), 'validation_subjects': list(range(1, 6)),
        'sealed_subjects': list(range(26, 31)),
        'observation_steps': 120, 'forecast_steps': 20, 'frame_samples': 500,
        'original_v1_start_min': 1, 'frame_start_equals': 'v1_window_start - 1',
        'target_source': 'existing CASE-V1 NPZ / label_history and y',
        'history_policy': 'no ground-truth VA history given as model input',
        'note': 'CSV file paths are Windows-local. Rewrite/relocate paths when transferring to HPC.',
        'samples_train': len(train), 'samples_validation': len(validation),
    }, indent=2), encoding='utf-8')
    print('PASS: Fold-1 manifests created; V1 and V2 sequences unchanged.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--write', action='store_true')
    p.add_argument('--root', type=Path, default=Path(r'D:\Datasets\CASE'))
    args = p.parse_args(argv)
    build(args.root, write=args.write)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
