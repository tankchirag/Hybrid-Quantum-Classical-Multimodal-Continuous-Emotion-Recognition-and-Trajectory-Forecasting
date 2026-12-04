#!/usr/bin/env python3
"""Read-only summary of CASE-V2 B2 checkpoint diagnostics (no torch / GPU required).

The input must be an existing evaluate_case_v2_b2_checkpoint.py output directory.
Generated files go to a new explicit output directory; existing results are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS = ('valence', 'arousal')
SPLITS = ('train', 'validation')


def require_float(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'Non-finite {name}')
    return value


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def unique_row(rows, **filters):
    matches = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in filters.items())]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one row for {filters}, got {len(matches)}')
    return matches[0]


def summarize(source):
    required = {name: source / name for name in ('diagnostics.json', 'by_subject.csv', 'by_horizon.csv')}
    for path in required.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    data = json.loads(required['diagnostics.json'].read_text(encoding='utf-8'))
    subjects = read_csv(required['by_subject.csv'])
    horizons = read_csv(required['by_horizon.csv'])
    splits = data['splits']
    if not all(name in splits for name in SPLITS):
        raise ValueError('Require full training and validation diagnostics; do not use partial reports')
    if data.get('sealed_test_accessed') is not False:
        raise ValueError('Sealed test protection not confirmed')
    if any(splits[s].get('partial') is not False for s in SPLITS):
        raise ValueError('Partial split results are not scientific evaluations')
    if (splits['train']['windows'], splits['validation']['windows']) != (28400, 7100):
        raise ValueError('Unexpected Fold-1 window counts')

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'input_sha256': {name: file_hash(path) for name, path in required.items()},
        'source_commit': data.get('source_commit'),
        'checkpoint_sha256': data.get('checkpoint_sha256'),
        'checkpoint_epoch': data.get('checkpoint_epoch'),
        'fold': 1,
        'subjects_train': splits['train']['subjects'],
        'subjects_validation': splits['validation']['subjects'],
        'generalisation_gap': data['generalisation_gap'],
        'forecast_vs_recognition_hold_by_subject': {},
        'forecast_horizon_endpoints': {},
        'forecast_change': {},
        'caveats': [
            'Predicted future level CCC is not future-change skill.',
            'Within-horizon delta is measured relative to the first future step, not a true current-time label.',
            'The recognition-hold baseline uses model-estimated current emotion, not privileged ground-truth label history.',
            'These are correlated overlapping windows; participant is the independent unit.',
            'One trained epoch cannot establish validation-loss trends over epochs.',
            'V1 and V2 require identical eligible windows and controlled model/training budgets before claiming improvement.'
        ],
    }
    for split in SPLITS:
        detail = splits[split]
        report['forecast_change'][split] = {
            'within_horizon_change': detail['within_horizon_change'],
            'per_window_trajectory_variation': detail['per_window_trajectory_variation'],
            'recognition_hold_comparison': detail['recognition_hold_comparison'],
        }
        for label in LABELS:
            m = detail['within_horizon_change'][label]
            v = detail['per_window_trajectory_variation'][label]
            report['forecast_change'][split].setdefault('summary_by_label', {})[label] = {
                'change_ccc': require_float(m['ccc'], 'change CCC'),
                'change_pcc': m.get('pcc'),
                'change_prediction_std': require_float(m['prediction_std'], 'change predicted SD'),
                'change_target_std': require_float(m['target_std'], 'change target SD'),
                'within_window_sd_ratio': require_float(v['within_window_sd_ratio'], 'SD ratio'),
            }

    for label in LABELS:
        per_subject = []
        for sid in range(1, 6):
            fore = unique_row(subjects, split='validation', subject=sid, task='forecasting', label=label)
            hold = unique_row(subjects, split='validation', subject=sid, task='recognition_hold', label=label)
            fm, hm = require_float(fore['mse'], 'forecast MSE'), require_float(hold['mse'], 'hold MSE')
            per_subject.append({
                'subject': sid, 'forecast_mse': fm, 'hold_mse': hm,
                'forecast_minus_hold_mse': fm - hm,
                'forecast_ccc': require_float(fore['ccc'], 'forecast CCC'),
                'hold_ccc': require_float(hold['ccc'], 'hold CCC'),
            })
        report['forecast_vs_recognition_hold_by_subject'][label] = per_subject
        endpoints = []
        for step in (1, 5, 10, 15, 20):
            h = unique_row(horizons, split='validation', label=label, horizon_step=step)
            endpoints.append({
                'step': step, 'seconds': require_float(h['seconds'], 'seconds'),
                'mse': require_float(h['mse'], 'horizon MSE'),
                'ccc': require_float(h['ccc'], 'horizon CCC'),
                'prediction_std': require_float(h['prediction_std'], 'horizon prediction SD'),
                'target_std': require_float(h['target_std'], 'horizon target SD'),
            })
        report['forecast_horizon_endpoints'][label] = endpoints
        # All available horizons must cover all 20 points for both splits.
        for split in SPLITS:
            for step in range(1, 21):
                unique_row(horizons, split=split, label=label, horizon_step=step)
    return report


def render_markdown(report):
    gap = report['generalisation_gap']
    lines = [
        '# CASE-V2 B2 Fold 1 — frozen-checkpoint diagnostic summary', '',
        '## Provenance', '',
        f"- Source commit: `{report['source_commit']}`",
        f"- Checkpoint SHA-256: `{report['checkpoint_sha256']}`",
        f"- Checkpoint epoch: `{report['checkpoint_epoch']}`", '',
        '## Generalisation', '',
        f"- Train inference MSE: **{gap['train_inference_mse']:.6f}**",
        f"- Validation inference MSE: **{gap['validation_inference_mse']:.6f}**",
        f"- Validation minus train MSE: **{gap['validation_minus_train_mse']:+.6f}**",
        f"- Validation/train MSE ratio: **{gap['validation_divided_by_train']:.3f}x**", '',
        '## Forecast vs model-recognition hold (held-out subjects)', '',
        'Positive forecast-minus-hold MSE means forecasting is worse.', '',
        '| Channel | Subject | Forecast MSE | Hold MSE | Forecast - hold | Forecast CCC | Hold CCC |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label in LABELS:
        for row in report['forecast_vs_recognition_hold_by_subject'][label]:
            lines.append(f"| {label} | {row['subject']} | {row['forecast_mse']:.5f} | {row['hold_mse']:.5f} | {row['forecast_minus_hold_mse']:+.5f} | {row['forecast_ccc']:.4f} | {row['hold_ccc']:.4f} |")
    lines += ['', '## Within-horizon change and trajectory variation', '',
              '| Split | Channel | Change CCC | Predicted/true within-window SD ratio |',
              '|---|---|---:|---:|']
    for split in SPLITS:
        for label in LABELS:
            r = report['forecast_change'][split]['summary_by_label'][label]
            lines.append(f"| {split} | {label} | {r['change_ccc']:.7f} | {r['within_window_sd_ratio']:.6f} |")
    lines += ['', '## Held-out horizon endpoints', '',
              '| Channel | Horizon (s) | MSE | CCC | Pred SD | True SD |',
              '|---|---:|---:|---:|---:|---:|']
    for label in LABELS:
        for h in report['forecast_horizon_endpoints'][label]:
            lines.append(f"| {label} | {h['seconds']:.1f} | {h['mse']:.5f} | {h['ccc']:.5f} | {h['prediction_std']:.5f} | {h['target_std']:.5f} |")
    lines += ['', '## Interpretation safeguards', '']
    lines += [f'- {item}' for item in report['caveats']]
    lines += ['', 'This summary is descriptive evidence, **not** a causal attribution to anti-aliasing or a matched V1-V2 performance comparison.', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics-dir', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path, help='Fresh run-specific output directory; default is print-only')
    args = parser.parse_args(argv)
    report = summarize(args.diagnostics_dir)
    markdown = render_markdown(report)
    if args.output_dir is None:
        print(markdown)
        return
    if args.output_dir.exists():
        parser.error(f'Refusing to overwrite existing output directory: {args.output_dir}')
    if args.output_dir.resolve().is_relative_to(args.diagnostics_dir.resolve()):
        parser.error('Output directory cannot be nested within the source diagnostics directory')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (args.output_dir / 'summary.md').write_text(markdown, encoding='utf-8')
    print(f'PASS: saved {args.output_dir / "summary.json"} and {args.output_dir / "summary.md"}')
    print(f'Validation/train MSE = {report["generalisation_gap"]["validation_divided_by_train"]:.3f}x')
    for label in LABELS:
        m = report['forecast_change']['validation']['summary_by_label'][label]
        print(f'{label}: change_CCC={m["change_ccc"]:.7f}, within_window_SD_ratio={m["within_window_sd_ratio"]:.6f}')


if __name__ == '__main__':
    main()
