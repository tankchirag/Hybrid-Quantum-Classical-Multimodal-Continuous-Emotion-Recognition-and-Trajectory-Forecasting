#!/usr/bin/env python3
"""Audit and summarize completed CASE B2 five-fold grouped CV runs.

Read-only with respect to the trained runs, fold manifests, and checkpoints.
Saves deterministic CSV, JSON, and Markdown under an explicit output directory.
Run from the project root:
 python tools/diagnostics/summarize_case_b2_grouped_cv.py \
   --runs-root runs/case_b2_grouped_cv/20261126 \
   --fold-manifest runs/case_b2_cv_folds/20261126/fold_manifest.json \
   --output-dir runs/case_b2_grouped_cv_summary/20261126
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

TASKS = ('recognition', 'forecasting')
LABELS = ('valence', 'arousal')
METRICS = ('ccc', 'pcc', 'mse', 'rmse', 'mae', 'target_std', 'prediction_std')
ALL_SUBJECTS = set(range(1, 26))


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value, context):
    check(isinstance(value, (int, float)) and not isinstance(value, bool)
          and math.isfinite(value), f'Nonfinite/non-numeric {context}: {value!r}')
    return float(value)


def clean_config(config):
    """Ignore only deliberately fold-dependent path and experiment fields."""
    config = copy.deepcopy(config)
    check(isinstance(config, dict), 'Invalid configuration object')
    check('dataset' in config and 'root_dir' in config['dataset'], 'Missing dataset.root_dir')
    config['dataset']['root_dir'] = '<FOLD_ROOT>'
    return config


def write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def find_single_run(base: Path, fold: int):
    folder = base / f'fold_{fold:02d}'
    check(folder.is_dir(), f'Missing fold run directory: {folder}')
    valid = sorted(p for p in folder.iterdir() if p.is_dir() and (p / 'summary.json').is_file())
    check(len(valid) == 1, f'Expected exactly one completed run for fold {fold} in {folder}, found {len(valid)}. Use --run-fold-N explicit path if needed.')
    return valid[0]


def verify_run(fold, run, manifest, manifest_path, baseline_config):
    summary = load(run / 'summary.json')
    cfg = load(run / 'config_used.json')
    protocol = load(run / 'protocol.json')
    history = load(run / 'history_final.json')
    check(isinstance(history, list) and history, f'Empty history fold {fold}')
    check((run / 'best.pt').is_file(), f'No best checkpoint fold {fold}')
    check(int(summary['fold']) == fold, f'Summary fold mismatch {fold}')
    check(summary.get('test_set_accessed') is False, f'Test access not ruled out fold {fold}')
    check(protocol.get('test_set_accessed') is False, f'Protocol test access not ruled out fold {fold}')
    check(protocol.get('trainer_module') == 'training.train_case_b2_grouped_cv', f'Wrong trainer fold {fold}')
    check(protocol.get('baseline_trainer_module') == 'training.train_case_b2_fixed_mse_safe', f'Wrong baseline trainer fold {fold}')
    check(protocol.get('fold_info', {}).get('fold') == fold, f'Protocol fold mismatch {fold}')
    check(protocol['fold_info'].get('manifest_sha256') == digest(manifest_path), f'Fold manifest checksum mismatch fold {fold}')
    fold_rec = manifest['folds'][fold - 1]
    check(int(fold_rec['fold']) == fold, f'Fold manifest ordering mismatch {fold}')
    val = set(range((fold - 1) * 5 + 1, fold * 5 + 1))
    train = ALL_SUBJECTS - val
    for field, expected in [('validation_subject_ids', val), ('training_subject_ids', train)]:
        check(set(summary[field]) == expected, f'Summary {field} mismatch fold {fold}')
        check(set(protocol['fold_info'][field]) == expected, f'Protocol {field} mismatch fold {fold}')
        check(set(fold_rec[field]) == expected, f'Manifest {field} mismatch fold {fold}')
    check(int(protocol['fold_info']['train_file_count']) == 160, f'Train file count fold {fold}')
    check(int(protocol['fold_info']['validation_file_count']) == 40, f'Validation file count fold {fold}')
    check(Path(cfg['dataset']['root_dir']).resolve() == Path(fold_rec['dataset_root']).resolve(), f'Dataset root mismatch fold {fold}')
    check(cfg['loss']['method'] == 'mse_only', f'Unexpected loss fold {fold}')
    check(cfg['validation_selection'] == 'global_sum_of_channel_mse_all_windows', f'Unexpected selection fold {fold}')
    check(cfg['training']['max_train_batches'] is None and cfg['training']['max_val_batches'] is None, f'Limited batches fold {fold}')
    check(int(cfg['training']['epochs']) == 3, f'Unexpected number of epochs fold {fold}')
    check(int(cfg['training']['batch_size']) == 8, f'Unexpected batch size fold {fold}')
    check(math.isclose(float(cfg['optimizer']['lr']), 1e-4), f'Unexpected learning rate fold {fold}')
    check(math.isclose(float(cfg['training']['gradient_clip']), 0.5), f'Unexpected gradient clip fold {fold}')
    if baseline_config is not None:
        check(clean_config(cfg) == baseline_config, f'Configuration mismatch between folds: fold {fold}')
    check(len(history) == 3, f'Expected three full history epochs fold {fold}')
    best = min(history, key=lambda e: finite(e['val']['loss'], f'fold {fold} history validation loss'))
    check(int(best['epoch']) == int(summary['best_epoch']), f'Best epoch mismatch fold {fold}')
    check(math.isclose(finite(best['val']['loss'], f'fold {fold} best val'), float(summary['best_val_combined_mse']), rel_tol=1e-7, abs_tol=1e-8), f'Best MSE mismatch fold {fold}')
    check(int(summary['best_epoch']) in (1, 2, 3), f'Invalid best epoch fold {fold}')
    metrics = summary['best_val_metrics']
    sum_mse = 0.0
    for task in TASKS:
        for label in LABELS:
            m = metrics[task][label]
            for key in METRICS:
                if key == 'pcc' and m.get(key) is None:
                    continue
                finite(m[key], f'{fold}/{task}/{label}/{key}')
            expected_n = 7140 if task == 'recognition' else 142800
            check(int(m['n']) == expected_n, f'Unexpected metric sample count fold {fold}/{task}/{label}')
            check(math.isclose(float(m['rmse']) ** 2, float(m['mse']), rel_tol=1e-7, abs_tol=1e-8), f'RMSE/MSE inconsistency fold {fold}/{task}/{label}')
            check(math.isclose(float(best['val']['metrics'][task][label]['mse']), float(m['mse']), rel_tol=1e-7, abs_tol=1e-8), f'History mismatch fold {fold}/{task}/{label}')
            sum_mse += float(m['mse'])
    check(math.isclose(sum_mse, float(summary['best_val_combined_mse']), rel_tol=1e-7, abs_tol=1e-8), f'Combined MSE inconsistency fold {fold}')
    return summary, cfg, {'fold': fold, 'run_dir': str(run), 'summary_sha256': digest(run / 'summary.json'),
                           'config_sha256': digest(run / 'config_used.json'), 'protocol_sha256': digest(run / 'protocol.json'),
                           'best_checkpoint_sha256': digest(run / 'best.pt')}


def fmt(value):
    return '—' if value is None else f'{value:.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', type=Path, default=Path('runs/case_b2_grouped_cv/20261126'))
    parser.add_argument('--fold-manifest', type=Path, default=Path('runs/case_b2_cv_folds/20261126/fold_manifest.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('runs/case_b2_grouped_cv_summary/20261126'))
    for i in range(1, 6):
        parser.add_argument(f'--run-fold-{i}', type=Path, default=None, help=f'Explicit completed run directory for fold {i} (if multiple runs exist)')
    args = parser.parse_args()
    manifest_path = args.fold_manifest.resolve(strict=True)
    manifest = load(manifest_path)
    check(manifest.get('test_set_accessed') is False, 'Fold manifest does not attest untouched test')
    check(len(manifest['folds']) == 5, 'Expected five folds')
    fold_summaries, provenance, values = [], [], {}
    reference_config = None
    for fold in range(1, 6):
        explicit = getattr(args, f'run_fold_{fold}')
        run = (explicit if explicit is not None else find_single_run(args.runs_root, fold)).resolve(strict=True)
        summary, config, record = verify_run(fold, run, manifest, manifest_path, reference_config)
        if reference_config is None:
            reference_config = clean_config(config)
        fold_summaries.append(summary)
        provenance.append(record)
        print(f"PASS fold {fold}: validation subjects {summary['validation_subject_ids']}; best MSE {summary['best_val_combined_mse']:.6f}")

    rows = []
    for summary in fold_summaries:
        for task in TASKS:
            for label in LABELS:
                m = summary['best_val_metrics'][task][label]
                row = {'fold': summary['fold'], 'validation_subject_ids': ','.join(map(str, summary['validation_subject_ids'])),
                       'best_epoch': summary['best_epoch'], 'task': task, 'label': label,
                       'n': m['n'], **{key: m.get(key) for key in METRICS},
                       'combined_mse': summary['best_val_combined_mse']}
                rows.append(row)

    aggregate_rows = []
    for task in TASKS:
        for label in LABELS:
            mrows = [r for r in rows if r['task'] == task and r['label'] == label]
            for metric in METRICS:
                seq = [float(r[metric]) for r in mrows if r[metric] is not None]
                if len(seq) != 5:
                    continue
                aggregate_rows.append({'task': task, 'label': label, 'metric': metric,
                                       'fold_count': 5, 'mean': statistics.mean(seq),
                                       'sample_sd': statistics.stdev(seq), 'minimum': min(seq), 'maximum': max(seq)})

    combined = [float(s['best_val_combined_mse']) for s in fold_summaries]
    macro = {'mean': statistics.mean(combined), 'sample_sd': statistics.stdev(combined),
             'minimum': min(combined), 'maximum': max(combined)}
    metric_lookup = {(r['task'], r['label'], r['metric']): r for r in aggregate_rows}
    output = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'status': 'PASS',
              'experiment': 'CASE-B2 grouped development 5-fold CV',
              'selection': 'best epoch per fold by complete validation combined MSE',
              'fold_manifest': str(manifest_path), 'fold_manifest_sha256': digest(manifest_path),
              'fold_count': 5, 'development_subjects': list(range(1, 26)),
              'sealed_test_subjects_not_evaluated': list(range(26, 31)),
              'combined_mse': macro, 'folds': fold_summaries,
              'aggregate_metrics': aggregate_rows, 'provenance': provenance,
              'caveats': ['Fold-level metrics are not participant-level confidence intervals.',
                          'CCC here pools all overlapping windows, and forecast CCC pools all horizon steps.',
                          'Pooled forecast CCC does not demonstrate within-horizon trajectory-change accuracy.',
                          'Best epochs were selected using the same validation subjects being reported.',
                          'Fold validation population and label distributions differ; no causal inference.',
                          'Final sealed test set was not loaded or evaluated.']}

    lines = ['# CASE-B2 — Five-fold participant-grouped cross-validation', '',
             '## Protocol', '',
             '- Development subjects: 1–25; five disjoint validation groups, five subjects each.',
             '- Twenty training subjects and five validation subjects per fold; 160/40 video recordings.',
             '- Three full epochs per fold, batch size 8, learning rate 0.0001, gradient clipping 0.5.',
             '- Same fixed no-ground-truth-history B2 architecture and combined-MSE checkpoint selection.',
             '- Final test subjects 26–30 were not evaluated.',
             '- All five configurations and run manifests passed cross-fold consistency checks.', '',
             '## Combined validation MSE', '',
             '| Fold | Validation subjects | Best epoch | Combined MSE |',
             '|---:|---|---:|---:|']
    for s in fold_summaries:
        lines.append(f"| {s['fold']} | {','.join(map(str,s['validation_subject_ids']))} | {s['best_epoch']} | {s['best_val_combined_mse']:.6f} |")
    lines.extend(['', f"**Unweighted fold mean ± sample SD: {macro['mean']:.6f} ± {macro['sample_sd']:.6f}**.",
                  f"Range: {macro['minimum']:.6f} to {macro['maximum']:.6f}.", '',
                  '## Recognition and forecasting metrics', '',
                  '| Task | Label | CCC mean ± SD | MSE mean ± SD | RMSE mean ± SD |',
                  '|---|---|---:|---:|---:|'])
    for task in TASKS:
        for label in LABELS:
            c, m, r = (metric_lookup[(task, label, key)] for key in ('ccc', 'mse', 'rmse'))
            lines.append(f"| {task} | {label} | {c['mean']:.4f} ± {c['sample_sd']:.4f} | {m['mean']:.4f} ± {m['sample_sd']:.4f} | {r['mean']:.4f} ± {r['sample_sd']:.4f} |")
    lines.extend(['', '## Interpretation and limitations', '',
                  'The validation error varies materially between participant groups, consistent with heterogeneous unseen-participant generalization. This experiment alone cannot determine whether physiological domain shift, label heterogeneity, nuisance stimulus effects, model memorization, or another mechanism is responsible.', '',
                  'Metrics are aggregated **across folds**, not treated as independent measurements from thousands of overlapping windows. The displayed SD is the sample SD across just five folds; it is not a confidence interval. Averaged CCC is not equal to pooled out-of-fold CCC.', '',
                  'The selected checkpoint for each fold was chosen by that fold’s own validation MSE. Reported best-fold performance is consequently model-selection-conditioned; no held-out subject was used for final testing.', '',
                  'Forecasting CCC pools repeated overlapping window/horizon observations. It does **not** measure whether predicted emotion changes across the horizon match ground truth. A separate horizon-delta and recognition-hold comparison is required before asserting trajectory forecasting skill.', '',
                  'All five folds use the same eight stimulus videos. This is **unseen-participant** CV, not unseen-stimulus generalization.', '',
                  '## Reproducibility', '',
                  f"Fold manifest SHA-256: `{output['fold_manifest_sha256']}`", '',
                  '| Fold | Run directory | Summary SHA-256 |', '|---:|---|---|'])
    for p in provenance:
        lines.append(f"| {p['fold']} | `{p['run_dir']}` | `{p['summary_sha256']}` |")
    lines.extend(['', 'All five runs include verified `config_used.json`, `protocol.json`, `history_final.json`, `summary.json`, and `best.pt`.', '',
                  '## Next experiment', '',
                  'Evaluate **within-horizon changes and recognition-hold baselines** across all five validation folds, using each fold’s saved checkpoint and keeping the sealed test set untouched.', ''])
    outdir = args.output_dir.resolve()
    check(outdir != args.runs_root.resolve() and not any(outdir == p.parent or outdir == p for p in [Path(x['run_dir']).resolve() for x in provenance]), 'Output directory must not be a model run directory')
    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(outdir / 'fold_metrics.csv', rows, ('fold', 'validation_subject_ids', 'best_epoch', 'task', 'label', 'n', *METRICS, 'combined_mse'))
    write_csv(outdir / 'aggregate_metrics.csv', aggregate_rows, ('task', 'label', 'metric', 'fold_count', 'mean', 'sample_sd', 'minimum', 'maximum'))
    (outdir / 'cross_validation_summary.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    (outdir / 'cross_validation_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"PASS: 5/5 folds, mean combined MSE={macro['mean']:.6f}, sample SD={macro['sample_sd']:.6f}")
    for f in ('fold_metrics.csv', 'aggregate_metrics.csv', 'cross_validation_summary.json', 'cross_validation_report.md'):
        print('Saved:', outdir / f)
    print('Original runs and sealed test split were not modified or evaluated.')


if __name__ == '__main__':
    main()
