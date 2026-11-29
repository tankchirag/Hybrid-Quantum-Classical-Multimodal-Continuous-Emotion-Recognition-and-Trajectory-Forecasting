# #!/usr/bin/env python3
# """Read-only paired B2 baseline vs delta-loss pilot on development fold 5.

# Reuse the existing held-out CASE evaluator for exactly the same windows, subject
# IDs, input-matched recognition hold and within-horizon change definitions.
# No training and no access to sealed participants 26--30.
# """
# from __future__ import annotations

# import argparse
# import csv
# import hashlib
# import json
# import math
# import sys
# from datetime import datetime, timezone
# from pathlib import Path

# ROOT = Path(__file__).resolve().parents[2]
# if str(ROOT) not in sys.path:
#     sys.path.insert(0, str(ROOT))
# LABELS = ('valence', 'arousal')
# TASKS = ('recognition', 'forecasting')


# def require(condition, message):
#     if not condition:
#         raise RuntimeError(message)


# def read_json(path):
#     return json.loads(path.read_text(encoding='utf-8'))


# def sha(path):
#     return hashlib.sha256(path.read_bytes()).hexdigest()


# def resolve_run(path):
#     path = path.resolve(strict=True)
#     for name in ('config_used.json', 'protocol.json', 'summary.json', 'best.pt'):
#         require((path / name).is_file(), f'Missing {name} in {path}')
#     return path


# def evaluate(name, run, device, batch_size, fold_manifest, digest):
#     import torch
#     from training.base_training_script import to_namespace
#     from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
#     from tools.diagnostics.evaluate_case_b2_subject_generalization import process_split

#     config = read_json(run / 'config_used.json')
#     protocol = read_json(run / 'protocol.json')
#     summary = read_json(run / 'summary.json')
#     expected_val = set(range(21, 26))
#     expected_train = set(range(1, 21))
#     require(summary['fold'] == 5, f'{name}: summary is not fold 5')
#     require(set(summary['validation_subject_ids']) == expected_val and
#             set(summary['training_subject_ids']) == expected_train,
#             f'{name}: participant assignments invalid')
#     info = protocol['fold_info']
#     require(info['fold'] == 5 and info['manifest_sha256'] == digest,
#             f'{name}: wrong fold manifest')
#     require(set(info['validation_subject_ids']) == expected_val and
#             set(info['training_subject_ids']) == expected_train,
#             f'{name}: protocol participant split invalid')
#     require(set(fold_manifest['folds'][4]['validation_subject_ids']) == expected_val,
#             'Fold manifest validation subjects mismatch')
#     require(summary.get('test_set_accessed') is False and
#             protocol.get('test_set_accessed') is False,
#             f'{name}: test isolation not asserted')
#     root = Path(config['dataset']['root_dir']).resolve(strict=True)
#     require(root == Path(fold_manifest['folds'][4]['dataset_root']).resolve(strict=True),
#             f'{name}: dataset location differs from fold manifest')
#     validation_csv = root / 'manifests' / 'validation_manifest.csv'
#     require(sha(validation_csv) == info['validation_manifest_sha256'],
#             f'{name}: validation manifest checksum mismatch')
#     require(config['training']['max_val_batches'] is None and
#             config['training']['max_train_batches'] is None,
#             f'{name}: incomplete training settings')
#     require(config['validation_selection'] == ('global_sum_of_channel_mse_all_windows' if name == 'baseline' else 'global_sum_of_channel_mse_all_windows_UNCHANGED'),
#             f'{name}: checkpoint selection objective differs')
#     if name == 'baseline':
#         require(config['loss']['method'] == 'mse_only', 'Baseline is not MSE-only')
#     else:
#         require(config['loss']['method'] == 'mse_plus_future_delta_relative_to_step1',
#                 'Pilot is not future-delta training')
#         require(math.isclose(float(config['loss']['delta_weight']), 10.0),
#                 'Unexpected pilot delta weight')
#         require(math.isclose(float(protocol['delta_weight']), 10.0),
#                 'Pilot provenance delta weight mismatch')

#     checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
#     require(int(checkpoint['epoch']) == int(summary['best_epoch']),
#             f'{name}: checkpoint epoch differs from selected epoch')
#     model = FixedNoHistoryB2(to_namespace(config))
#     require(model.history_enabled is False, f'{name}: target-label history enabled')
#     model.load_state_dict(checkpoint['model_state_dict'], strict=True)
#     model.to(device).eval()
#     print(f'EVALUATING {name}: selected epoch {summary["best_epoch"]}, subjects 21--25', flush=True)
#     result = process_split(model, device, to_namespace(config), 'val', batch_size, max_batches=0)
#     require(result['partial'] is False and result['windows'] == 7140 and
#             set(result['subjects']) == expected_val,
#             f'{name}: incomplete or incorrect validation')
#     for task in TASKS:
#         for label in LABELS:
#             actual = result['global'][task][label]['mse']
#             expected = summary['best_val_metrics'][task][label]['mse']
#             require(math.isclose(actual, expected, rel_tol=3e-5, abs_tol=3e-6),
#                     f'{name}: {task}/{label} MSE mismatch {actual} != {expected}')
#     require(math.isclose(result['checkpoint_objective_mse'],
#                          summary['best_val_combined_mse'], rel_tol=3e-5, abs_tol=3e-6),
#             f'{name}: checkpoint objective mismatch')
#     provenance = {'run': str(run), 'checkpoint_sha256': sha(run / 'best.pt'),
#                   'summary_sha256': sha(run / 'summary.json'),
#                   'selected_epoch': int(summary['best_epoch']),
#                   'combined_val_mse': result['checkpoint_objective_mse'],
#                   'loss_method': config['loss']['method']}
#     print(f'PASS {name}: combined MSE={result["checkpoint_objective_mse"]:.6f}', flush=True)
#     del model, checkpoint
#     if device.type == 'cuda':
#         torch.cuda.empty_cache()
#     return result, provenance, config


# def compare_metrics(baseline, pilot):
#     rows = []
#     for label in LABELS:
#         for name, result in [('baseline', baseline), ('pilot', pilot)]:
#             f = result['global']['forecasting'][label]
#             h = result['global']['recognition_hold'][label]
#             c = result['forecast_change_from_first_horizon'][label]
#             rows.append({
#                 'model': name, 'label': label,
#                 'forecast_ccc': f['ccc'], 'forecast_mse': f['mse'],
#                 'hold_ccc': h['ccc'], 'hold_mse': h['mse'],
#                 'forecast_minus_hold_mse': f['mse'] - h['mse'],
#                 'change_ccc': c['ccc'], 'change_rmse': c['rmse'],
#                 'true_delta_std': c['target_std'],
#                 'pred_delta_std': c['prediction_std'],
#                 'delta_std_ratio': c['prediction_std'] / c['target_std'],
#             })
#     return rows


# def write_csv(path, rows):
#     with path.open('x', encoding='utf-8', newline='') as f:
#         writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#         writer.writeheader()
#         writer.writerows(rows)


# def main():
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument('--baseline-run', type=Path, default=Path(
#         'runs/case_b2_grouped_cv/20261126/fold_05/20261126_223209_644903'))
#     parser.add_argument('--pilot-run', type=Path, default=Path(
#         'runs/case_b2_delta_pilot/20261127/fold_05/20261127_133910_288369'))
#     parser.add_argument('--fold-manifest', type=Path, default=Path(
#         'runs/case_b2_cv_folds/20261126/fold_manifest.json'))
#     parser.add_argument('--output-dir', type=Path, default=Path(
#         'runs/case_b2_delta_pilot_trajectory/20261127'))
#     parser.add_argument('--batch-size', type=int, default=8)
#     parser.add_argument('--device', choices=('cuda', 'cpu', 'auto'), default='cuda')
#     args = parser.parse_args()
#     require(args.batch_size > 0, 'Batch size must be positive')
#     require(not args.output_dir.exists(), f'Refusing to overwrite: {args.output_dir}')
#     import torch
#     device_name = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
#     require(device_name != 'cuda' or torch.cuda.is_available(), 'CUDA not available')
#     device = torch.device(device_name)
#     fold_manifest_path = args.fold_manifest.resolve(strict=True)
#     manifest = read_json(fold_manifest_path)
#     require(len(manifest['folds']) == 5 and manifest.get('test_set_accessed') is False,
#             'Expected five development-only folds')
#     digest = sha(fold_manifest_path)
#     baseline_run = resolve_run(args.baseline_run)
#     pilot_run = resolve_run(args.pilot_run)
#     baseline, prov_b, cfg_b = evaluate('baseline', baseline_run, device, args.batch_size, manifest, digest)
#     pilot, prov_p, cfg_p = evaluate('pilot', pilot_run, device, args.batch_size, manifest, digest)
#     # Compare all core experimental settings. Only experiment identifiers and the
#     # loss definition may differ; any additional difference must be investigated.
#     for section in ('dataset', 'model', 'training', 'optimizer', 'scheduler', 'runtime'):
#         if section in cfg_b or section in cfg_p:
#             require(cfg_b.get(section) == cfg_p.get(section),
#                     f'Unexpected {section} configuration difference between baseline and pilot')
#     rows = compare_metrics(baseline, pilot)
#     summary = {'generated_utc': datetime.now(timezone.utc).isoformat(),
#                'fold': 5, 'validation_subjects': list(range(21, 26)),
#                'fold_manifest_sha256': digest,
#                'baseline': prov_b, 'pilot': prov_p,
#                'results': rows, 'test_set_accessed': False,
#                'limitations': [
#                    'Single exploratory development fold; validation used for checkpoint selection.',
#                    'Overlapping windows are correlated, and per-window observations are not independent.',
#                    'Improved change variability alone does not imply predictive change accuracy.',
#                    'All five CV folds are required for any claim of robust improvement.'
#                ]}
#     lines = ['# CASE-B2: Fold-5 delta-loss pilot versus MSE-only baseline', '',
#              '## Experimental control', '',
#              'Same 20 training participants (1–20), same validation participants (21–25), '
#              'same model architecture and original combined-MSE checkpoint selection. '
#              'The pilot adds within-horizon change loss with weight 10. '
#              'Both saved checkpoints have been independently reevaluated on all 7,140 validation windows.', '',
#              '| Target | Model | Forecast MSE | Hold MSE | Forecast − hold | Change CCC | Change SD ratio |',
#              '|---|---|---:|---:|---:|---:|---:|']
#     for row in rows:
#         lines.append(f"| {row['label']} | {row['model']} | {row['forecast_mse']:.6f} | "
#                      f"{row['hold_mse']:.6f} | {row['forecast_minus_hold_mse']:+.6f} | "
#                      f"{row['change_ccc']:.5f} | {row['delta_std_ratio']:.4f} |")
#     lines += ['', '## Pilot minus baseline', '',
#               '| Target | Forecast MSE change | Change CCC change | Change SD ratio change |',
#               '|---|---:|---:|---:|']
#     for label in LABELS:
#         b = next(r for r in rows if r['model'] == 'baseline' and r['label'] == label)
#         p = next(r for r in rows if r['model'] == 'pilot' and r['label'] == label)
#         lines.append(f"| {label} | {p['forecast_mse'] - b['forecast_mse']:+.6f} | "
#                      f"{p['change_ccc'] - b['change_ccc']:+.5f} | "
#                      f"{p['delta_std_ratio'] - b['delta_std_ratio']:+.4f} |")
#     lines += ['', f"Combined validation MSE: baseline **{prov_b['combined_val_mse']:.6f}**, "
#               f"pilot **{prov_p['combined_val_mse']:.6f}**. The change-loss term is not part of this selection metric.",
#               '', '## Interpretation safeguards', '',
#               'A positive change CCC improvement together with a higher change SD ratio is encouraging '
#               'only if forecasting errors and recognition-hold comparisons remain acceptable. '
#               'This experiment can support or reject the *single-fold hypothesis*, but cannot establish '
#               'cross-participant robustness or a causal root cause from one seed.', '',
#               'The recognition-hold comparator uses each model’s own current recognition output; '
#               'therefore its MSE may differ between the baseline and pilot. '
#               'For a direct forecast comparison, use the forecast MSE and change metrics on the identical validation windows.', '',
#               'Test participants 26–30 were not loaded.']
#     out = args.output_dir
#     out.mkdir(parents=True, exist_ok=False)
#     (out / 'delta_pilot_trajectory_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
#     write_csv(out / 'delta_pilot_trajectory_comparison.csv', rows)
#     (out / 'delta_pilot_trajectory_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
#     print('PASS: pilot and baseline independently verified on identical held-out participants', flush=True)
#     for label in LABELS:
#         b = next(r for r in rows if r['model']=='baseline' and r['label']==label)
#         p = next(r for r in rows if r['model']=='pilot' and r['label']==label)
#         print(f'{label}: delta-CCC {b["change_ccc"]:.5f} -> {p["change_ccc"]:.5f}; '
#               f'delta SD ratio {b["delta_std_ratio"]:.4f} -> {p["delta_std_ratio"]:.4f}; '
#               f'forecast MSE {b["forecast_mse"]:.6f} -> {p["forecast_mse"]:.6f}', flush=True)
#     print('Saved:', out / 'delta_pilot_trajectory_report.md', flush=True)
#     print('Saved:', out / 'delta_pilot_trajectory_summary.json', flush=True)
#     print('Saved:', out / 'delta_pilot_trajectory_comparison.csv', flush=True)

# if __name__ == '__main__':
#     main()


#!/usr/bin/env python3
"""Read-only paired B2 baseline vs delta-loss pilot on a selected development fold.

Reuse the existing held-out CASE evaluator for exactly the same windows, subject
IDs, input-matched recognition hold and within-horizon change definitions.
No training and no access to sealed participants 26--30.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LABELS = ('valence', 'arousal')
TASKS = ('recognition', 'forecasting')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_run(path):
    path = path.resolve(strict=True)
    for name in ('config_used.json', 'protocol.json', 'summary.json', 'best.pt'):
        require((path / name).is_file(), f'Missing {name} in {path}')
    return path


def evaluate(name, run, device, batch_size, fold_manifest, digest, fold):
    import torch
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
    from tools.diagnostics.evaluate_case_b2_subject_generalization import process_split

    config = read_json(run / 'config_used.json')
    protocol = read_json(run / 'protocol.json')
    summary = read_json(run / 'summary.json')
    require(1 <= fold <= 5, 'Fold must be between 1 and 5')
    expected_val = set(range((fold - 1) * 5 + 1, fold * 5 + 1))
    expected_train = set(range(1, 26)) - expected_val
    require(summary['fold'] == fold, f'{name}: summary is not fold {fold}')
    require(set(summary['validation_subject_ids']) == expected_val and
            set(summary['training_subject_ids']) == expected_train,
            f'{name}: participant assignments invalid')
    info = protocol['fold_info']
    require(info['fold'] == fold and info['manifest_sha256'] == digest,
            f'{name}: wrong fold manifest')
    require(set(info['validation_subject_ids']) == expected_val and
            set(info['training_subject_ids']) == expected_train,
            f'{name}: protocol participant split invalid')
    require(set(fold_manifest['folds'][fold - 1]['validation_subject_ids']) == expected_val,
            'Fold manifest validation subjects mismatch')
    require(summary.get('test_set_accessed') is False and
            protocol.get('test_set_accessed') is False,
            f'{name}: test isolation not asserted')
    root = Path(config['dataset']['root_dir']).resolve(strict=True)
    require(root == Path(fold_manifest['folds'][fold - 1]['dataset_root']).resolve(strict=True),
            f'{name}: dataset location differs from fold manifest')
    validation_csv = root / 'manifests' / 'validation_manifest.csv'
    require(sha(validation_csv) == info['validation_manifest_sha256'],
            f'{name}: validation manifest checksum mismatch')
    require(config['training']['max_val_batches'] is None and
            config['training']['max_train_batches'] is None,
            f'{name}: incomplete training settings')
    expected_selection = ('global_sum_of_channel_mse_all_windows' if name == 'baseline'
                          else 'global_sum_of_channel_mse_all_windows_UNCHANGED')
    require(config['validation_selection'] == expected_selection,
            f'{name}: checkpoint selection objective differs')
    if name == 'baseline':
        require(config['loss']['method'] == 'mse_only', 'Baseline is not MSE-only')
    else:
        require(config['loss']['method'] == 'mse_plus_future_delta_relative_to_step1',
                'Pilot is not future-delta training')
        require(math.isclose(float(config['loss']['delta_weight']), 10.0),
                'Unexpected pilot delta weight')
        require(math.isclose(float(protocol['delta_weight']), 10.0),
                'Pilot provenance delta weight mismatch')

    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    require(int(checkpoint['epoch']) == int(summary['best_epoch']),
            f'{name}: checkpoint epoch differs from selected epoch')
    model = FixedNoHistoryB2(to_namespace(config))
    require(model.history_enabled is False, f'{name}: target-label history enabled')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    print(f'EVALUATING {name}: fold {fold}, selected epoch {summary["best_epoch"]}, subjects {sorted(expected_val)}', flush=True)
    result = process_split(model, device, to_namespace(config), 'val', batch_size, max_batches=0)
    require(result['partial'] is False and result['windows'] == 7140 and
            set(result['subjects']) == expected_val,
            f'{name}: incomplete or incorrect validation')
    for task in TASKS:
        for label in LABELS:
            actual = result['global'][task][label]['mse']
            expected = summary['best_val_metrics'][task][label]['mse']
            require(math.isclose(actual, expected, rel_tol=3e-5, abs_tol=3e-6),
                    f'{name}: {task}/{label} MSE mismatch {actual} != {expected}')
    require(math.isclose(result['checkpoint_objective_mse'],
                         summary['best_val_combined_mse'], rel_tol=3e-5, abs_tol=3e-6),
            f'{name}: checkpoint objective mismatch')
    provenance = {'run': str(run), 'checkpoint_sha256': sha(run / 'best.pt'),
                  'summary_sha256': sha(run / 'summary.json'),
                  'selected_epoch': int(summary['best_epoch']),
                  'combined_val_mse': result['checkpoint_objective_mse'],
                  'loss_method': config['loss']['method']}
    print(f'PASS {name}: combined MSE={result["checkpoint_objective_mse"]:.6f}', flush=True)
    del model, checkpoint
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result, provenance, config


def compare_metrics(baseline, pilot):
    rows = []
    for label in LABELS:
        for name, result in [('baseline', baseline), ('pilot', pilot)]:
            f = result['global']['forecasting'][label]
            h = result['global']['recognition_hold'][label]
            c = result['forecast_change_from_first_horizon'][label]
            rows.append({
                'model': name, 'label': label,
                'forecast_ccc': f['ccc'], 'forecast_mse': f['mse'],
                'hold_ccc': h['ccc'], 'hold_mse': h['mse'],
                'forecast_minus_hold_mse': f['mse'] - h['mse'],
                'change_ccc': c['ccc'], 'change_rmse': c['rmse'],
                'true_delta_std': c['target_std'],
                'pred_delta_std': c['prediction_std'],
                'delta_std_ratio': c['prediction_std'] / c['target_std'],
            })
    return rows


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=4)
    parser.add_argument('--baseline-run', type=Path, default=None)
    parser.add_argument('--pilot-run', type=Path, default=None)
    parser.add_argument('--fold-manifest', type=Path, default=Path(
        'runs/case_b2_cv_folds/20261126/fold_manifest.json'))
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', choices=('cuda', 'cpu', 'auto'), default='cuda')
    args = parser.parse_args()
    require(args.batch_size > 0, 'Batch size must be positive')
    if args.output_dir is None:
        args.output_dir = Path(f'runs/case_b2_delta_pilot_trajectory/20261127/fold_{args.fold:02d}')
    require(not args.output_dir.exists(), f'Refusing to overwrite: {args.output_dir}')
    import torch
    device_name = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    require(device_name != 'cuda' or torch.cuda.is_available(), 'CUDA not available')
    device = torch.device(device_name)
    fold_manifest_path = args.fold_manifest.resolve(strict=True)
    manifest = read_json(fold_manifest_path)
    require(len(manifest['folds']) == 5 and manifest.get('test_set_accessed') is False,
            'Expected five development-only folds')
    digest = sha(fold_manifest_path)
    require(args.baseline_run is not None and args.pilot_run is not None,
            'Provide explicit --baseline-run and --pilot-run checkpoint directories')
    baseline_run = resolve_run(args.baseline_run)
    pilot_run = resolve_run(args.pilot_run)
    baseline, prov_b, cfg_b = evaluate('baseline', baseline_run, device, args.batch_size, manifest, digest, args.fold)
    pilot, prov_p, cfg_p = evaluate('pilot', pilot_run, device, args.batch_size, manifest, digest, args.fold)
    # Compare all core experimental settings. Only experiment identifiers and the
    # loss definition may differ; any additional difference must be investigated.
    for section in ('dataset', 'model', 'training', 'optimizer', 'scheduler', 'runtime'):
        if section in cfg_b or section in cfg_p:
            require(cfg_b.get(section) == cfg_p.get(section),
                    f'Unexpected {section} configuration difference between baseline and pilot')
    rows = compare_metrics(baseline, pilot)
    summary = {'generated_utc': datetime.now(timezone.utc).isoformat(),
               'fold': args.fold, 'validation_subjects': list(range((args.fold - 1) * 5 + 1, args.fold * 5 + 1)),
               'fold_manifest_sha256': digest,
               'baseline': prov_b, 'pilot': prov_p,
               'results': rows, 'test_set_accessed': False,
               'limitations': [
                   'Single exploratory development fold; validation used for checkpoint selection.',
                   'Overlapping windows are correlated, and per-window observations are not independent.',
                   'Improved change variability alone does not imply predictive change accuracy.',
                   'All five CV folds are required for any claim of robust improvement.'
               ]}
    lines = [f'# CASE-B2: Fold-{args.fold} delta-loss pilot versus MSE-only baseline', '',
             '## Experimental control', '',
             f'Same 20 training participants ({sorted(set(range(1, 26)) - set(range((args.fold - 1) * 5 + 1, args.fold * 5 + 1)))}), same validation participants ({list(range((args.fold - 1) * 5 + 1, args.fold * 5 + 1))}), '
             'same model architecture and original combined-MSE checkpoint selection. '
             'The pilot adds within-horizon change loss with weight 10. '
             'Both saved checkpoints have been independently reevaluated on all 7,140 validation windows.', '',
             '| Target | Model | Forecast MSE | Hold MSE | Forecast − hold | Change CCC | Change SD ratio |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['label']} | {row['model']} | {row['forecast_mse']:.6f} | "
                     f"{row['hold_mse']:.6f} | {row['forecast_minus_hold_mse']:+.6f} | "
                     f"{row['change_ccc']:.5f} | {row['delta_std_ratio']:.4f} |")
    lines += ['', '## Pilot minus baseline', '',
              '| Target | Forecast MSE change | Change CCC change | Change SD ratio change |',
              '|---|---:|---:|---:|']
    for label in LABELS:
        b = next(r for r in rows if r['model'] == 'baseline' and r['label'] == label)
        p = next(r for r in rows if r['model'] == 'pilot' and r['label'] == label)
        lines.append(f"| {label} | {p['forecast_mse'] - b['forecast_mse']:+.6f} | "
                     f"{p['change_ccc'] - b['change_ccc']:+.5f} | "
                     f"{p['delta_std_ratio'] - b['delta_std_ratio']:+.4f} |")
    lines += ['', f"Combined validation MSE: baseline **{prov_b['combined_val_mse']:.6f}**, "
              f"pilot **{prov_p['combined_val_mse']:.6f}**. The change-loss term is not part of this selection metric.",
              '', '## Interpretation safeguards', '',
              'A positive change CCC improvement together with a higher change SD ratio is encouraging '
              'only if forecasting errors and recognition-hold comparisons remain acceptable. '
              'This experiment can support or reject the *single-fold hypothesis*, but cannot establish '
              'cross-participant robustness or a causal root cause from one seed.', '',
              'The recognition-hold comparator uses each model’s own current recognition output; '
              'therefore its MSE may differ between the baseline and pilot. '
              'For a direct forecast comparison, use the forecast MSE and change metrics on the identical validation windows.', '',
              'Test participants 26–30 were not loaded.']
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / 'delta_pilot_trajectory_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    write_csv(out / 'delta_pilot_trajectory_comparison.csv', rows)
    (out / 'delta_pilot_trajectory_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('PASS: pilot and baseline independently verified on identical held-out participants', flush=True)
    for label in LABELS:
        b = next(r for r in rows if r['model']=='baseline' and r['label']==label)
        p = next(r for r in rows if r['model']=='pilot' and r['label']==label)
        print(f'{label}: delta-CCC {b["change_ccc"]:.5f} -> {p["change_ccc"]:.5f}; '
              f'delta SD ratio {b["delta_std_ratio"]:.4f} -> {p["delta_std_ratio"]:.4f}; '
              f'forecast MSE {b["forecast_mse"]:.6f} -> {p["forecast_mse"]:.6f}', flush=True)
    print('Saved:', out / 'delta_pilot_trajectory_report.md', flush=True)
    print('Saved:', out / 'delta_pilot_trajectory_summary.json', flush=True)
    print('Saved:', out / 'delta_pilot_trajectory_comparison.csv', flush=True)

if __name__ == '__main__':
    main()
