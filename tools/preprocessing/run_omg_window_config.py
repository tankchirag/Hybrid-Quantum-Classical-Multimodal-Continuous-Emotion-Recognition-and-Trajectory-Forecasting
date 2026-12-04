"""Config-driven launcher for existing OMG native-VA *development pilot* builder.

Usage: python -m tools.preprocessing.run_omg_window_config --config configs/experiments/omg_native_va_dev_pilot.yaml
Does not modify the existing builder or encoders. Fails closed for unapproved policies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


POLICIES = {
    'stage': 'development_pilot',
    'source_split_policy': 'candidate_source_disjoint_development_only',
    'target_policy': 'retrospective_utterance_span_assignment_no_PCHIP',
    'input_policy': 'history_features_and_masks_only_no_VA_history_no_future_features',
}


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError('PyYAML is required: pip install pyyaml') from exc
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Config must be a YAML mapping')
    if type(config.get('schema_version')) is not int or config['schema_version'] != 1:
        raise ValueError('Unsupported schema_version')
    if not isinstance(config.get('experiment_id'), str) or not config['experiment_id'].strip():
        raise ValueError('experiment_id must be nonempty')
    for key, expected in POLICIES.items():
        if config.get(key) != expected:
            raise ValueError(f'Unsupported policy {key}: {config.get(key)!r}')
    inputs, windows, outputs = (config.get(key) for key in ('inputs', 'windows', 'outputs'))
    if not all(isinstance(item, dict) for item in (inputs, windows, outputs)):
        raise ValueError('inputs/windows/outputs must be YAML mappings')
    required_paths = ('cache_manifest', 'source_split_candidate', 'enriched_csv', 'eligibility_csv')
    if any(not isinstance(inputs.get(k), str) or not inputs[k].strip() for k in required_paths):
        raise ValueError('Missing input path')
    if not isinstance(outputs.get('directory'), str) or not outputs['directory'].strip():
        raise ValueError('Missing output directory')
    for name in ('T', 'H', 'K_input', 'stride_steps', 'min_valid_history_steps_per_modality'):
        if type(windows.get(name)) is not int:
            raise ValueError(f'{name} must be an integer')
    T, H = windows['T'], windows['H']
    if T < 1 or H < 1 or windows['stride_steps'] < 1:
        raise ValueError('T/H/stride must be positive')
    if windows['K_input'] != 0:
        raise ValueError('Ground-truth VA history inputs are prohibited in this builder')
    if not 1 <= windows['min_valid_history_steps_per_modality'] <= T:
        raise ValueError('Invalid per-modality history threshold')
    hz = windows.get('sampling_hz')
    if type(hz) not in (int, float) or not 0 < float(hz) < float('inf'):
        raise ValueError('sampling_hz must be positive and finite')
    return config


def execute(config_path: Path, *, repo_root: Path = Path('.'), dry_run: bool = False) -> dict:
    from tools.preprocessing.build_omg_native_va_windows import run

    config_path = config_path.resolve(strict=True)
    config = load_config(config_path)
    repo_root = repo_root.resolve(strict=True)

    def resolve_relative(s: str) -> Path:
        p = Path(s)
        if p.is_absolute():
            raise ValueError('Config paths must be relative to repository root')
        result = (repo_root / p).resolve()
        if not result.is_relative_to(repo_root):
            raise ValueError('Config path escapes repository root')
        return result

    inputs, w = config['inputs'], config['windows']
    source_paths = {name: resolve_relative(value) for name, value in inputs.items()}
    for name, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'{name} does not exist: {path}')
    out = resolve_relative(config['outputs']['directory'])
    if out.exists():
        raise FileExistsError(f'Output already exists; choose a fresh config output path: {out}')
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    provenance = {
        'experiment_id': config['experiment_id'],
        'configuration_sha256': config_sha256,
        'configuration_path': str(config_path),
        'effective_configuration': config,
    }
    if dry_run:
        return {'status': 'CONFIG_VALIDATED_NO_WINDOWS_WRITTEN', **provenance}
    result = run(
        source_paths['cache_manifest'], source_paths['source_split_candidate'],
        source_paths['enriched_csv'], source_paths['eligibility_csv'], out,
        T=w['T'], H=w['H'], hz=float(w['sampling_hz']),
        stride=w['stride_steps'], threshold=w['min_valid_history_steps_per_modality'],
    )
    # Keep a complete config snapshot with the generated artifact. Never mark pilot approved.
    provenance_file = out / 'effective_config.json'
    provenance_file.write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    report_path = out / 'summary.json'
    summary = json.loads(report_path.read_text(encoding='utf-8'))
    summary['experiment_id'] = config['experiment_id']
    summary['configuration_sha256'] = config_sha256
    summary['configuration_snapshot'] = provenance_file.name
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--repo-root', type=Path, default=Path('.'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    print(json.dumps(execute(args.config, repo_root=args.repo_root, dry_run=args.dry_run), indent=2))


if __name__ == '__main__':
    main()
