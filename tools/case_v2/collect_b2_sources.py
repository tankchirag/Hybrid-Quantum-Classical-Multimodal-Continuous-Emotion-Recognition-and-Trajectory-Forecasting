"""Read-only export of CASE-V2/B2 integration source for interface review.

Does not modify the repository, datasets or model weights. Uses stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ALLOWED_SUFFIXES = {'.py', '.yaml', '.yml', '.toml', '.json', '.md'}
EXCLUDED_SEGMENTS = {'.git', '.venv', '__pycache__', 'checkpoints', 'results', 'runs', 'outputs', 'wandb', 'mlruns', 'data', 'samples', 'sequences', 'cache', '.cache', 'archives'}
EXCLUDED_NAMES = {'.env', 'credentials.json', 'secrets.json', 'token.json', 'id_rsa', 'id_ed25519'}
MAX_SINGLE_BYTES = 500_000
MAX_TOTAL_BYTES = 6_000_000

# Focus on actual B2 assembly, existing V2 components, and their immediate dependencies.
ROOTS = [
    'models/encoders', 'models/wrappers', 'models/fusion',
    'models/transformers', 'models/temporal', 'models/heads', 'models/losses',
    'models/components', 'models',
    'training', 'configs',
    'datasets/adapters', 'datasets/wrappers', 'datasets/loaders',
    'datasets/sampling', 'datasets/pipelines', 'datasets/preprocessing',
    'datasets/manifests', 'datasets/splits',
    'tools/case_v2',
]

def candidate_paths(repo: Path):
    found = set()
    for spec in ROOTS:
        folder = repo / spec
        if not folder.is_dir():
            continue
        for f in folder.rglob('*'):
            if not f.is_file() or f.is_symlink() or f.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            rel = f.relative_to(repo)
            if any(part.lower() in EXCLUDED_SEGMENTS for part in rel.parts):
                continue
            if f.name.lower() in EXCLUDED_NAMES or 'secret' in f.name.lower() or 'credential' in f.name.lower():
                continue
            if 'omg' in f.name.lower() or 'recola' in f.name.lower():
                continue
            if f.stat().st_size <= MAX_SINGLE_BYTES:
                found.add(f)
    return sorted(found)

def safe_git(repo: Path, *args):
    try:
        result = subprocess.run(['git', *args], cwd=repo, capture_output=True, text=True, timeout=8)
        return result.stdout.strip() if result.returncode == 0 else '(unavailable)'
    except (OSError, subprocess.TimeoutExpired):
        return '(unavailable)'

def build(repo: Path, output: Path):
    repo = repo.resolve()
    if not (repo / 'models').is_dir() or not (repo / 'datasets').is_dir():
        raise ValueError(f'Run from thesis repo root; models/ or datasets/ missing: {repo}')
    if output.resolve().is_relative_to(repo):
        raise ValueError('Output ZIP must be outside the repository')
    paths = candidate_paths(repo)
    selected, skipped, total = [], [], 0
    for p in paths:
        sz = p.stat().st_size
        if total + sz > MAX_TOTAL_BYTES:
            skipped.append(p.relative_to(repo).as_posix())
            continue
        selected.append(p)
        total += sz
    metadata = {
        'purpose': 'Read-only CASE-V2/B2 source interface review; no data or model weights',
        'branch': safe_git(repo, 'branch', '--show-current'),
        'head': safe_git(repo, 'rev-parse', 'HEAD'),
        'git_status_short': safe_git(repo, 'status', '--short'),
        'included_files': len(selected),
        'included_bytes': total,
        'skipped_due_to_total_cap': skipped,
        'files': [
            {'path': p.relative_to(repo).as_posix(), 'size': p.stat().st_size,
             'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in selected
        ]
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=8) as z:
        for p in selected:
            z.write(p, 'repository/' + p.relative_to(repo).as_posix())
        z.writestr('review/inventory.json', json.dumps(metadata, indent=2))
        z.writestr('review/READ_ME_FIRST.txt',
                   'Source-only interface snapshot. No physiological data, model weights, or secrets intended. '\
                   'Review archive before sharing. All content under repository/ is READ ONLY copy.\n')
    return metadata

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path.cwd())
    ap.add_argument('--output', type=Path, default=Path(r'D:\Datasets\CASE_V2_B2_integration_source_review.zip'))
    a = ap.parse_args()
    metadata = build(a.repo, a.output)
    print('CREATED:', a.output)
    print('Git branch:', metadata['branch'])
    print('Source files:', metadata['included_files'])
    print('Original source bytes:', metadata['included_bytes'])
    if metadata['skipped_due_to_total_cap']:
        print('WARNING: some source files skipped due to size cap; see review/inventory.json')
    print('No repository or CASE dataset files modified.')
    print('Review and upload the ZIP for a precise guarded B2 integration patch.')

if __name__ == '__main__':
    main()
