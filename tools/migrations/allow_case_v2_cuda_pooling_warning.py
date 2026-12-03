"""Guarded, auditable PyTorch 2.1 CUDA determinism workaround for CASE-V2 B2.

Default --check-only is read-only. --apply requires the exact source SHA-256
of the previously delivered Fold-1 runner and preserves a byte-for-byte backup.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

TARGET = Path('training/train_case_v2_b2_fold1.py')
EXPECTED_SHA256 = '60815e083d289a20cc3b9ae76a036afd36db6a4c08f460db19ca7684a2d947e1'
OLD = '    set_seed(seed=ns.runtime.seed, deterministic=ns.runtime.deterministic)\n'
NEW = '''    set_seed(seed=ns.runtime.seed, deterministic=ns.runtime.deterministic)
    # PyTorch 2.1 CUDA adaptive_avg_pool2d backward is not deterministic.
    # Keep deterministic checks on, but warn instead of raising for unsupported ops.
    # This is not a guarantee of bitwise-identical reproducibility.
    if args.device == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
        cfg['runtime']['cuda_determinism_policy'] = 'warn_only_unsupported_ops'
    else:
        cfg['runtime']['cuda_determinism_policy'] = 'not_applicable_cpu'
'''


def audit(text: str, digest: str) -> None:
    if digest != EXPECTED_SHA256:
        if NEW in text:
            raise RuntimeError('Already patched or changed: inspect the runner; refusing to reapply.')
        raise RuntimeError('Runner differs from the previously delivered revision. No changes made. SHA256: ' + digest)
    if text.count(OLD) != 1:
        raise RuntimeError('Expected set_seed call not found exactly once; refusing to patch.')
    if "provenance.update({'config':cfg" not in text:
        raise RuntimeError('Config provenance assignment changed; refusing to patch.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check-only', action='store_true')
    g.add_argument('--apply', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / TARGET
    if not path.is_file():
        raise FileNotFoundError(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    text = data.decode('utf-8')
    audit(text, digest)
    print('PASS: expected Fold-1 runner revision; guarded edit available')
    if args.check_only:
        print('CHECK-ONLY: no files changed')
        return
    backup = path.with_suffix('.py.bak')
    if backup.exists():
        raise RuntimeError(f'Backup already exists; refusing to overwrite: {backup}')
    updated = text.replace(OLD, NEW, 1)
    # Preserve original EOL convention and encoding, if applicable.
    if b'\r\n' in data:
        updated = updated.replace('\n', '\r\n')
    backup.write_bytes(data)
    try:
        path.write_bytes(updated.encode('utf-8'))
    except BaseException:
        path.write_bytes(data)
        raise
    print('PATCHED:', path)
    print('BACKUP:', backup)
    print('Policy: strict determinism requested; unsupported CUDA operations warn rather than abort.')


if __name__ == '__main__':
    main()
