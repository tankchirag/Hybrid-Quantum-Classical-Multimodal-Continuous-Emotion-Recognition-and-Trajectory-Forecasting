"""Guarded relocation of three already-used CASE-V2 scripts from repo root.

This migration MOVES rather than copies the existing scripts, leaving a tidy
repository. It will not touch CASE-V1 data or V2 processed data. Only accepts
SHA256 checksums of the previously issued scripts and refuses destinations
that exist. Supports --check-only to preview changes.

Run from the CASE-V2 repository root:
  python -m tools.migrations.organize_case_v2 --check-only
  python -m tools.migrations.organize_case_v2
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = {
    'case_v2_build.py': (
        'tools/case_v2/build.py',
        '644fe9c40f7d5a7eaf7e51d4ac14476ae843286febf1107fded267a9a6d8868a',
        'REPO = Path(__file__).resolve().parent',
        'REPO = Path(__file__).resolve().parents[2]',
    ),
    'CASE_V2_pilot_sub1_vid1.py': (
        'tools/case_v2/archive/CASE_V2_pilot_sub1_vid1.py',
        'e0eb26d806bfc3db3cac39209b68f31ca428c2b260ecd2b5834f1dddbc417264',
        'REPO = Path(__file__).resolve().parent',
        'REPO = Path(__file__).resolve().parents[3]',
    ),
    'CASE_V2_pilot_sub1_vid1_causal.py': (
        'tools/case_v2/archive/CASE_V2_pilot_sub1_vid1_causal.py',
        'c5ec28f97097aaca690c534cacc6a2689767aa6128febbd3dbe0dc081768f25d',
        'REPO = Path(__file__).resolve().parent',
        'REPO = Path(__file__).resolve().parents[3]',
    ),
}


def migrate(check_only: bool = True) -> None:
    plan = []
    for name, (relative, expected_sha, old, new) in SCRIPTS.items():
        src = REPO / name
        dst = REPO / relative
        if not src.is_file():
            raise FileNotFoundError(f'Expected root script missing: {src}. Do not recreate it blindly.')
        if dst.exists():
            raise FileExistsError(f'Destination already exists, refusing overwrite: {dst}')
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        if digest != expected_sha:
            raise AssertionError(f'Unexpected script revision: {src.name}; expected {expected_sha}, actual {digest}. Review before moving.')
        text = src.read_text(encoding='utf-8')
        if text.count(old) != 1:
            raise AssertionError(f'Unexpected source root definition in {src.name}')
        plan.append((src, dst, text.replace(old, new)))
    for src, dst, _ in plan:
        print(f'{src.relative_to(REPO)} -> {dst.relative_to(REPO)}')
    if check_only:
        print('CHECK-ONLY PASS: files recognized; nothing changed.')
        return
    for src, dst, updated in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Atomic file publication, followed by removing the source only after success.
        temp = dst.with_name(dst.name + '.migrating')
        try:
            temp.write_text(updated, encoding='utf-8')
            temp.replace(dst)
            src.unlink()
        finally:
            temp.unlink(missing_ok=True)
    print('PASS: scripts organized; existing V2 data and V1 files untouched.')
    print('Exporter command is now: python -m tools.case_v2.build --subject 1')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args(argv)
    migrate(check_only=args.check_only)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
