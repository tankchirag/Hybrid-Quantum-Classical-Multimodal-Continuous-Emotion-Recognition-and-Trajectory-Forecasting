"""Recover CASE-V2 HPC transfer after stopping stalled original packaging process.

Does not alter existing CASE-V1/V2 data or original exporter. Writes to
<output>.partial, refuses pre-existing outputs/partials, atomically renames on success.
Uses single-pass streaming hashing while writing ZIP_STORED, with per-file progress.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from tools.case_v2.prepare_transfer import check, STEMS


def package(root: Path, output: Path, files: list[Path], counts: dict) -> None:
    temp = output.with_name(output.name + '.partial')
    if output.exists() or temp.exists():
        raise FileExistsError(f'Refusing to overwrite an existing output or partial: {output} / {temp}')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        'dataset': 'CASE-V2-waveform',
        'subjects': '1-25 only',
        'expected_v1_target_source': 'processed/samples/sub_XX_vid_YY.npz (NOT included)',
        'fold1_windows': counts,
        'files': {},
        'creation_method': 'single-pass-zip-stored-streaming-sha256',
    }
    print(f'START: {len(files)} artifacts; output={output}', flush=True)
    try:
        with ZipFile(temp, 'w', compression=ZIP_STORED, allowZip64=True) as archive:
            for i, path in enumerate(files, 1):
                rel = path.relative_to(root).as_posix()
                if not rel.startswith('processed_v2/') or any(f'sub_{s:02d}_' in rel for s in range(26, 31)):
                    raise RuntimeError(f'Unexpected path: {rel}')
                print(f'START_FILE {i}/{len(files)} {rel}', flush=True)
                digest = hashlib.sha256()
                copied = 0
                with path.open('rb') as source, archive.open(rel, 'w', force_zip64=True) as target:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
                        target.write(chunk)
                        copied += len(chunk)
                if copied != path.stat().st_size:
                    raise IOError(f'Source file changed during packaging: {rel}')
                manifest['files'][rel] = {'size_bytes': copied, 'sha256': digest.hexdigest()}
                if i == 1 or i % 25 == 0 or i == len(files):
                    print(f'PACKED {i}/{len(files)}; last_size_bytes={copied}', flush=True)
            archive.writestr('transfer_manifest.json', json.dumps(manifest, indent=2) + '\n')
        temp.replace(output)
    except BaseException:
        # Preserve partial for diagnosis; never delete active or preexisting files.
        print(f'FAILED: partial retained for diagnosis if present: {temp}', flush=True)
        raise
    print(f'CREATED: {output} size_GiB={output.stat().st_size / 1024**3:.3f}', flush=True)
    print('V1 processed targets are NOT inside this archive.', flush=True)


def verify(output: Path, check_digest: bool = True) -> None:
    if not output.is_file():
        raise FileNotFoundError(f'No completed archive exists: {output}')
    with ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise IOError(f'ZIP CRC failure in {bad}')
        names = archive.namelist()
        if len(names) != 404 or len(set(names)) != 404:
            raise ValueError(f'Expected exactly 404 distinct ZIP entries; got {len(names)}')
        manifest = json.loads(archive.read('transfer_manifest.json'))
        files = manifest['files']
        if len(files) != 403 or set(files) | {'transfer_manifest.json'} != set(names):
            raise ValueError('ZIP member list differs from SHA256 manifest')
        seq = [n for n in files if n.startswith('processed_v2/sequences/') and n.endswith('.npz')]
        if len(seq) != 200 or any(f'sub_{s:02d}_' in n for n in names for s in range(26, 31)):
            raise ValueError('Unexpected participant/sequence member count')
        if manifest['fold1_windows'] != {'train': 28400, 'validation': 7100}:
            raise ValueError('Unexpected Fold 1 counts')
        if check_digest:
            for i, (name, record) in enumerate(files.items(), 1):
                digest = hashlib.sha256()
                read_bytes = 0
                with archive.open(name) as src:
                    for chunk in iter(lambda: src.read(1024 * 1024), b''):
                        digest.update(chunk)
                        read_bytes += len(chunk)
                if digest.hexdigest() != record['sha256'] or read_bytes != record['size_bytes']:
                    raise IOError(f'Hash/size mismatch: {name}')
                if i % 50 == 0:
                    print(f'VERIFIED {i}/{len(files)} SHA256 records', flush=True)
    print(f'VERIFIED: {output} | 404 members | CRC PASS | SHA256 {"PASS" if check_digest else "SKIPPED"}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, help='CASE root (required for --write)')
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--verify', action='store_true')
    parser.add_argument('--crc-only', action='store_true', help='On --verify skip the embedded SHA256 checks')
    args = parser.parse_args(argv)
    if args.write:
        if args.root is None:
            parser.error('--root is required with --write')
        files, counts = check(args.root)
        assert len(STEMS) == 200 and len(files) == 403
        package(args.root, args.output, files, counts)
    else:
        verify(args.output, not args.crc_only)


if __name__ == '__main__':
    main()
