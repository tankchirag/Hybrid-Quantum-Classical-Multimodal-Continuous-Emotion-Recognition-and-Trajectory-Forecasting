"""Read-only, portable OMG-Emotion repository asset inventory.

Records file counts and table schemas. It never reads or exports transcript contents,
annotation text, media contents or external URLs, and it never downloads media.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

TABLES = (
    'omg_TrainVideos.csv',
    'omg_ValidationVideos.csv',
    'omg_TestVideos_WithLabels.csv',
    'omg_TestVideos_WithoutLabels.csv',
    'omg_TrainTranscripts.csv',
    'omg_ValidationTranscripts.csv',
    'omg_TestTranscripts.tsv',
)
MEDIA_EXTENSIONS = frozenset({'.mp4','.avi','.mov','.mkv','.webm','.wav','.flac','.mp3','.m4a'})
SKIP_DIRS = frozenset({'.git', '__pycache__', '.venv', 'venv'})


def inspect_table(path: Path) -> dict[str, Any]:
    """Count records and report schema without exposing row contents.

    Counts physical nonempty rows via the CSV parser and detects inconsistent widths.
    SHA256 is computed for provenance; do not treat it as a dataset license grant.
    """
    delimiter = '\t' if path.suffix.lower() == '.tsv' else ','
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    with path.open('r', encoding='utf-8-sig', newline='', errors='replace') as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader, [])
        count = 0
        mismatches = 0
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            count += 1
            if len(row) != len(header):
                mismatches += 1
    return {'exists': True, 'rows': count, 'columns': header,
            'column_count': len(header), 'row_width_mismatches': mismatches,
            'size_bytes': path.stat().st_size, 'sha256': sha.hexdigest()}


def scan_assets(root: Path) -> dict[str, Any]:
    """Inventory the OMG repository without loading detailed annotation contents."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    extensions: Counter[str] = Counter()
    media_examples: list[str] = []
    txt_examples: list[str] = []
    scanned_files = 0
    media_files = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for filename in sorted(files):
            p = Path(current) / filename
            ext = p.suffix.lower() or '[no extension]'
            extensions[ext] += 1
            scanned_files += 1
            rel = p.relative_to(root).as_posix()
            if ext in MEDIA_EXTENSIONS:
                media_files += 1
                if len(media_examples) < 8:
                    media_examples.append(rel)
            if ext == '.txt' and len(txt_examples) < 5:
                txt_examples.append(rel)
    tables = {}
    for name in TABLES:
        path = root / name
        tables[name] = inspect_table(path) if path.is_file() else {'exists': False}
    return {
        'schema_version': '1.0',
        'root': str(root),
        'tables': tables,
        'file_count': scanned_files,
        'extensions': dict(sorted(extensions.items())),
        'media_file_count': media_files,
        'media_example_paths': media_examples,
        'annotation_txt_examples': txt_examples,
        'notes': [
            'Table existence does not imply usable labels or permission to use a test partition.',
            'Transcript schemas are inspected, but transcript contents are not exported.',
            'No media stream has been decoded or duration-verified.',
            'DetailedAnnotation folders with .mp4 names may be directories, not media files.',
            'This inventory does not alter the canonical train/validation split.',
        ],
    }


def write_inventory(path: Path, inventory: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory, indent=2, sort_keys=True, ensure_ascii=False) + '\n',
                    encoding='utf-8')
