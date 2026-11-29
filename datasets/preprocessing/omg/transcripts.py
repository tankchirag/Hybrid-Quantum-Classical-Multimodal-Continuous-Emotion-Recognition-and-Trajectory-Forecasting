"""Deterministic, identity-safe OMG transcript enrichment.

Inputs: frozen canonical metadata CSV and original per-partition transcript CSVs.
No model features, target reconstruction, or media processing occur here.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .identity import source_id

KEY_FIELDS = ('partition', 'source_id', 'sequence_id', 'utterance_id')
REQUIRED_CANONICAL = set(KEY_FIELDS) | {'sample_id', 'transcript', 'transcript_status'}
TRANSCRIPT_COLUMNS = {'link', 'video', 'utterance', 'transcript'}
TRANSCRIPT_INPUTS = {
    'train': 'omg_TrainTranscripts.csv',
    'validation': 'omg_ValidationTranscripts.csv',
}


def read_csv(path: Path, *, delimiter: str = ',') -> tuple[list[str], list[dict[str, str]]]:
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        headers = reader.fieldnames or []
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f'Unexpected extra fields in {path}')
    return headers, rows


def _key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return tuple((row[field] or '').strip() for field in KEY_FIELDS)  # type: ignore[return-value]


def load_transcript_index(root: Path) -> tuple[dict[tuple[str, str, str, str], str], dict[str, int]]:
    index: dict[tuple[str, str, str, str], str] = {}
    row_counts: dict[str, int] = {}
    for partition, filename in TRANSCRIPT_INPUTS.items():
        path = root / filename
        header, rows = read_csv(path)
        if not TRANSCRIPT_COLUMNS.issubset(header):
            raise ValueError(f'{filename}: missing {sorted(TRANSCRIPT_COLUMNS-set(header))}')
        row_counts[partition] = len(rows)
        for line_number, raw in enumerate(rows, 2):
            sid = source_id(raw['link'] or '')
            key = (partition, sid, (raw['video'] or '').strip(), (raw['utterance'] or '').strip())
            if not all(key):
                raise ValueError(f'{filename}:{line_number}: invalid transcript identity {key}')
            if key in index:
                raise ValueError(f'{filename}:{line_number}: duplicate transcript key {key}')
            index[key] = raw['transcript'] or ''
    return index, row_counts


def enrich_transcripts(canonical_path: Path, dataset_root: Path, output_path: Path, summary_path: Path) -> dict:
    headers, canonical = read_csv(canonical_path)
    if not REQUIRED_CANONICAL.issubset(headers):
        raise ValueError(f'Canonical metadata missing {sorted(REQUIRED_CANONICAL-set(headers))}')
    index, transcript_rows = load_transcript_index(dataset_root)
    used: set[tuple[str, str, str, str]] = set()
    seen_samples: set[str] = set()
    stats = {p: Counter() for p in TRANSCRIPT_INPUTS}
    result = []
    for record in canonical:
        partition = record['partition']
        if partition not in TRANSCRIPT_INPUTS:
            raise ValueError(f'Unexpected partition in canonical metadata: {partition}')
        key = _key(record)
        sid = record['sample_id']
        if sid in seen_samples:
            raise ValueError(f'Duplicate canonical sample_id: {sid}')
        seen_samples.add(sid)
        if key not in index:
            raise ValueError(f'No transcript record for canonical key: {key}')
        used.add(key)
        content = index[key]
        # Preserve original content verbatim; whitespace-only means missing text.
        record['transcript'] = content
        record['transcript_status'] = 'present' if content.strip() else 'empty'
        stats[partition]['rows'] += 1
        stats[partition]['present'] += bool(content.strip())
        stats[partition]['empty'] += not bool(content.strip())
        result.append(record)
    extras = sorted(set(index) - used)
    for p in TRANSCRIPT_INPUTS:
        stats[p]['extra_transcript_keys'] = sum(k[0] == p for k in extras)
        stats[p]['source_transcript_rows'] = transcript_rows[p]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, lineterminator='\n', extrasaction='raise')
        writer.writeheader()
        writer.writerows(result)
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    summary = {
        'schema_version': '1.0', 'status': 'joined',
        'canonical_input': canonical_path.name,
        'canonical_rows': len(canonical), 'output_rows': len(result),
        'transcript_join_identity': list(KEY_FIELDS),
        'rows_by_partition': {p: dict(stats[p]) for p in TRANSCRIPT_INPUTS},
        'unmatched_canonical_rows': 0,
        'total_extra_transcript_keys': len(extras),
        'output_sha256': digest,
        'note': 'Extra transcript keys were not introduced as new annotation samples; test partition not consumed.',
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return summary
