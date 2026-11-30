"""Deterministic source-level OMG media recovery manifest and opt-in downloads.

The URL is always taken from dataset metadata, never generated from an ID.
No API credentials or browser cookies are harvested. This module does not
bypass private, geo-restricted, age-restricted or otherwise protected videos.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from .identity import source_id

MEDIA_SUFFIXES = {'.mp4', '.mkv', '.webm', '.mov'}
SAFE_SOURCE_ID = re.compile(r'^[A-Za-z0-9_-]{11}$')


def read_sources(canonical_csv: Path) -> list[dict[str, str]]:
    """One verified source URL per source ID; preserve split provenance."""
    groups: dict[str, dict] = {}
    with canonical_csv.open('r', encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            sid = (row.get('source_id') or '').strip()
            url = (row.get('source_url') or '').strip()
            partition = (row.get('partition') or '').strip()
            sequence = (row.get('sequence_id') or '').strip()
            if not SAFE_SOURCE_ID.fullmatch(sid) or source_id(url) != sid:
                raise ValueError(f'Invalid source identifier/URL pairing: {sid!r}')
            if partition not in {'train', 'validation'}:
                raise ValueError(f'Unexpected partition: {partition}')
            if not sequence:
                raise ValueError(f'Missing sequence identifier: {sid}')
            bucket = groups.setdefault(sid, {'source_id': sid, 'url': url, 'partitions': set(), 'sequences': set(), 'utterance_rows': 0})
            if bucket['url'] != url:
                # YouTube URLs may have extra parameters, but they must identify the same ID.
                # Use one stable representative URL from the underlying data.
                if source_id(bucket['url']) != source_id(url):
                    raise ValueError(f'Conflicting source URL: {sid}')
                bucket['url'] = min(bucket['url'], url)
            bucket['partitions'].add(partition)
            bucket['sequences'].add((partition, sequence))
            bucket['utterance_rows'] += 1
    return [
        {'source_id': sid, 'url': g['url'], 'partitions': ';'.join(sorted(g['partitions'])),
         'sequence_count': str(len(g['sequences'])), 'utterance_rows': str(g['utterance_rows']),
         'cross_partition_source': str(len(g['partitions']) > 1).lower()}
        for sid, g in sorted(groups.items())
    ]


def existing_media(media_root: Path, sid: str) -> list[Path]:
    """Only exact source-id basenames; don't misclassify .part files as media."""
    return sorted(path for path in media_root.glob(sid + '.*') if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES)


def download_one(url: str, sid: str, media_root: Path, timeout_seconds: int = 1800) -> tuple[str, str]:
    """Run yt-dlp using argument array (no shell), log outcome; no bypass mechanisms."""
    cmd = [sys.executable, '-m', 'yt_dlp', '--no-playlist',
           '--no-overwrites', '--continue', '--retries', '3', '--fragment-retries', '3',
           '--sleep-requests', '1', '--min-sleep-interval', '2', '--max-sleep-interval', '5',
           '--merge-output-format', 'mkv',
           '--paths', str(media_root), '--output', f'{sid}.%(ext)s', url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=timeout_seconds, check=False)
    except FileNotFoundError:
        return 'tool_missing', 'Python interpreter unavailable'
    except subprocess.TimeoutExpired:
        return 'timeout', f'Download timed out after {timeout_seconds}s'
    if result.returncode != 0:
        # Avoid exporting arbitrary video descriptions or cookies in diagnostic logs.
        tail = ' | '.join((result.stderr or '').splitlines()[-3:])[:400]
        return 'download_failed', tail or f'yt-dlp exit code {result.returncode}'
    files = existing_media(media_root, sid)
    return ('downloaded', files[0].as_posix()) if len(files) == 1 else ('verify_required', f'Expected one media file; observed {len(files)}')


def run(canonical_csv: Path, media_root: Path, reports_dir: Path, execute: bool = False,
        limit: int = 0, retry_failures: bool = False) -> dict:
    sources = read_sources(canonical_csv)
    if limit < 0:
        raise ValueError('limit must be nonnegative')
    media_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report = reports_dir / 'omg_source_recovery_manifest.csv'
    old = {}
    if report.is_file():
        with report.open('r', encoding='utf-8-sig', newline='') as handle:
            old = {row['source_id']: row for row in csv.DictReader(handle)}

    successes_attempted = 0
    results = []
    # Use old record state to distinguish inaccessible, unattempted and partial.
    for source in sources:
        sid = source['source_id']
        files = existing_media(media_root, sid)
        prior = old.get(sid, {})
        if len(files) == 1:
            status, detail = 'local_unverified', files[0].as_posix()
        elif len(files) > 1:
            status, detail = 'ambiguous_local_files', str(len(files))
        elif not execute or (limit and successes_attempted >= limit):
            status = prior.get('status', 'not_attempted')
            detail = prior.get('detail', '')
        elif prior.get('status') in {'download_failed', 'timeout'} and not retry_failures:
            status, detail = prior['status'], prior.get('detail', '')
        else:
            successes_attempted += 1
            status, detail = download_one(source['url'], sid, media_root)
            if status == 'downloaded':
                status = 'local_unverified'  # Never claim decodable before ffprobe.
        results.append({**source, 'status': status, 'detail': detail})

    columns = ['source_id', 'url', 'partitions', 'sequence_count', 'utterance_rows',
               'cross_partition_source', 'status', 'detail']
    with report.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    status_counts = dict(sorted({status: sum(r['status'] == status for r in results)
                                 for status in {r['status'] for r in results}}.items()))
    summary = {'schema_version': '1.0', 'mode': 'execute' if execute else 'plan',
               'unique_source_count': len(sources), 'cross_partition_sources': sum(r['cross_partition_source'] == 'true' for r in sources),
               'attempted_this_run': successes_attempted, 'status_counts': status_counts,
               'media_verified_count': 0,
               'notes': ['Local file exists != media decoded; ffprobe verification is next.',
                         'No protected or unavailable media access is bypassed.',
                         'Media is stored outside the repository and should not be committed.']}
    (reports_dir / 'omg_source_recovery_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return summary
