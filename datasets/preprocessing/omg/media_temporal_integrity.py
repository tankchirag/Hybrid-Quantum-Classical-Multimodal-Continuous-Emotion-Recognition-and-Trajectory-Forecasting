"""Read-only OMG source-media timestamp and sampled boundary-decode diagnostics.

This never upgrades `temporal_alignment_verified`: ffprobe/ffmpeg cannot establish
that an annotation refers to the correct semantic source-video content.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path, fields: set[str]) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing required columns {sorted(missing)}')
        return list(reader)


def _finite(value, label):
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid {label}: {value!r}') from exc
    if not math.isfinite(number):
        raise ValueError(f'Non-finite {label}')
    return number


def inspect_streams(path: Path, ffprobe: str = 'ffprobe') -> dict:
    """Probe actual stream clocks and durations; no claims about content identity."""
    command = [ffprobe, '-v', 'error', '-show_entries',
               'format=duration,start_time:stream=index,codec_type,start_time,duration,time_base,avg_frame_rate,sample_rate',
               '-of', 'json', str(path)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, encoding='utf-8',
                                 errors='replace', timeout=60, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {'ok': False, 'reason': type(exc).__name__}
    if process.returncode:
        return {'ok': False, 'reason': f'ffprobe_exit_{process.returncode}'}
    try:
        obj = json.loads(process.stdout)
        streams = obj['streams']
        fmt = obj['format']
        duration = _finite(fmt['duration'], 'format.duration')
        if duration <= 0:
            raise ValueError('duration must be positive')
        video = next(s for s in streams if s.get('codec_type') == 'video')
        audio = next(s for s in streams if s.get('codec_type') == 'audio')
        starts = {}
        for kind, stream in [('video', video), ('audio', audio)]:
            value = stream.get('start_time')
            if value in ('', None, 'N/A'):
                raise ValueError(f'{kind} start_time unavailable')
            starts[kind] = _finite(value, kind + '.start_time')
        return {'ok': True, 'reason': 'ok', 'duration_seconds': duration,
                'video_start_seconds': starts['video'], 'audio_start_seconds': starts['audio'],
                'start_offset_seconds': abs(starts['video'] - starts['audio']),
                'video_time_base': video.get('time_base', ''),
                'audio_time_base': audio.get('time_base', '')}
    except (KeyError, StopIteration, ValueError, TypeError, AttributeError) as exc:
        return {'ok': False, 'reason': f'incomplete_stream_clock_metadata:{type(exc).__name__}'}


def decode_interval(path: Path, seconds: float, length: float = 0.5, ffmpeg: str = 'ffmpeg') -> bool:
    """Attempt short A/V decode starting at an annotated boundary."""
    command = [ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-xerror',
               '-ss', f'{seconds:.6f}', '-i', str(path), '-map', '0:v:0', '-map', '0:a:0',
               '-t', f'{length:.6f}', '-f', 'null', '-']
    try:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=90, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def audit_media_timing(eligibility_csv: Path, reports_dir: Path, *,
                       max_clock_offset_seconds: float = 0.5,
                       samples_per_source: int = 3,
                       decode_seconds: float = 0.5,
                       ffprobe: str = 'ffprobe', ffmpeg: str = 'ffmpeg') -> dict:
    """Write stable source-level and sampled utterance reports from existing eligibility.

    This is an evidence-producing audit, not a proof of ground-truth alignment.
    No source file or upstream eligibility report is modified.
    """
    if not isinstance(samples_per_source, int) or isinstance(samples_per_source, bool) or samples_per_source < 1:
        raise ValueError('samples_per_source must be a positive integer')
    if not (math.isfinite(max_clock_offset_seconds) and max_clock_offset_seconds >= 0):
        raise ValueError('max_clock_offset_seconds must be finite nonnegative')
    if not (math.isfinite(decode_seconds) and decode_seconds > 0):
        raise ValueError('decode_seconds must be finite positive')
    rows = _read(Path(eligibility_csv), {'sample_id','partition','source_id','sequence_id',
                                        'start_time','end_time','media_path','media_eligible_basic'})
    seen = set()
    grouped = defaultdict(list)
    for row in rows:
        identity = row['sample_id'].strip()
        if not identity or identity in seen:
            raise ValueError('Missing or duplicate sample_id')
        seen.add(identity)
        start = _finite(row['start_time'], 'start_time')
        end = _finite(row['end_time'], 'end_time')
        if start < 0 or end <= start:
            raise ValueError('Invalid utterance interval')
        flag = row['media_eligible_basic'].strip().lower()
        if flag not in {'true','false'}:
            raise ValueError('Invalid media_eligible_basic flag')
        if flag == 'true':
            if not row['source_id'].strip() or not row['media_path'].strip():
                raise ValueError('Eligible utterance missing source or media path')
            grouped[row['source_id'].strip()].append((start, end, row))
    source_reports, sampled_reports = [], []
    for sid, source_rows in sorted(grouped.items()):
        paths = {r['media_path'].strip() for _, _, r in source_rows}
        if len(paths) != 1:
            raise ValueError(f'Source {sid} has conflicting media paths')
        path = Path(next(iter(paths)))
        source_rows.sort(key=lambda item: (item[0], item[1], item[2]['sample_id']))
        record = {'source_id': sid, 'media_path': path.as_posix(),
                  'eligible_utterance_count': len(source_rows),
                  'clock_status': '', 'clock_reason': '', 'video_start_seconds': '',
                  'audio_start_seconds': '', 'stream_start_offset_seconds': '',
                  'duration_seconds': '', 'sampled_intervals': 0, 'sampled_decode_pass': 0,
                  'sampled_decode_fail': 0, 'content_alignment_verified': 'false'}
        if not path.is_file():
            record['clock_status'] = 'missing_local_file'
            record['clock_reason'] = 'media_path_does_not_exist'
        else:
            info = inspect_streams(path, ffprobe)
            if not info['ok']:
                record['clock_status'] = 'probe_unresolved'
                record['clock_reason'] = info['reason']
            else:
                record.update(video_start_seconds=info['video_start_seconds'],
                              audio_start_seconds=info['audio_start_seconds'],
                              stream_start_offset_seconds=info['start_offset_seconds'],
                              duration_seconds=info['duration_seconds'])
                if info['start_offset_seconds'] > max_clock_offset_seconds:
                    record['clock_status'] = 'stream_clock_offset_exceeds_tolerance'
                elif max(abs(info['video_start_seconds']), abs(info['audio_start_seconds'])) > max_clock_offset_seconds:
                    record['clock_status'] = 'nonzero_media_clock_origin_requires_review'
                elif any(end > info['duration_seconds'] + 0.001 for _, end, _ in source_rows):
                    record['clock_status'] = 'annotation_out_of_duration'
                else:
                    record['clock_status'] = 'stream_clock_metadata_consistent'
                indices = sorted({round(i * (len(source_rows) - 1) / max(1, samples_per_source - 1))
                                  for i in range(samples_per_source)})
                for index in indices:
                    start, end, row = source_rows[index]
                    point = min(start + 0.05, max(start, end - 0.05))
                    length = min(decode_seconds, max(0.05, end - point))
                    # Even a successful seek/decode is not proof of correct source identity.
                    result = decode_interval(path, point, length, ffmpeg)
                    sampled_reports.append({'source_id': sid, 'sample_id': row['sample_id'],
                                            'partition': row['partition'], 'sequence_id': row['sequence_id'],
                                            'annotation_start_seconds': start, 'annotation_end_seconds': end,
                                            'decode_seek_seconds': round(point, 6),
                                            'decode_length_seconds': round(length, 6),
                                            'decode_returned_success': str(result).lower(),
                                            'content_alignment_verified': 'false'})
                    record['sampled_intervals'] += 1
                    record['sampled_decode_pass' if result else 'sampled_decode_fail'] += 1
        source_reports.append(record)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    for filename, records, fields in [
        ('omg_media_timing_sources.csv', source_reports,
         ['source_id','media_path','eligible_utterance_count','clock_status','clock_reason',
          'video_start_seconds','audio_start_seconds','stream_start_offset_seconds',
          'duration_seconds','sampled_intervals','sampled_decode_pass','sampled_decode_fail',
          'content_alignment_verified']),
        ('omg_media_timing_sampled_utterances.csv', sampled_reports,
         ['source_id','sample_id','partition','sequence_id','annotation_start_seconds',
          'annotation_end_seconds','decode_seek_seconds','decode_length_seconds',
          'decode_returned_success','content_alignment_verified'])
    ]:
        with (reports_dir / filename).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    summary = {'schema_version': '1.0', 'audit': 'phase2b7_media_temporal_integrity',
               'source_eligibility_csv_sha256': _digest(Path(eligibility_csv)),
               'eligible_sources': len(source_reports),
               'eligible_utterances': sum(r['eligible_utterance_count'] for r in source_reports),
               'clock_status_counts': dict(sorted(Counter(r['clock_status'] for r in source_reports).items())),
               'sampled_intervals': len(sampled_reports),
               'sampled_decode_pass': sum(r['decode_returned_success'] == 'true' for r in sampled_reports),
               'content_alignment_verified_count': 0,
               'parameters': {'max_clock_offset_seconds': max_clock_offset_seconds,
                              'samples_per_source': samples_per_source,
                              'decode_seconds': decode_seconds},
               'limitations': [
                   'Stream-clock metadata and sampled decode are diagnostics, not semantic source/annotation alignment.',
                   'ffmpeg exit 0 does not prove that the correct words or expressions were present.',
                   'Unseen intervals may have corruption; full-file decode was not performed.',
                   'No timing offset is applied and existing eligibility/target/split files are never modified.',
                   'All temporal_alignment_verified fields remain false until independently reviewed.'
               ]}
    (reports_dir / 'omg_media_timing_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return summary
