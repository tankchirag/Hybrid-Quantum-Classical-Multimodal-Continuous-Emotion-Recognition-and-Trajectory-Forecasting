"""Deterministic sampled OMG semantic alignment review, without claims of full alignment.

Uses Phase 2B-7 sampled decode intervals, identity-safe transcript joins and a
human-reviewed decision CSV. Never edits the upstream eligibility or labels.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


SAMPLE_FIELDS = ('sample_id', 'source_id', 'partition', 'sequence_id',
                 'annotation_start_seconds', 'annotation_end_seconds',
                 'decode_returned_success')
JOIN_FIELDS = ('sample_id', 'source_id', 'partition', 'sequence_id')
QUEUE_FIELDS = ('sample_id', 'source_id', 'partition', 'sequence_id',
                'annotation_start_seconds', 'annotation_end_seconds',
                'media_path', 'transcript', 'transcript_status',
                'decode_returned_success', 'media_eligible_basic')
DECISION_FIELDS = ('sample_id', 'source_identity_review', 'audio_transcript_review',
                   'video_timing_review', 'reviewer', 'review_date', 'notes')
VERDICTS = frozenset({'unreviewed', 'match', 'mismatch', 'uncertain'})


def _rows(path: Path, fields) -> list[dict[str, str]]:
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(reader)


def _index(rows, label):
    out = {}
    for r in rows:
        sid = r['sample_id'].strip()
        if not sid or sid in out:
            raise ValueError(f'{label}: blank or duplicated sample_id {sid!r}')
        out[sid] = r
    return out


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _write(path, fields, records):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def build_review_queue(sampled_csv: Path, enriched_csv: Path, eligibility_csv: Path,
                       reports_dir: Path, *, decisions_csv: Path | None = None):
    """Produce reviewer queue and optional analysis of independently recorded verdicts.

    Reviewing sampled intervals is evidence about only those samples, not their source's
    other utterances. No automatic status is converted to a content-level match.
    """
    sampled_csv, enriched_csv, eligibility_csv = map(Path, (sampled_csv, enriched_csv, eligibility_csv))
    samples = _rows(sampled_csv, SAMPLE_FIELDS)
    enriched = _index(_rows(enriched_csv, (*JOIN_FIELDS, 'transcript', 'transcript_status')), 'enriched')
    media = _index(_rows(eligibility_csv, (*JOIN_FIELDS, 'media_path', 'media_eligible_basic')), 'media')
    samples_by_id = _index(samples, 'sampled')
    queue = []
    for sample_id, item in sorted(samples_by_id.items(), key=lambda pair:
                                  (pair[1]['source_id'], float(pair[1]['annotation_start_seconds']), pair[0])):
        if sample_id not in enriched or sample_id not in media:
            raise ValueError(f'Missing exact sample join for {sample_id}')
        e, m = enriched[sample_id], media[sample_id]
        for field in JOIN_FIELDS:
            if item[field].strip() != e[field].strip() or item[field].strip() != m[field].strip():
                raise ValueError(f'Identity mismatch for {sample_id} in {field}')
        if m['media_eligible_basic'].strip().lower() != 'true':
            raise ValueError(f'Sampled media not eligible: {sample_id}')
        if item['decode_returned_success'].strip().lower() != 'true':
            raise ValueError(f'Sampled interval has not decoded: {sample_id}')
        if not m['media_path'].strip():
            raise ValueError(f'Missing media path for {sample_id}')
        text = e['transcript'].strip()
        status = e['transcript_status'].strip()
        if bool(text) != (status == 'present'):
            if status not in ('present', 'empty'):
                raise ValueError(f'Unexpected transcript status: {status}')
            raise ValueError(f'Transcript/status mismatch: {sample_id}')
        queue.append({key: (item.get(key, '') if key in item else
                            e.get(key, '') if key in e else m[key]) for key in QUEUE_FIELDS})

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    queue_path = reports_dir / 'omg_content_alignment_review_queue.csv'
    _write(queue_path, QUEUE_FIELDS, queue)
    decision_template = reports_dir / 'omg_content_alignment_decisions_template.csv'
    # Never overwrite manually edited decisions, including the blank template.
    if not decision_template.exists():
        _write(decision_template, DECISION_FIELDS, [
            {'sample_id': r['sample_id'], 'source_identity_review': 'unreviewed',
             'audio_transcript_review': 'unreviewed', 'video_timing_review': 'unreviewed',
             'reviewer': '', 'review_date': '', 'notes': ''} for r in queue])

    counts = {'unreviewed': len(queue), 'match': 0, 'mismatch': 0, 'uncertain': 0}
    reviewed_samples = 0
    if decisions_csv is not None:
        decisions_csv = Path(decisions_csv)
        decisions = _index(_rows(decisions_csv, DECISION_FIELDS), 'decisions')
        if set(decisions) != set(samples_by_id):
            raise ValueError('Decision sample_ids must match queue exactly; do not infer missing decisions')
        counts = dict.fromkeys(('unreviewed', 'match', 'mismatch', 'uncertain'), 0)
        for sid, decision in decisions.items():
            statuses = [decision[k].strip().lower() for k in DECISION_FIELDS[1:4]]
            if any(s not in VERDICTS for s in statuses):
                raise ValueError(f'Unsupported human review status: {sid}')
            if any(s != 'unreviewed' for s in statuses) and not decision['reviewer'].strip():
                raise ValueError(f'Missing reviewer for reviewed sample: {sid}')
            if all(s == 'match' for s in statuses):
                counts['match'] += 1
                reviewed_samples += 1
            elif 'mismatch' in statuses:
                counts['mismatch'] += 1
                reviewed_samples += 1
            elif all(s == 'unreviewed' for s in statuses):
                counts['unreviewed'] += 1
            else:
                counts['uncertain'] += 1
                reviewed_samples += 1

    summary = {
        'schema_version': '1.0', 'audit': 'phase2b8_sampled_content_alignment_review',
        'sampled_intervals': len(queue),
        'unique_sources': len({r['source_id'] for r in queue}),
        'available_transcripts': sum(r['transcript_status'] == 'present' for r in queue),
        'missing_transcripts': sum(r['transcript_status'] == 'empty' for r in queue),
        'reviewed_samples': reviewed_samples, 'human_verdict_counts': counts,
        'source_files': {'sampled_csv': _sha(sampled_csv), 'enriched_csv': _sha(enriched_csv),
                         'eligibility_csv': _sha(eligibility_csv)},
        'decisions_sha256': _sha(decisions_csv) if decisions_csv is not None else None,
        'review_queue_sha256': _sha(queue_path),
        'limitations': [
            'No sampled interval is semantically verified without a human review decision.',
            'Even all-match sampled intervals never certify unsampled utterances or whole sources.',
            'Transcript timestamps are utterance-level; word boundaries have not been independently aligned.',
            'Do not promote this output to temporal_alignment_verified or use it as a final manifest.',
            'Review queue includes source media paths and transcripts: keep it in protected local reports.'
        ],
    }
    (reports_dir / 'omg_content_alignment_review_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return summary
