"""Read official OMG split CSVs without dropping rows or modifying labels."""
from __future__ import annotations
import csv
from pathlib import Path
from .identity import decimal_text, sample_id, source_id

REQUIRED = {'link','start','end','video','utterance','valence','arousal','EmotionMaxVote'}


def read_partition(path: Path, partition: str) -> list[dict]:
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
            raise ValueError(f'{path}: missing columns: {sorted(REQUIRED - set(reader.fieldnames or []))}')
        rows = []
        for row_num, raw in enumerate(reader, 2):
            link = (raw['link'] or '').strip()
            sid = source_id(link)
            video = (raw['video'] or '').strip()
            utterance = (raw['utterance'] or '').strip()
            start, end = decimal_text(raw['start']), decimal_text(raw['end'])
            valence, arousal = decimal_text(raw['valence']), decimal_text(raw['arousal'])
            emotion = (raw['EmotionMaxVote'] or '').strip()
            parts = [partition, sid, video, utterance, start, end]
            rows.append({
                'partition': partition, 'source_url': link, 'source_id': sid,
                'sequence_id': video, 'utterance_id': utterance,
                'start_time': start, 'end_time': end, 'duration_seconds': '',
                'valence': valence, 'arousal': arousal, 'emotion': emotion,
                'transcript': '', 'transcript_status': 'not_in_metadata',
                'availability_status': 'unknown', 'local_media_path': '',
                'media_verified': 'false', 'sample_id': sample_id(parts),
                'source_csv': path.name, 'source_row_number': str(row_num),
                'utterance_index': '', 'gap_before_seconds': '',
                'overlap_before_seconds': '', 'exact_duplicate': 'false',
            })
    return rows


def load_availability(path: Path) -> dict[tuple[str,str],str]:
    if not path.exists():
        return {}
    result = {}
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'video','url','status'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f'Availability CSV must contain {sorted(required)}')
        for raw in reader:
            key = (source_id(raw['url']), (raw['video'] or '').strip())
            status = (raw['status'] or '').strip().lower() or 'unknown'
            if key in result and result[key] != status:
                raise ValueError(f'Conflicting availability statuses: {key}')
            result[key] = status
    return result
