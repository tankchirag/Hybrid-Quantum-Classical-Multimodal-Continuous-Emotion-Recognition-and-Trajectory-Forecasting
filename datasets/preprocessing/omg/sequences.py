"""Sequence boundaries and timeline diagnostics. No interpolation here."""
from __future__ import annotations
from collections import defaultdict
from decimal import Decimal


def enrich(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row['partition'],row['source_id'],row['sequence_id'])].append(row)
    sequence_summaries = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda r: (Decimal(r['start_time']),Decimal(r['end_time']),r['utterance_id'],r['source_row_number']))
        previous_end = None
        gaps = overlaps = 0
        for index, row in enumerate(ordered):
            start, end = Decimal(row['start_time']), Decimal(row['end_time'])
            row['utterance_index'] = str(index)
            row['duration_seconds'] = format(end - start, 'f')
            if previous_end is not None:
                delta = start - previous_end
                if delta > 0:
                    row['gap_before_seconds'] = format(delta, 'f')
                    gaps += 1
                elif delta < 0:
                    row['overlap_before_seconds'] = format(-delta, 'f')
                    overlaps += 1
            previous_end = end
        sequence_summaries.append({
            'partition':key[0], 'source_id':key[1], 'sequence_id':key[2],
            'utterances':len(ordered), 'gaps':gaps, 'overlaps':overlaps,
            'start_time':format(min(Decimal(r['start_time']) for r in ordered), 'f'),
            'end_time':format(max(Decimal(r['end_time']) for r in ordered), 'f'),
        })
    return sorted(rows, key=lambda r: (r['partition'],r['source_id'],r['sequence_id'],int(r['utterance_index']))), sequence_summaries
