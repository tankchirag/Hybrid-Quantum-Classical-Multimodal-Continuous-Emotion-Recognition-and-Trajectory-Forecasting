"""Read-only, deterministic source/partition crossover diagnostics."""
from __future__ import annotations
from collections import defaultdict
from decimal import Decimal


def source_partition_crossover(rows: list[dict]) -> list[dict]:
    by_source: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['source_id']:
            by_source[row['source_id']][row['partition']].append(row)

    report: list[dict] = []
    for sid, parts in sorted(by_source.items()):
        if not {'train', 'validation'}.issubset(parts):
            continue
        train, validation = parts['train'], parts['validation']
        train_ids = sorted({r['sequence_id'] for r in train})
        val_ids = sorted({r['sequence_id'] for r in validation})
        train_intervals = [(Decimal(r['start_time']), Decimal(r['end_time'])) for r in train]
        val_intervals = [(Decimal(r['start_time']), Decimal(r['end_time'])) for r in validation]
        overlap_pairs = sum(max(a, c) < min(b, d)
                            for a, b in train_intervals
                            for c, d in val_intervals)
        report.append({
            'source_id': sid,
            'train_utterances': len(train),
            'validation_utterances': len(validation),
            'train_sequence_count': len(train_ids),
            'validation_sequence_count': len(val_ids),
            'train_sequence_ids': ';'.join(train_ids),
            'validation_sequence_ids': ';'.join(val_ids),
            'shared_sequence_ids': ';'.join(sorted(set(train_ids) & set(val_ids))),
            'cross_partition_interval_pairs_overlapping': overlap_pairs,
        })
    return report


CROSSOVER_COLUMNS = [
    'source_id', 'train_utterances', 'validation_utterances',
    'train_sequence_count', 'validation_sequence_count',
    'train_sequence_ids', 'validation_sequence_ids', 'shared_sequence_ids',
    'cross_partition_interval_pairs_overlapping',
]
