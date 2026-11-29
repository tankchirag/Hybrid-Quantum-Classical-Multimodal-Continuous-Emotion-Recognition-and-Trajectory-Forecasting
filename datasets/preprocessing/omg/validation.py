"""Validate raw OMG metadata and explicitly report source-level partition overlap."""
from __future__ import annotations
from collections import Counter, defaultdict
from decimal import Decimal


def validate(rows: list[dict]) -> tuple[list[dict], dict]:
    issues = []
    def record(severity, code, row, detail=''):
        issues.append({'severity':severity,'code':code,'partition':row.get('partition',''),
                       'source_id':row.get('source_id',''),'sequence_id':row.get('sequence_id',''),
                       'sample_id':row.get('sample_id',''),'detail':str(detail)})
    identities = Counter(r['sample_id'] for r in rows)
    partitions = defaultdict(set)
    for row in rows:
        sid = row['source_id']
        if sid:
            partitions[sid].add(row['partition'])
        if not sid or not row['sequence_id'] or not row['utterance_id']:
            record('error','missing_identity',row)
        start, end = Decimal(row['start_time']), Decimal(row['end_time'])
        if start < 0 or end <= start:
            record('error','invalid_timestamp_or_duration',row)
        if not -1 <= Decimal(row['valence']) <= 1:
            record('error','valence_out_of_range',row)
        if not 0 <= Decimal(row['arousal']) <= 1:
            record('error','arousal_out_of_range',row)
        if identities[row['sample_id']] > 1:
            record('error','duplicate_sample_id',row)
        if row['gap_before_seconds']:
            record('warning','temporal_gap',row,row['gap_before_seconds'])
        if row['overlap_before_seconds']:
            record('warning','temporal_overlap',row,row['overlap_before_seconds'])
    shared = sorted(sid for sid, p in partitions.items() if len(p) > 1)
    for sid in shared:
        record('warning','source_across_partitions',{'source_id':sid},'train/validation source identity overlaps')
    counts = Counter(r['partition'] for r in rows)
    summary = {'rows':len(rows),'rows_by_partition':dict(sorted(counts.items())),
               'unique_sources':len(partitions),
               'unique_sequences':len(set((r['partition'],r['source_id'],r['sequence_id']) for r in rows)),
               'cross_partition_source_count':len(shared),
               'cross_partition_sources':shared,
               'error_count':sum(i['severity']=='error' for i in issues),
               'warning_count':sum(i['severity']=='warning' for i in issues),
               'status':'blocked' if any(i['severity']=='error' for i in issues) else ('review_required' if shared else 'validated'),
               'media_verified_count':0,
               'note':'No local media decoded. Cross-partition sources require an explicit evaluation policy.'}
    return issues, summary
