"""CPU-only OMG metadata canonicalizer. Run from repository root.

Example:
 python -m tools.build_omg_canonical_metadata --dataset-root D:\\Datasets\\OMG
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import defaultdict
from datasets.preprocessing.omg.crossover import CROSSOVER_COLUMNS, source_partition_crossover
from decimal import Decimal
from pathlib import Path
from datasets.preprocessing.omg.metadata import read_partition, load_availability
from datasets.preprocessing.omg.sequences import enrich
from datasets.preprocessing.omg.validation import validate


def save_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,lineterminator='\n',extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')


def run(root: Path, reports: Path) -> dict:
    inputs = [('train',root/'omg_TrainVideos.csv'),('validation',root/'omg_ValidationVideos.csv')]
    for _, path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    rows = [row for partition,path in inputs for row in read_partition(path,partition)]
    availability = load_availability(reports/'omg_video_availability.csv')
    for row in rows:
        row['availability_status'] = availability.get((row['source_id'],row['sequence_id']),'unknown')
    rows, groups = enrich(rows)
    issues, summary = validate(rows)
    summary['available_partition_files'] = [p.name for _,p in inputs]
    summary['availability_join_matched_rows'] = sum(r['availability_status'] != 'unknown' for r in rows)
    summary['largest_sequence_utterances'] = max((g['utterances'] for g in groups),default=0)
    report_columns = list(rows[0]) if rows else []
    reports.mkdir(parents=True,exist_ok=True)
    save_csv(reports/'omg_canonical_metadata.csv',rows,report_columns)
    save_csv(reports/'omg_sequence_summary.csv',groups,list(groups[0]) if groups else [])
    save_csv(reports/'omg_validation_issues.csv',issues,
             ['severity','code','partition','source_id','sequence_id','sample_id','detail'])
    crossover = source_partition_crossover(rows)
    save_csv(reports/'omg_source_partition_crossover.csv', crossover, CROSSOVER_COLUMNS)
    summary['cross_partition_source_count'] = len(crossover)
    summary['cross_partition_sources_with_interval_overlap'] = sum(
        int(r['cross_partition_interval_pairs_overlapping']) > 0 for r in crossover
    )
    summary['cross_partition_shared_sequence_id_sources'] = sum(
        bool(r['shared_sequence_ids']) for r in crossover
    )
    by_source = defaultdict(list)
    for row in rows:
        by_source[row['source_id']].append(row)
    largest = sorted(by_source.items(), key=lambda item:(-len(item[1]), item[0]))
    largest_summary = []
    for sid, bucket in largest[:1]:
        counts = defaultdict(int)
        for row in bucket:
            counts[(row['partition'], row['sequence_id'])] += 1
        largest_summary.append({
            'source_id': sid,
            'source_rows': len(bucket),
            'sequence_counts': [
                {'partition': partition, 'sequence_id': seq, 'rows': count}
                for (partition, seq), count in sorted(counts.items())
            ],
            'interpretation': 'Source-level aggregation; not one OMG sequence',
        })
    save_json(reports/'omg_largest_source_summary.json', {
        'largest_source_group': largest_summary,
        'note': 'Source-level count is not a single OMG sequence length.'
    })
    save_json(reports/'omg_canonicalization_summary.json',summary)
    return summary


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--reports-dir',type=Path,default=Path('reports'))
    parser.add_argument('--require-source-independent',action='store_true',
                        help='Exit nonzero if a source exists in both train and validation')
    args=parser.parse_args()
    summary=run(args.dataset_root,args.reports_dir)
    print(json.dumps(summary,indent=2))
    if summary['error_count'] or (args.require_source_independent and summary['cross_partition_source_count']):
        sys.exit(2)

if __name__ == '__main__':
    main()
