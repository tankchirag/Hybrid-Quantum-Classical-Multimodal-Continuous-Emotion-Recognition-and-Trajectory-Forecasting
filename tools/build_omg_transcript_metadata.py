"""Enrich canonical train/validation OMG metadata with identity-joined transcripts.

Usage:
 python -m tools.build_omg_transcript_metadata --dataset-root D:/Datasets/OMG --reports-dir reports
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from datasets.preprocessing.omg.transcripts import enrich_transcripts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--reports-dir', type=Path, default=Path('reports'))
    args = parser.parse_args()
    summary = enrich_transcripts(
        args.reports_dir / 'omg_canonical_metadata.csv', args.dataset_root,
        args.reports_dir / 'omg_canonical_metadata_with_transcripts.csv',
        args.reports_dir / 'omg_transcript_join_summary.json',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
