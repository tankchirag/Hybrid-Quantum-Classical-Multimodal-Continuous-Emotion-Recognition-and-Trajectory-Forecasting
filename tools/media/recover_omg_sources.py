"""Plan and optionally download OMG YouTube source videos, once per source ID.

Usage (from repo root):
    python -m tools.media.recover_omg_sources --canonical-csv reports/omg_canonical_metadata.csv --media-root D:/Datasets/OMG_media --reports-dir reports
    python -m tools.media.recover_omg_sources --canonical-csv reports/omg_canonical_metadata.csv --media-root D:/Datasets/OMG_media --reports-dir reports --execute --limit 2
"""
import argparse
import json
from pathlib import Path
from datasets.preprocessing.omg.media_recovery import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canonical-csv', type=Path, default=Path('reports/omg_canonical_metadata.csv'))
    p.add_argument('--media-root', type=Path, required=True)
    p.add_argument('--reports-dir', type=Path, default=Path('reports'))
    p.add_argument('--execute', action='store_true', help='Opt in to real network downloads')
    p.add_argument('--limit', type=int, default=0, help='Maximum download attempts in this run; 0 = all')
    p.add_argument('--retry-failures', action='store_true', help='Retry previously failed sources')
    args = p.parse_args()
    result = run(args.canonical_csv, args.media_root, args.reports_dir,
                 execute=args.execute, limit=args.limit, retry_failures=args.retry_failures)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
