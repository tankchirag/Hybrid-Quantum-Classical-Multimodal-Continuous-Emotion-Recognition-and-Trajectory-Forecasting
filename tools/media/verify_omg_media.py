"""CLI: inspect recovered OMG source A/V files without modifying source media.

python -m tools.media.verify_omg_media --canonical-csv reports/omg_canonical_metadata.csv --media-root D:/Datasets/OMG_media --reports-dir reports
"""
import argparse
import json
from pathlib import Path

from datasets.preprocessing.omg.media_verification import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-csv", required=True, type=Path)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--reports-dir", default="reports", type=Path)
    parser.add_argument("--decode-seconds", type=float, default=5.0)
    args = parser.parse_args()
    print(json.dumps(verify(args.canonical_csv, args.media_root, args.reports_dir,
                            decode_seconds=args.decode_seconds), indent=2))


if __name__ == "__main__":
    main()
