"""Prepare human review of Phase 2B-7 sampled audio/video content correspondence."""
import argparse
import json
from pathlib import Path

from datasets.preprocessing.omg.content_alignment_review import build_review_queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sampled-csv', type=Path, default=Path('reports/omg_media_timing_sampled_utterances.csv'))
    parser.add_argument('--enriched-csv', type=Path, default=Path('reports/omg_canonical_metadata_with_transcripts.csv'))
    parser.add_argument('--eligibility-csv', type=Path, default=Path('reports/omg_utterance_media_eligibility.csv'))
    parser.add_argument('--reports-dir', type=Path, default=Path('reports'))
    parser.add_argument('--decisions-csv', type=Path, default=None,
                        help='Optional, completed human decisions CSV; never inferred from automated decoding')
    args = parser.parse_args()
    print(json.dumps(build_review_queue(args.sampled_csv, args.enriched_csv,
                                        args.eligibility_csv, args.reports_dir,
                                        decisions_csv=args.decisions_csv), indent=2))


if __name__ == '__main__':
    main()
