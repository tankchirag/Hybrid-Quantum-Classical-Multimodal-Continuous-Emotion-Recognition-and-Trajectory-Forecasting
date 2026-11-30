"""Generate OMG per-utterance eligibility from canonical and verified source reports."""
import argparse
import json
from pathlib import Path

from datasets.preprocessing.omg.media_eligibility import build_eligibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-csv", type=Path, default=Path("reports/omg_canonical_metadata.csv"))
    parser.add_argument("--verification-csv", type=Path, default=Path("reports/omg_media_verification.csv"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    print(json.dumps(build_eligibility(args.canonical_csv, args.verification_csv, args.reports_dir), indent=2))


if __name__ == "__main__":
    main()
