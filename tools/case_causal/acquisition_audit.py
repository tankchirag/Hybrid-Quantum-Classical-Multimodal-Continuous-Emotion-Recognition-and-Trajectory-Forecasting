"""Inventory explicitly supplied CASE development prerequisites without opening raw data."""
import argparse
import json
from pathlib import Path

from tools.case_causal.information import SUBJECTS, digest, manifest_groups, write_json


def inventory(v2_root, candidates, acquisition):
    manifests = {}
    for split in SUBJECTS:
        path, groups = manifest_groups(v2_root, split)
        manifests[split] = {
            "sha256": digest(path), "subject_video_pairs": len(groups),
            "candidate_windows": sum(map(len, groups.values())),
        }
    raw = []
    for path in candidates:
        present = sum((path / "physiological" / f"sub{s}_DAQ.txt").is_file() for s in range(1, 26))
        raw.append({"candidate_root_name": path.name, "development_daq_paths_present": present})
    present = acquisition is not None and acquisition.is_file()
    return {
        "status": "needs_provenance_review" if present else "blocked",
        "raw_recordings_opened": False, "sealed_subject_paths_checked": False,
        "candidate_raw_locations": raw, "trusted_acquisition_manifest_supplied": present,
        "legacy_sources": manifests,
        "legacy_timestamps": "derived 2 Hz frame ends on the retrospective aligned timeline",
        "raw_timestamp_units_expected_by_existing_calibration": "seconds converted to milliseconds",
        "raw_timestamp_units_verified_from_source_recordings": False,
        "missing_or_unverified": [
            "development DAQ files for the exact historical recordings and original DAQ clock",
            "each participant/video acquisition start and end on the same DAQ clock",
            "provenance for online availability of boundaries; retrospective labels are insufficient",
            "timestamp synchronization and correspondence to the matched target/tick archives",
        ],
        "not_executed": ["real support-age scan", "coverage under maximum support age",
                         "causal dataset export", "paired real normalization and resampling shifts"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--raw-candidate", type=Path, action="append", default=[])
    parser.add_argument("--acquisition", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, inventory(args.v2_root, args.raw_candidate, args.acquisition))


if __name__ == "__main__":
    main()
