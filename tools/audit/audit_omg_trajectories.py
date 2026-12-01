"""CLI for read-only OMG reconstructed-target quality and temporal feasibility audit."""
import argparse
import json
from pathlib import Path

import yaml

from datasets.audit.omg_trajectory_quality import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/omg_trajectory_audit.yaml"))
    parser.add_argument("--canonical-csv", type=Path, default=Path("reports/omg_canonical_metadata.csv"))
    parser.add_argument("--targets-csv", type=Path, default=Path("reports/omg_pchip_2hz_targets.csv"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Audit configuration must be a mapping")
    result = audit(args.canonical_csv, args.targets_csv, args.reports_dir,
                   frequency_hz=config["frequency_hz"],
                   gap_threshold_seconds=config["gap_threshold_seconds"],
                   candidates=config["diagnostic_candidates"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
