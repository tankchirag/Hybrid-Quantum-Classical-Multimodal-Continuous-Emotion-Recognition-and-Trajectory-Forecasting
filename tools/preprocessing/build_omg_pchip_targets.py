"""CLI: reconstruct 2 Hz retrospective VA targets from OMG canonical metadata."""
import argparse
import json
import math
import yaml
from pathlib import Path
from datasets.preprocessing.omg.trajectory_reconstruction import reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-csv", type=Path, default=Path("reports/omg_canonical_metadata.csv"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/omg_trajectory.yaml"))
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or not isinstance(config.get("temporal"), dict):
        parser.error("Config must contain a temporal mapping")
    frequency_hz = config["temporal"].get("frequency_hz")
    if isinstance(frequency_hz, bool) or not isinstance(frequency_hz, (int, float)) or not math.isfinite(frequency_hz) or frequency_hz <= 0:
        parser.error("temporal.frequency_hz must be a positive finite number")
    print(json.dumps(reconstruct(args.canonical_csv, args.reports_dir, frequency_hz=frequency_hz), indent=2))


if __name__ == "__main__":
    main()
