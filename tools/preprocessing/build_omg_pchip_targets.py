"""CLI: reconstruct retrospective OMG VA targets from canonical annotations."""
import argparse
import json
import math
from pathlib import Path

import yaml

from datasets.preprocessing.omg.trajectory_reconstruction import reconstruct


DEFAULT_CONFIG = Path("configs/datasets/omg.yaml")


def load_config(path: Path) -> float:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("dataset", {}).get("name") != "omg_emotion":
        raise ValueError("Config must describe dataset.name = omg_emotion")
    temporal = config.get("temporal")
    if not isinstance(temporal, dict):
        raise ValueError("Config must contain a temporal mapping")
    frequency_hz = temporal.get("frequency_hz")
    if (isinstance(frequency_hz, bool) or not isinstance(frequency_hz, (int, float))
            or not math.isfinite(frequency_hz) or frequency_hz <= 0):
        raise ValueError("temporal.frequency_hz must be positive and finite")
    reconstruction = config.get("reconstruction")
    if not isinstance(reconstruction, dict) or (
        reconstruction.get("interpolation") != "pchip"
        or reconstruction.get("anchors") != "utterance_midpoints"
        or reconstruction.get("extrapolate") is not False
        or reconstruction.get("grouping") != ["partition", "sequence_id"]
    ):
        raise ValueError("Unsupported reconstruction policy; this implementation requires PCHIP midpoint anchors, no extrapolation and partition/sequence grouping")
    return float(frequency_hz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-csv", type=Path, default=Path("reports/omg_canonical_metadata.csv"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        frequency_hz = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(json.dumps(reconstruct(args.canonical_csv, args.reports_dir, frequency_hz=frequency_hz), indent=2))


if __name__ == "__main__":
    main()
