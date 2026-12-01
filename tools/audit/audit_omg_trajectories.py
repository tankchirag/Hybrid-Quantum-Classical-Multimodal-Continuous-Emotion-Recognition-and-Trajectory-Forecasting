"""CLI for read-only OMG reconstructed-target quality and temporal feasibility audit."""
import argparse
import json
import math
from pathlib import Path

import yaml

from datasets.audit.omg_trajectory_quality import audit


DEFAULT_CONFIG = Path("configs/datasets/omg.yaml")


def load_config(path: Path) -> tuple[float, float, list[dict]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("dataset", {}).get("name") != "omg_emotion":
        raise ValueError("Config must describe dataset.name = omg_emotion")
    temporal = config.get("temporal")
    quality = config.get("trajectory_audit")
    if not isinstance(temporal, dict) or not isinstance(quality, dict):
        raise ValueError("Config must contain temporal and trajectory_audit mappings")
    frequency_hz = temporal.get("frequency_hz")
    gap_threshold = quality.get("gap_threshold_seconds")
    for key, value in (("temporal.frequency_hz", frequency_hz),
                       ("trajectory_audit.gap_threshold_seconds", gap_threshold)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite")
    candidates = quality.get("diagnostic_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("trajectory_audit.diagnostic_candidates must be a non-empty list")
    # The audit implementation validates each candidate's fields and values.
    return float(frequency_hz), float(gap_threshold), candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--canonical-csv", type=Path, default=Path("reports/omg_canonical_metadata.csv"))
    parser.add_argument("--targets-csv", type=Path, default=Path("reports/omg_pchip_2hz_targets.csv"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    try:
        frequency_hz, gap_threshold_seconds, candidates = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    result = audit(args.canonical_csv, args.targets_csv, args.reports_dir,
                   frequency_hz=frequency_hz, gap_threshold_seconds=gap_threshold_seconds,
                   candidates=candidates)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
