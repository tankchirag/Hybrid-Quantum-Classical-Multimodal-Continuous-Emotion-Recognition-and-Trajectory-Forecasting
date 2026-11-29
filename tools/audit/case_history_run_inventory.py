#!/usr/bin/env python3
"""Inventory CASE history-conditioning experiments.

Reads existing run configuration, summary and training-history JSON files.
Does not read NPZ datasets, model checkpoints or sealed test data.

Outputs
-------
- CSV table of discovered experiments.
- JSON record containing the full extracted experiment metadata.

Usage
-----
python tools/audit/case_history_run_inventory.py
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RUN_ROOT = Path("runs")
OUTPUT_DIR = Path("runs/case_history_audit/20261128")

EXPERIMENT_DIRS = (
    "case_b1",
    "case_b2",
    "case_b3",
    "case_qsal",
    "case_b2_grouped_cv",
    "case_b2_fixed_mse_full",
    "case_b2_fixed_mse_stability",
    "case_four_method_cv",
)

FIELDS = (
    "run",
    "history_enabled",
    "history_encoder_enabled",
    "history_source",
    "future_inference_source",
    "history_ratio",
    "history_dim",
    "history_injection",
    "epochs_configured",
    "best_epoch",
    "best_validation_loss",
    "seed",
    "config_available",
    "summary_available",
    "notes",
)


def read_json(path: Path) -> Any:
    """Read JSON without changing source files."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {"_read_error": str(exc)}


def nested(data: Any, *keys: str) -> Any:
    """Return a nested value from a dictionary, or None."""
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def infer_metric(
    summary: Any,
    history: Any,
) -> tuple[Any, Any]:
    """Extract metrics conservatively without guessing a schema."""
    if isinstance(summary, dict):
        for key in ("best_validation_loss", "best_val_loss",
                    "best_val_total", "best_val_combined_mse"):
            if isinstance(summary.get(key), (int, float)):
                return summary.get("best_epoch"), summary[key]

    # Do not assume that all historical history.json files share
    # the same metric definition or structure.
    return None, None


def inspect_run(config_path: Path) -> dict[str, Any]:
    """Extract the history configuration associated with one run."""
    run_dir = config_path.parent
    config = read_json(config_path)
    summary = read_json(run_dir / "summary.json")
    history = read_json(run_dir / "history.json")

    epoch, value = infer_metric(summary, history)

    h = nested(config, "history") or {}
    he = nested(config, "history_encoder") or {}

    notes = []
    if h.get("enabled") and he.get("enabled"):
        notes.append("History branch configured ON")
    if h.get("enabled") is False and he.get("enabled") is False:
        notes.append("History branch configured OFF")
    if not isinstance(summary, dict):
        notes.append("No summary.json")
    notes.append("Metrics not cross-run comparable without protocol audit")

    return {
        "run": str(run_dir),
        "history_enabled": h.get("enabled"),
        "history_encoder_enabled": he.get("enabled"),
        "history_source": h.get("source"),
        "future_inference_source": h.get("future_inference_source"),
        "history_ratio": he.get("ratio"),
        "history_dim": he.get("hidden_dim"),
        "history_injection": he.get("injection_point"),
        "epochs_configured": nested(config, "training", "epochs"),
        "best_epoch": epoch,
        "best_validation_loss": value,
        "seed": nested(config, "runtime", "seed"),
        "config_available": True,
        "summary_available": isinstance(summary, dict),
        "notes": "; ".join(notes),
    }


def main() -> None:
    """Find historical run configurations and export an inventory."""
    records = []

    for directory in EXPERIMENT_DIRS:
        root = RUN_ROOT / directory
        if not root.exists():
            continue

        for path in sorted(root.rglob("config_used.json")):
            records.append(inspect_run(path))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "history_experiment_inventory.csv"
    json_path = OUTPUT_DIR / "history_experiment_inventory.json"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)

    document = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_count": len(records),
        "metric_comparability_verified": False,
        "records": records,
    }

    json_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Experiments found: {len(records)}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("\nHISTORY CONFIGURATION INVENTORY")
    print("-" * 95)

    for r in records:
        print(
            f"{r['run'][-55:]:55s} "
            f"history={str(r['history_encoder_enabled']):5s} "
            f"ratio={str(r['history_ratio']):5s} "
            f"val={r['best_validation_loss']}"
        )


if __name__ == "__main__":
    main()
