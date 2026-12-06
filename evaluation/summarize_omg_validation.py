"""Summarize global OMG development validation metrics."""

import csv
import json
from pathlib import Path

root = Path("reports/omg_validation_v1")
methods = ("b1", "b2", "b3", "qsal")
rows = []

for method in methods:
    path = root / f"{method}_validation.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation report: {path}")

    report = json.loads(path.read_text(encoding="utf-8"))

    if report["status"] != "DEVELOPMENT_VALIDATION_EVALUATED":
        raise RuntimeError(f"{method}: unsuccessful evaluation")

    if report["windows_evaluated"] != 345:
        raise RuntimeError(f"{method}: incomplete validation")

    for task in ("recognition", "forecasting"):
        for label in ("valence", "arousal"):
            m = report["metrics"][task][label]

            rows.append({
                "method": method,
                "best_epoch": report["checkpoint_epoch"],
                "task": task,
                "label": label,
                "n": m["n"],
                "ccc": m["ccc"],
                "pcc": m["pcc"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "mse": m["mse"],
                "prediction_std": m["prediction_std"],
                "target_std": m["target_std"],
            })

fields = list(rows[0].keys())
output = root / "four_model_comparison.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("=== OMG PHASE 2 DEVELOPMENT VALIDATION ===")

for task in ("recognition", "forecasting"):
    print(f"\n{task.upper()}")
    print(
        f"{'Model':<8} {'Label':<9} "
        f"{'CCC':>9} {'PCC':>9} "
        f"{'RMSE':>9} {'MAE':>9}"
    )

    for row in rows:
        if row["task"] != task:
            continue

        def fmt(value):
            return f"{value:.4f}" if value is not None else "undefined"

        print(
            f"{row['method'].upper():<8} "
            f"{row['label']:<9} "
            f"{fmt(row['ccc']):>9} "
            f"{fmt(row['pcc']):>9} "
            f"{fmt(row['rmse']):>9} "
            f"{fmt(row['mae']):>9}"
        )

print("\nSaved:", output)
