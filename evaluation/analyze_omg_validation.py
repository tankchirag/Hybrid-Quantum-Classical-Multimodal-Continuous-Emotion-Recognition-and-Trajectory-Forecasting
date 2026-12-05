"""OMG Phase 2: training-mean baseline and horizon comparison.

Uses training labels to fit a trivial constant predictor.
Evaluates on development validation labels only.
Reads saved best-checkpoint evaluation CSV/JSON; no model retraining.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from datasets.adapters.omg_training_batch import omg_training_collate


METHODS = ("b1", "b2", "b3", "qsal")
LABELS = ("valence", "arousal")
ROOT = Path("reports/omg_validation_v1")
DATA = Path(
    "/hpc/faststorage/chandrayan/"
    "thesis_omg_phase2/datasets/"
    "omg_native_va_windows_full_dev_candidate_v2"
)


def scores(pred, target):
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)

    if p.shape != y.shape or p.size == 0:
        raise ValueError("Invalid prediction/target dimensions")

    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite prediction/target values")

    mse = float(np.mean((p - y) ** 2))
    mae = float(np.mean(np.abs(p - y)))

    pv = float(np.mean((p - p.mean()) ** 2))
    yv = float(np.mean((y - y.mean()) ** 2))
    cov = float(np.mean((p - p.mean()) * (y - y.mean())))

    denominator = pv + yv + float((p.mean() - y.mean()) ** 2)

    ccc = 2 * cov / denominator if denominator > 1e-12 else None
    pcc = cov / math.sqrt(pv * yv) if pv > 1e-12 and yv > 1e-12 else None

    return {
        "n": int(p.size),
        "ccc": ccc,
        "pcc": pcc,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae,
    }


def collect_targets(partition):
    ds = OMGNativeVAWindowDataset(
        DATA, partition, verify_hashes=True
    )

    loader = DataLoader(
        ds,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_training_collate,
    )

    arrays = {
        task: {label: [] for label in LABELS}
        for task in ("recognition", "forecasting")
    }

    for batch in loader:
        for task, key in (
            ("recognition", "recognition_targets"),
            ("forecasting", "forecast_targets"),
        ):
            for label in LABELS:
                arrays[task][label].append(
                    batch[key]["continuous"][label].numpy()
                )

    for task in arrays:
        for label in LABELS:
            arrays[task][label] = np.concatenate(
                arrays[task][label], axis=0
            )

    return arrays, len(ds)


def main():
    train, n_train = collect_targets("train")
    validation, n_val = collect_targets("validation")

    if (n_train, n_val) != (1517, 345):
        raise RuntimeError("Unexpected development partition sizes")

    report = {
        "status": "PASS",
        "scope": "Development validation; no held-out test",
        "baseline": "training_partition_mean",
        "train_windows": n_train,
        "validation_windows": n_val,
        "recognition": {},
        "forecasting": {},
        "horizon_baselines": {},
        "model_comparison": [],
    }

    for task in ("recognition", "forecasting"):
        for label in LABELS:
            y_train = train[task][label]
            y_val = validation[task][label]

            # Training-only mean; never fitted on validation labels.
            mean = float(y_train.mean())
            prediction = np.full_like(
                y_val, mean, dtype=np.float64
            )

            result = scores(prediction, y_val)

            report[task][label] = {
                "train_mean": mean,
                "validation_mean": float(y_val.mean()),
                "metrics": result,
            }

            if task == "forecasting":
                report["horizon_baselines"][label] = {}

                for h in range(10):
                    horizon_mean = float(y_train[:, h].mean())
                    horizon_prediction = np.full(
                        n_val, horizon_mean, dtype=np.float64
                    )

                    report["horizon_baselines"][label][f"h{h+1}"] = {
                        "train_mean": horizon_mean,
                        "metrics": scores(
                            horizon_prediction, y_val[:, h]
                        ),
                    }

    # Compare each trained checkpoint against the same
    # leakage-free training-mean baseline.
    for method in METHODS:
        path = ROOT / f"{method}_validation.json"
        saved = json.loads(path.read_text(encoding="utf-8"))

        if saved["status"] != "DEVELOPMENT_VALIDATION_EVALUATED":
            raise RuntimeError(f"Invalid model report: {method}")
        if saved["windows_evaluated"] != n_val:
            raise RuntimeError(f"Window mismatch: {method}")

        for task in ("recognition", "forecasting"):
            for label in LABELS:
                model = saved["metrics"][task][label]
                baseline = report[task][label]["metrics"]

                report["model_comparison"].append({
                    "method": method,
                    "task": task,
                    "label": label,
                    "model_ccc": model["ccc"],
                    "model_rmse": model["rmse"],
                    "model_mae": model["mae"],
                    "mean_baseline_ccc": baseline["ccc"],
                    "mean_baseline_rmse": baseline["rmse"],
                    "mean_baseline_mae": baseline["mae"],
                    "rmse_improvement": (
                        baseline["rmse"] - model["rmse"]
                    ),
                    "mae_improvement": (
                        baseline["mae"] - model["mae"]
                    ),
                })

    result_path = ROOT / "mean_baseline_analysis.json"
    result_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    csv_path = ROOT / "model_vs_mean_baseline.csv"
    rows = report["model_comparison"]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== MODEL VERSUS TRAINING-MEAN BASELINE ===")
    print("Positive RMSE improvement means model beats mean baseline.")
    print()

    print(
        f"{'Method':<7} {'Task':<12} {'Label':<9} "
        f"{'Model RMSE':>11} {'Mean RMSE':>11} "
        f"{'Improvement':>12}"
    )

    for row in rows:
        print(
            f"{row['method'].upper():<7} "
            f"{row['task']:<12} "
            f"{row['label']:<9} "
            f"{row['model_rmse']:>11.4f} "
            f"{row['mean_baseline_rmse']:>11.4f} "
            f"{row['rmse_improvement']:>12.4f}"
        )

    print("\n=== FORECASTING CCC ACROSS HORIZONS ===")

    for label in LABELS:
        print(f"\n{label.upper()}")
        print(
            f"{'Horizon':<10}"
            + "".join(f"{m.upper():>12}" for m in METHODS)
        )

        horizon_data = {}

        for method in METHODS:
            with (
                ROOT / f"{method}_horizons.csv"
            ).open(newline="", encoding="utf-8") as file:
                rows_csv = list(csv.DictReader(file))

            selected = {
                int(row["horizon_step"]): row
                for row in rows_csv
                if row["label"] == label
            }

            if set(selected) != set(range(1, 11)):
                raise RuntimeError(
                    f"Missing horizons: {method}, {label}"
                )

            horizon_data[method] = selected

        for h in range(1, 11):
            values = []
            for method in METHODS:
                raw = horizon_data[method][h]["ccc"]
                values.append(
                    f"{float(raw):>12.4f}"
                    if raw not in ("", "None")
                    else f"{'undefined':>12}"
                )

            print(f"{h * 0.5:>4.1f} sec   " + "".join(values))

    print("\nSaved:", result_path)
    print("Saved:", csv_path)
    print(
        "\nNote: overlapping-window metrics, single seed, "
        "development partition only."
    )


if __name__ == "__main__":
    main()
