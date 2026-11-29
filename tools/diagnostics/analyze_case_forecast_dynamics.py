#!/usr/bin/env python3
"""CASE-V1 future-emotion dynamics and reference-forecast diagnostics.

Purpose
-------
Characterize the 20-step VA forecasting task and evaluate deterministic
reference predictors, without training any model.

Data contract
-------------
NPZ label_history: [windows, 120, 2]
NPZ y:             [windows, 20, 2]
Channel order:      valence, arousal
Sampling:           2 Hz

Reference predictors
--------------------
1. lagged_persistence: repeat y_(t-1), permitted to H1.
2. lagged_linear: extrapolate the last observed VA increment.
3. current_persistence: repeat y_t, privileged diagnostic only.

Outputs
-------
- dynamics_summary.json
- dynamics_by_subject.csv
- dynamics_by_horizon.csv
- case_forecast_dynamics_experiment_report.md

All outputs are descriptive development-fold evidence.
No neural network, optimizer or sealed test dataset is accessed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


LABELS = ("valence", "arousal")
EXPECTED_HISTORY = 120
EXPECTED_HORIZON = 20


def sha256(path: Path) -> str:
    """Return SHA-256 of a file, using bounded-memory streaming."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fold(root: Path):
    """Load only files explicitly listed by a development-fold manifest.

    Returns
    -------
    history : ndarray [N, 120, 2]
    future : ndarray [N, 20, 2]
    subjects : ndarray [N]
    """
    manifest = root / "manifests" / "validation_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    histories = []
    futures = []
    subject_ids = []

    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) != 40:
        raise RuntimeError(f"Expected 40 validation files, found {len(rows)}")

    declared_subjects = {int(row["subject_id"]) for row in rows}
    if len(declared_subjects) != 5:
        raise RuntimeError("Expected exactly five validation participants")

    if any(s < 1 or s > 25 for s in declared_subjects):
        raise RuntimeError("Sealed test participant referenced")

    for row in rows:
        subject_id = int(row["subject_id"])
        path = root / "samples" / row["file_name"]

        if not path.is_file():
            raise FileNotFoundError(path)

        with np.load(path, allow_pickle=False) as archive:
            history = np.asarray(
                archive["label_history"], dtype=np.float64
            )
            future = np.asarray(archive["y"], dtype=np.float64)

            stored_subject = int(np.asarray(archive["subject_id"]).item())
            if stored_subject != subject_id:
                raise RuntimeError(
                    f"Subject mismatch in {path}: "
                    f"{stored_subject} != {subject_id}"
                )

        if history.ndim != 3 or history.shape[1:] != (
            EXPECTED_HISTORY, 2
        ):
            raise RuntimeError(f"Invalid history shape: {path}")

        if future.shape != (history.shape[0], EXPECTED_HORIZON, 2):
            raise RuntimeError(f"Invalid future shape: {path}")

        if not np.isfinite(history).all() or not np.isfinite(future).all():
            raise RuntimeError(f"Nonfinite annotations: {path}")

        histories.append(history)
        futures.append(future)
        subject_ids.extend([subject_id] * len(history))

    history = np.concatenate(histories)
    future = np.concatenate(futures)
    subjects = np.asarray(subject_ids, dtype=np.int64)

    if history.shape[0] != 7140:
        raise RuntimeError(
            f"Expected 7140 validation windows, got {len(history)}"
        )

    return history, future, subjects, manifest


def predictors(history: np.ndarray, future_shape: tuple):
    """Construct deterministic VA forecasts.

    Input time policy:
    - t-2 and t-1 are available to H1.
    - t is the recognition target and excluded from H1.
    """
    n, horizon, channels = future_shape
    if channels != 2 or horizon != EXPECTED_HORIZON:
        raise ValueError("Unexpected forecast dimensions")

    previous = history[:, -2, :]
    previous_previous = history[:, -3, :]
    current = history[:, -1, :]

    lagged_persistence = np.repeat(
        previous[:, None, :], horizon, axis=1
    )

    # Unclipped linear continuation of the last observed increment.
    # This is intentionally a simple, deterministic reference,
    # not an optimized or tuned forecasting model.
    increments = previous - previous_previous
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    lagged_linear = (
        previous[:, None, :]
        + (steps[None, :, None] + 1.0) * increments[:, None, :]
    )

    current_persistence = np.repeat(
        current[:, None, :], horizon, axis=1
    )

    return {
        "lagged_persistence": lagged_persistence,
        "lagged_linear": lagged_linear,
        "current_persistence_privileged": current_persistence,
    }


def mse(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean squared error on equally shaped arrays."""
    if pred.shape != truth.shape:
        raise ValueError("Prediction and target shapes differ")
    return float(np.mean(np.square(pred - truth)))


def movement_statistics(future: np.ndarray) -> dict:
    """Characterize consecutive-step and within-horizon true changes."""
    consecutive = np.diff(future, axis=1)
    from_first = future[:, 1:, :] - future[:, :1, :]
    endpoint = future[:, -1, :] - future[:, 0, :]

    results = {}

    for channel, label in enumerate(LABELS):
        consecutive_channel = consecutive[..., channel]
        from_first_channel = from_first[..., channel]
        endpoint_channel = endpoint[..., channel]

        results[label] = {
            "consecutive_delta_std": float(
                consecutive_channel.std()
            ),
            "consecutive_delta_mae": float(
                np.abs(consecutive_channel).mean()
            ),
            "within_horizon_delta_std": float(
                from_first_channel.std()
            ),
            "endpoint_change_mae": float(
                np.abs(endpoint_channel).mean()
            ),
            "endpoint_change_std": float(
                endpoint_channel.std()
            ),
            "endpoint_abs_change_gt_0_05_fraction": float(
                np.mean(np.abs(endpoint_channel) > 0.05)
            ),
            "endpoint_abs_change_gt_0_10_fraction": float(
                np.mean(np.abs(endpoint_channel) > 0.10)
            ),
        }

    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a nonempty collection of flat metric records."""
    if not rows:
        raise ValueError("Cannot write empty CSV")

    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument(
        "--fold-base",
        type=Path,
        default=Path("runs/case_b2_cv_folds/20261126"),
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_forecast_dynamics"),
    )
    args = parser.parse_args()

    root = args.fold_base / f"fold_{args.fold:02d}"
    history, future, subjects, manifest = load_fold(root)

    forecasts = predictors(history, future.shape)
    dynamics = movement_statistics(future)

    overall = {}
    for name, predictions in forecasts.items():
        overall[name] = {
            label: {
                "mse": mse(predictions[..., c], future[..., c]),
                "rmse": float(np.sqrt(
                    mse(predictions[..., c], future[..., c])
                )),
            }
            for c, label in enumerate(LABELS)
        }

    subject_rows = []
    for subject_id in sorted(set(subjects.tolist())):
        indices = subjects == subject_id
        target = future[indices]

        for name, predictions in forecasts.items():
            for c, label in enumerate(LABELS):
                subject_rows.append({
                    "fold": args.fold,
                    "subject_id": subject_id,
                    "n_windows": int(indices.sum()),
                    "predictor": name,
                    "label": label,
                    "forecast_mse": mse(
                        predictions[indices, :, c], target[..., c]
                    ),
                })

    horizon_rows = []
    for step in range(EXPECTED_HORIZON):
        for name, predictions in forecasts.items():
            for c, label in enumerate(LABELS):
                horizon_rows.append({
                    "fold": args.fold,
                    "step": step + 1,
                    "seconds_ahead": (step + 1) / 2.0,
                    "predictor": name,
                    "label": label,
                    "forecast_mse": mse(
                        predictions[:, step, c],
                        future[:, step, c],
                    ),
                })

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = (
        args.output_base
        / f"fold_{args.fold:02d}_{timestamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    summary = {
        "experiment": "CASE-V1 forecast dynamics characterization",
        "fold": args.fold,
        "validation_subject_ids": sorted(set(subjects.tolist())),
        "n_windows": int(len(future)),
        "sampling_hz": 2,
        "history_steps": 120,
        "forecast_steps": 20,
        "forecast_seconds": 10,
        "reference_metrics": overall,
        "ground_truth_dynamics": dynamics,
        "provenance": {
            "validation_manifest": str(manifest.resolve()),
            "validation_manifest_sha256": sha256(manifest),
            "source_file_sha256": sha256(Path(__file__)),
            "dataset_root": str(root.resolve()),
            "test_set_accessed": False,
        },
        "limitations": [
            "Development-only validation data",
            "Overlapping temporal windows are not independent",
            "Oracle reference predictors use annotated emotion history",
            "True-current persistence uses privileged recognition truth",
            "No model training or statistical significance testing",
        ],
    }

    (output / "dynamics_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    write_csv(output / "dynamics_by_subject.csv", subject_rows)
    write_csv(output / "dynamics_by_horizon.csv", horizon_rows)

    lines = [
        "# CASE-V1 — Forecast Dynamics Experiment Report",
        "",
        "## Protocol",
        "",
        f"- Development fold: {args.fold}",
        f"- Validation subjects: {summary['validation_subject_ids']}",
        f"- Validation windows: {len(future)}",
        "- Sampling frequency: 2 Hz",
        "- Forecast horizon: 20 steps (10 seconds)",
        "- No trained model evaluated in this experiment",
        "",
        "## Reference forecast MSE",
        "",
        "| Predictor | Valence MSE | Arousal MSE |",
        "|---|---:|---:|",
    ]

    for name, metrics in overall.items():
        lines.append(
            f"| {name} | "
            f"{metrics['valence']['mse']:.6f} | "
            f"{metrics['arousal']['mse']:.6f} |"
        )

    lines += [
        "",
        "## Ground-truth temporal dynamics",
        "",
        "| Measure | Valence | Arousal |",
        "|---|---:|---:|",
    ]

    keys = [
        "consecutive_delta_std",
        "consecutive_delta_mae",
        "within_horizon_delta_std",
        "endpoint_change_mae",
        "endpoint_change_std",
        "endpoint_abs_change_gt_0_05_fraction",
        "endpoint_abs_change_gt_0_10_fraction",
    ]

    for key in keys:
        lines.append(
            f"| {key} | "
            f"{dynamics['valence'][key]:.6f} | "
            f"{dynamics['arousal'][key]:.6f} |"
        )

    lines += [
        "",
        "## Interpretation limitations",
        "",
        "- Lagged persistence and linear extrapolation use annotated VA.",
        "- True-current persistence uses privileged recognition truth.",
        "- These are reference predictors, not deployed systems.",
        "- This report characterizes Fold 1; it cannot prove model skill.",
        "- Overlapping windows must not be treated as independent subjects.",
        "- No sealed test participant was accessed.",
        "",
        "## Reproducibility",
        "",
        f"- Manifest SHA256: `{sha256(manifest)}`",
        f"- Diagnostic source SHA256: `{sha256(Path(__file__))}`",
        "",
        "Detailed numerical records are in the accompanying JSON and CSV files.",
        "",
    ]

    report = output / "case_forecast_dynamics_experiment_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")

    print("DYNAMICS DIAGNOSTIC PASS")
    print("Output:", output)
    print("Windows:", len(future))
    print("Validation subjects:", sorted(set(subjects.tolist())))

    for name, metrics in overall.items():
        print(
            f"{name}: "
            f"V_MSE={metrics['valence']['mse']:.6f}, "
            f"A_MSE={metrics['arousal']['mse']:.6f}"
        )

    for label in LABELS:
        print(
            f"{label}: endpoint_change_std="
            f"{dynamics[label]['endpoint_change_std']:.6f}, "
            f"endpoint_abs_change_gt_0.10_fraction="
            f"{dynamics[label]['endpoint_abs_change_gt_0_10_fraction']:.4f}"
        )

    print("Report:", report)


if __name__ == "__main__":
    main()
