"""Evaluate saved OMG best checkpoints on internal validation data.

Global window-level recognition and forecasting metrics, including
per-horizon forecasting. Does not access the sealed test partition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from datasets.adapters.omg_training_batch import omg_training_collate
from models.wrappers.baseline_b1 import BaselineB1
from models.wrappers.baseline_b2 import BaselineB2
from models.wrappers.baseline_b3 import BaselineB3
from models.wrappers.qsal import QSAL
from training.losses import UnifiedMultiTaskLoss
from training.omg_optimizer_safety import initialize_model_parameters

MODELS = {
    "b1": BaselineB1,
    "b2": BaselineB2,
    "b3": BaselineB3,
    "qsal": QSAL,
}

LABELS = ("valence", "arousal")


def ns(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [ns(v) for v in value]
    return value


def move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move(v, device) for v in value)
    return value


def metrics(prediction, target):
    p = np.asarray(prediction, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)

    if p.shape != y.shape or p.size == 0:
        raise ValueError("Invalid prediction/target shapes")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite predictions or targets")

    diff = p - y
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    pred_mean = float(p.mean())
    target_mean = float(y.mean())
    pred_var = float(np.mean((p - pred_mean) ** 2))
    target_var = float(np.mean((y - target_mean) ** 2))
    covariance = float(
        np.mean((p - pred_mean) * (y - target_mean))
    )

    ccc_denominator = (
        pred_var + target_var + (pred_mean - target_mean) ** 2
    )
    ccc = (
        2.0 * covariance / ccc_denominator
        if ccc_denominator > 1e-12
        else None
    )

    pcc = (
        covariance / math.sqrt(pred_var * target_var)
        if pred_var > 1e-12 and target_var > 1e-12
        else None
    )

    return {
        "n": int(p.size),
        "ccc": ccc,
        "pcc": pcc,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae,
        "prediction_mean": pred_mean,
        "target_mean": target_mean,
        "prediction_std": math.sqrt(pred_var),
        "target_std": math.sqrt(target_var),
    }


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=MODELS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(2026)

    config_path = args.config.resolve(strict=True)
    checkpoint_path = args.checkpoint.resolve(strict=True)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if cfg["dataset"]["test_split"] is not None:
        raise RuntimeError("Held-out test access forbidden")
    if cfg["history"]["enabled"] or cfg["history_encoder"]["enabled"]:
        raise RuntimeError("Ground-truth VA history must be disabled")
    if cfg["omg_development"]["K_input"] != 0:
        raise RuntimeError("K_input must be zero")
    if cfg["forecasting"]["horizon"] != 10:
        raise RuntimeError("Unexpected forecasting horizon")
    if cfg["model"]["feature_input_mode"] != "pretrained_cached":
        raise RuntimeError("Expected cached feature input mode")

    expected_experiment = f"omg_{args.method}_gpu_dev_v1"
    if cfg["experiment"]["name"] != expected_experiment:
        raise RuntimeError("Experiment/configuration mismatch")

    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    window_dir = args.window_dir.resolve(strict=True)
    dataset = OMGNativeVAWindowDataset(
        window_dir, "validation", verify_hashes=True
    )
    if len(dataset) != 345:
        raise RuntimeError(
            f"Expected 345 validation windows, found {len(dataset)}"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_training_collate,
    )

    model = MODELS[args.method](ns(cfg)).to(device)

    # The B2 fusion projection is created lazily. Initialize before
    # loading the checkpoint; safe for the other model wrappers too.
    example_batch = move(next(iter(loader)), device)
    initialize_model_parameters(model, example_batch)

    # Load only the checkpoint created by our own training runner.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if checkpoint.get("config_sha256") != config_hash:
        raise RuntimeError("Checkpoint/configuration hash mismatch")
    if checkpoint.get("window_dir") != str(window_dir):
        raise RuntimeError("Checkpoint/dataset mismatch")

    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    criterion = UnifiedMultiTaskLoss(
        alpha=float(cfg["loss"]["alpha"]),
        recognition_weight=float(cfg["loss"]["recognition_weight"]),
        forecast_weight=float(cfg["loss"]["forecast_weight"]),
    )

    collected = {
        task: {
            label: {"prediction": [], "target": []}
            for label in LABELS
        }
        for task in ("recognition", "forecasting")
    }

    loss_sums = {
        "total_loss": 0.0,
        "recognition_loss": 0.0,
        "forecasting_loss": 0.0,
    }
    evaluated = 0

    with torch.inference_mode():
        for batch in loader:
            batch = move(batch, device)
            outputs = model(batch)

            losses = criterion(
                outputs=outputs,
                recognition_targets=batch["recognition_targets"],
                forecast_targets=batch["forecast_targets"],
            )

            B = batch["modalities"]["video"].shape[0]

            for loss_name in loss_sums:
                value = float(losses[loss_name].item())
                if not math.isfinite(value):
                    raise RuntimeError(f"Nonfinite {loss_name}")
                loss_sums[loss_name] += value * B

            for task, target_key in (
                ("recognition", "recognition_targets"),
                ("forecasting", "forecast_targets"),
            ):
                for label in LABELS:
                    p = outputs[task]["continuous"][label]
                    y = batch[target_key]["continuous"][label]

                    expected = (
                        (B,) if task == "recognition" else (B, 10)
                    )
                    if tuple(p.shape) != expected:
                        raise ValueError(
                            f"{task}/{label}: prediction {tuple(p.shape)}"
                        )
                    if tuple(y.shape) != expected:
                        raise ValueError(
                            f"{task}/{label}: target {tuple(y.shape)}"
                        )

                    collected[task][label]["prediction"].append(
                        p.detach().cpu().numpy()
                    )
                    collected[task][label]["target"].append(
                        y.detach().cpu().numpy()
                    )

            evaluated += B

    if evaluated != len(dataset):
        raise RuntimeError("Incomplete validation evaluation")

    results = {}
    horizon_rows = []

    for task in ("recognition", "forecasting"):
        results[task] = {}

        for label in LABELS:
            entry = collected[task][label]
            p = np.concatenate(entry["prediction"], axis=0)
            y = np.concatenate(entry["target"], axis=0)

            results[task][label] = metrics(p, y)

            if task == "forecasting":
                results[task][label]["horizons"] = {}

                for horizon in range(p.shape[1]):
                    h_metrics = metrics(
                        p[:, horizon], y[:, horizon]
                    )
                    key = f"h{horizon + 1}"
                    results[task][label]["horizons"][key] = h_metrics
                    horizon_rows.append({
                        "method": args.method,
                        "label": label,
                        "horizon_step": horizon + 1,
                        "horizon_seconds": (horizon + 1) * 0.5,
                        **h_metrics,
                    })

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "status": "DEVELOPMENT_VALIDATION_EVALUATED",
        "method": args.method,
        "model_class": MODELS[args.method].__name__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get(
            "OMG_GIT_COMMIT", "unavailable"
        ),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "config": str(config_path),
        "config_sha256": config_hash,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "partition": "validation",
        "windows_evaluated": evaluated,
        "forecast_horizon": 10,
        "sample_interval_seconds": 0.5,
        "evaluation_unit": "overlapping_windows",
        "metric_aggregation": "global_micro_over_windows",
        "loss": {
            key: value / evaluated
            for key, value in loss_sums.items()
        },
        "metrics": results,
        "limitations": [
            "Overlapping windows are not independent samples",
            "Forecast pooled metrics count each window-horizon pair",
            "No sequence-level deduplication in this report",
            "No source-macro metric in this report",
            "Native utterance-level VA target reconstruction",
            "Single training seed; development validation only",
        ],
        "held_out_test_access": False,
    }

    result_path = output_dir / f"{args.method}_validation.json"
    csv_path = output_dir / f"{args.method}_horizons.csv"

    save_json(result_path, report)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "method", "label", "horizon_step", "horizon_seconds",
            "n", "ccc", "pcc", "mse", "rmse", "mae",
            "prediction_mean", "target_mean",
            "prediction_std", "target_std",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(horizon_rows)

    print(
        json.dumps({
            "status": report["status"],
            "method": args.method,
            "best_epoch": report["checkpoint_epoch"],
            "windows": evaluated,
            "loss": report["loss"],
            "recognition": {
                k: {m: v[m] for m in ("ccc", "rmse", "mae")}
                for k, v in results["recognition"].items()
            },
            "forecasting": {
                k: {m: v[m] for m in ("ccc", "rmse", "mae")}
                for k, v in results["forecasting"].items()
            },
            "report": str(result_path),
            "horizons_csv": str(csv_path),
        }, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
