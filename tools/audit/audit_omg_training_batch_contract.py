"""Exhaustive OMG development DataLoader target-alignment audit."""

from __future__ import annotations

import argparse
import json
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.loaders.omg_native_va_window_dataset import (
    OMGNativeVAWindowDataset,
)
from datasets.adapters.omg_training_batch import omg_training_collate


def audit_partition(window_dir, partition, batch_size):
    dataset = OMGNativeVAWindowDataset(
        window_dir, partition, verify_hashes=True
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_training_collate,
    )

    checked = 0
    batches = 0
    missing = {"video": 0, "audio": 0, "text": 0}

    for batch in loader:
        B = batch["modalities"]["video"].shape[0]

        assert not batch["continuous_labels"]
        assert not batch["discrete_labels"]

        for name in ("valence", "arousal"):
            rec = batch["recognition_targets"]["continuous"][name]
            fore = batch["forecast_targets"]["continuous"][name]

            assert rec.shape == (B,)
            assert fore.shape == (B, 10)
            assert torch.isfinite(rec).all()
            assert torch.isfinite(fore).all()

        for name in missing:
            mask = batch["modality_masks"][name]
            assert mask.shape == (B, 10)
            missing[name] += int((~mask).sum().item())

        checked += B
        batches += 1

    assert checked == len(dataset)

    return {
        "partition": partition,
        "windows": checked,
        "batches": batches,
        "recognition_target_shape_per_dimension": "[B]",
        "forecast_target_shape_per_dimension": "[B,10]",
        "missing_observation_positions": missing,
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    report = {
        "audit": "omg_development_training_batch_contract",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "window_dir": str(args.window_dir.resolve()),
        "recognition_policy": "last_observed_history_step",
        "forecast_policy": "full_native_future_horizon",
        "ground_truth_VA_predictor_history": False,
        "test_partition_accessed": False,
        "full_training_approved": False,
    }

    try:
        partitions = [
            audit_partition(args.window_dir, partition, args.batch_size)
            for partition in ("train", "validation")
        ]

        assert partitions[0]["windows"] == 1517
        assert partitions[1]["windows"] == 345

        report.update({
            "status": "PASS",
            "partitions": partitions,
        })
    except Exception as exc:
        report.update({
            "status": "BLOCKED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
