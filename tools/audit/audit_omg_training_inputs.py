
"""Audit OMG development window loading and CASE-batch adaptation.

Read-only with respect to the input dataset.
This is an integration audit, not benchmark approval.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.adapters.omg_to_case_batch import omg_case_collate
from datasets.loaders.omg_native_va_window_dataset import (
    OMGNativeVAWindowDataset,
)

DIMS = {"video": 512, "audio": 768, "text": 384}


def audit_partition(window_dir: Path, partition: str, batch_size: int):
    dataset = OMGNativeVAWindowDataset(
        window_dir, partition, verify_hashes=True
    )

    assert len(dataset) > 0
    assert dataset.T == 10 and dataset.H == 10
    assert dataset.feature_dims == DIMS

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_case_collate,
    )

    checked = 0
    missing_counts = {m: 0 for m in DIMS}
    observed_counts = {m: 0 for m in DIMS}

    for batch in loader:
        masks = batch["modality_masks"]
        features = batch["modalities"]

        assert set(masks) == set(DIMS)
        assert set(features) == set(DIMS)

        current = next(iter(masks.values())).shape[0]

        for modality, dimension in DIMS.items():
            mask = masks[modality]
            x = features[modality]

            assert mask.shape == (current, dataset.T)
            assert mask.dtype == torch.bool
            assert x.shape == (current, dataset.T, dimension)
            assert torch.isfinite(x).all()
            assert torch.all(x[~mask] == 0)

            missing_counts[modality] += (~mask).sum().item()
            observed_counts[modality] += mask.sum().item()

        assert "recognition_targets" in batch
        assert "forecast_targets" in batch
        checked += current

    assert checked == len(dataset)

    return {
        "partition": partition,
        "windows": checked,
        "T": dataset.T,
        "H": dataset.H,
        "feature_dims": DIMS,
        "observed_history_positions": observed_counts,
        "missing_history_positions": missing_counts,
        "adapter_validation": "PASS",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    root = args.window_dir.resolve(strict=True)

    results = [
        audit_partition(root, partition, args.batch_size)
        for partition in ("train", "validation")
    ]

    assert results[0]["windows"] == 1517
    assert results[1]["windows"] == 345

    report = {
        "audit": "omg_development_training_input_adapter",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "window_dir": str(root),
        "status": "PASS",
        "benchmark_approval": False,
        "model_forward_validated": False,
        "partitions": results,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
