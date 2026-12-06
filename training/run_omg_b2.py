"""Run OMG B2 training using the existing unified Trainer."""

import argparse
import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from datasets.adapters.omg_training_batch import omg_training_collate
from models.wrappers.baseline_b2 import BaselineB2
from training.trainer import Trainer
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    assert_optimizer_complete,
)


def as_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(
            **{key: as_namespace(value) for key, value in obj.items()}
        )
    if isinstance(obj, list):
        return [as_namespace(value) for value in obj]
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-train-batches", type=int, default=2)
    parser.add_argument("--max-val-batches", type=int, default=1)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    assert cfg["dataset"]["test_split"] is None
    assert cfg["history"]["enabled"] is False
    assert cfg["history_encoder"]["enabled"] is False
    assert cfg["omg_development"]["K_input"] == 0
    assert cfg["forecasting"]["horizon"] == 10
    assert cfg["model"]["feature_input_mode"] == "pretrained_cached"

    seed = int(cfg["runtime"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device, flush=True)

    train_ds = OMGNativeVAWindowDataset(
        args.window_dir, "train", verify_hashes=True
    )
    val_ds = OMGNativeVAWindowDataset(
        args.window_dir, "validation", verify_hashes=True
    )

    batch_size = int(cfg["training"]["batch_size"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=omg_training_collate,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=omg_training_collate,
        num_workers=0,
    )

    model = BaselineB2(as_namespace(cfg)).to(device)

    # Initialize lazy B2 layers BEFORE optimizer construction.
    example_batch = next(iter(val_loader))
    example_batch = {
        key: (
            {name: tensor.to(device) for name, tensor in value.items()}
            if key in ("modalities", "modality_masks")
            else value
        )
        for key, value in example_batch.items()
    }

    initialize_model_parameters(model, example_batch)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )

    coverage = assert_optimizer_complete(model, optimizer)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        use_tqdm=False,
        patience=int(cfg["training"]["patience"]),
        gradient_clip=float(cfg["training"]["gradient_clip"]),
        alpha=float(cfg["loss"]["alpha"]),
        recognition_weight=float(cfg["loss"]["recognition_weight"]),
        forecast_weight=float(cfg["loss"]["forecast_weight"]),
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )

    print("=== ACTUAL TRAINING ===", flush=True)
    train_stats = trainer.train_one_epoch(
        train_loader, epoch=1, total_epochs=1
    )

    print("=== ACTUAL VALIDATION ===", flush=True)
    val_stats = trainer.eval_one_epoch(
        val_loader, epoch=1, total_epochs=1
    )

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = run_dir / "pilot_last.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": 1,
        "config": cfg,
        "train_stats": train_stats,
        "val_stats": val_stats,
    }, checkpoint)

    report = {
        "stage": "bounded_omg_b2_training_pilot",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "config_sha256": hashlib.sha256(
            args.config.read_bytes()
        ).hexdigest(),
        "device": str(device),
        "train_windows": len(train_ds),
        "validation_windows": len(val_ds),
        "epochs": 1,
        "training_batch_limit": args.max_train_batches,
        "validation_batch_limit": args.max_val_batches,
        "train": train_stats,
        "validation": val_stats,
        "optimizer_complete": coverage["complete"],
        "checkpoint": str(checkpoint),
        "status": "BOUNDED_TRAINING_COMPLETED",
        "full_benchmark": False,
    }

    output = run_dir / "pilot_result.json"
    output.write_text(
        json.dumps(report, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
