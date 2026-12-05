"""Measured OMG training throughput for B1, B2, B3 and QSAL.

Actual cached OMG data, native VA targets, UnifiedMultiTaskLoss,
AdamW updates, configured quantum backend and real validation data.

Reports measured steps and projected full-data epoch duration.
Does not train a scientific checkpoint or access held-out test data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets.loaders.omg_native_va_window_dataset import (
    OMGNativeVAWindowDataset,
)
from datasets.adapters.omg_training_batch import omg_training_collate
from models.wrappers.baseline_b1 import BaselineB1
from models.wrappers.baseline_b2 import BaselineB2
from models.wrappers.baseline_b3 import BaselineB3
from models.wrappers.qsal import QSAL
from training.losses import UnifiedMultiTaskLoss
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    assert_optimizer_complete,
)

REGISTRY = {
    "b1": BaselineB1,
    "b2": BaselineB2,
    "b3": BaselineB3,
    "qsal": QSAL,
}


def ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [ns(v) for v in obj]
    return obj


def move(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move(v, device) for v in obj)
    return obj


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def summarize(values):
    data = sorted(values)
    return {
        "median_seconds": statistics.median(data),
        "mean_seconds": statistics.mean(data),
        "min_seconds": data[0],
        "max_seconds": data[-1],
        "samples": len(data),
    }


def run(args):
    config_path = Path(args.config).resolve(strict=True)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if args.model not in REGISTRY:
        raise ValueError(f"Unknown model: {args.model}")

    if cfg["dataset"]["test_split"] is not None:
        raise RuntimeError("Held-out test must remain disabled")

    if cfg["history"]["enabled"] or cfg["history_encoder"]["enabled"]:
        raise RuntimeError("This benchmark requires no VA history input")

    if cfg["omg_development"]["K_input"] != 0:
        raise RuntimeError("K_input must be zero")

    if cfg["forecasting"]["horizon"] != 10:
        raise RuntimeError("Unexpected forecasting horizon")

    if cfg["model"]["feature_input_mode"] != "pretrained_cached":
        raise RuntimeError("Expected cached pretrained features")

    if args.model == "b3":
        pqc = cfg["pqc"]
        if pqc["backend"] != "default.qubit" or (
            pqc["diff_method"] != "backprop"
        ):
            raise RuntimeError("B3 optimized backend not configured")

    if args.model == "qsal":
        qsal = cfg["qsal"]
        if qsal["backend"] != "default.qubit" or (
            qsal["diff_method"] != "backprop"
        ):
            raise RuntimeError("QSAL optimized backend not configured")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    device = torch.device("cuda")
    seed = int(cfg["runtime"]["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)

    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    if batch_size < 1:
        raise ValueError("Invalid batch size")

    window_dir = Path(args.window_dir).resolve(strict=True)

    train_ds = OMGNativeVAWindowDataset(
        window_dir, "train", verify_hashes=True
    )
    val_ds = OMGNativeVAWindowDataset(
        window_dir, "validation", verify_hashes=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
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

    model = REGISTRY[args.model](ns(cfg)).to(device)

    example = move(next(iter(train_loader)), device)

    # Materialize any lazy parameters BEFORE constructing optimizer.
    initialize_model_parameters(model, example)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )

    coverage = assert_optimizer_complete(model, optimizer)

    if not coverage["complete"]:
        raise RuntimeError("Incomplete optimizer registration")

    loss_fn = UnifiedMultiTaskLoss(
        alpha=float(cfg["loss"]["alpha"]),
        recognition_weight=float(cfg["loss"]["recognition_weight"]),
        forecast_weight=float(cfg["loss"]["forecast_weight"]),
    )

    gradient_clip = float(cfg["training"]["gradient_clip"])

    def loss_for(batch):
        output = model(batch)
        return loss_fn(
            outputs=output,
            recognition_targets=batch["recognition_targets"],
            forecast_targets=batch["forecast_targets"],
        )["total_loss"]

    def training_step(batch):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        loss = loss_for(batch)

        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip
        )
        optimizer.step()

        return float(loss.detach().item())

    def validation_step(batch):
        model.eval()
        with torch.no_grad():
            loss = loss_for(batch)

        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite validation loss")

        return float(loss.item())

    train_iterator = iter(train_loader)
    val_iterator = iter(val_loader)

    # Includes data fetching and CPU-to-GPU transfer in timed steps.
    def measured_train_step():
        nonlocal train_iterator
        sync()
        start = time.perf_counter()

        batch, train_iterator = next_batch(
            train_iterator, train_loader
        )
        batch = move(batch, device)
        value = training_step(batch)

        sync()
        return time.perf_counter() - start, value

    def measured_validation_step():
        nonlocal val_iterator
        sync()
        start = time.perf_counter()

        batch, val_iterator = next_batch(
            val_iterator, val_loader
        )
        batch = move(batch, device)
        value = validation_step(batch)

        sync()
        return time.perf_counter() - start, value

    print(
        f"MODEL={args.model} GPU={torch.cuda.get_device_name(0)} "
        f"BATCH={batch_size}",
        flush=True,
    )

    for i in range(args.warmup):
        elapsed, value = measured_train_step()
        print(
            f"TRAIN WARMUP {i+1}: {elapsed:.4f}s "
            f"loss={value:.5f}",
            flush=True,
        )

    train_times = []
    train_losses = []

    for i in range(args.repeats):
        elapsed, value = measured_train_step()
        train_times.append(elapsed)
        train_losses.append(value)
        print(
            f"TRAIN {i+1}/{args.repeats}: "
            f"{elapsed:.4f}s loss={value:.5f}",
            flush=True,
        )

    validation_times = []
    validation_losses = []

    for i in range(args.val_repeats):
        elapsed, value = measured_validation_step()
        validation_times.append(elapsed)
        validation_losses.append(value)
        print(
            f"VALIDATION {i+1}/{args.val_repeats}: "
            f"{elapsed:.4f}s loss={value:.5f}",
            flush=True,
        )

    n_train = len(train_loader)
    n_val = len(val_loader)

    train_stats = summarize(train_times)
    val_stats = summarize(validation_times)

    estimated_train = (
        n_train * train_stats["median_seconds"]
    )
    estimated_validation = (
        n_val * val_stats["median_seconds"]
    )

    epoch_seconds = estimated_train + estimated_validation

    projected_epochs = (
        args.project_epochs
        if args.project_epochs is not None
        else int(cfg["training"]["epochs"])
    )

    result = {
        "status": "PASS",
        "model": args.model,
        "method_class": REGISTRY[args.model].__name__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("OMG_GIT_COMMIT", "unavailable"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "config": str(config_path),
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": batch_size,
        "train_windows": len(train_ds),
        "validation_windows": len(val_ds),
        "train_batches_per_epoch": n_train,
        "validation_batches_per_epoch": n_val,
        "warmup_train_steps": args.warmup,
        "measured_train_steps": args.repeats,
        "measured_validation_steps": args.val_repeats,
        "train_step": train_stats,
        "validation_step": val_stats,
        "train_loss_samples": train_losses,
        "validation_loss_samples": validation_losses,
        "optimizer": cfg["optimizer"],
        "scheduler": cfg.get("scheduler"),
        "pqc": cfg.get("pqc") if args.model == "b3" else None,
        "qsal": cfg.get("qsal") if args.model == "qsal" else None,
        "optimizer_coverage": coverage,
        "estimated_training_seconds_per_epoch": estimated_train,
        "estimated_validation_seconds_per_epoch": estimated_validation,
        "estimated_train_plus_validation_seconds_per_epoch": epoch_seconds,
        "estimated_minutes_per_epoch": epoch_seconds / 60,
        "projected_epochs": projected_epochs,
        "estimated_projected_hours": (
            epoch_seconds * projected_epochs / 3600
        ),
        "peak_cuda_memory_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "estimate_excludes": [
            "model and data initialization",
            "validation metrics calculation",
            "checkpoint serialization",
            "scheduler and early-stopping overhead",
            "SLURM queue time",
            "run-to-run hardware contention",
        ],
        "held_out_test_access": False,
        "scientific_training_run": False,
    }
    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", required=True, choices=REGISTRY
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--val-repeats", type=int, default=3)
    parser.add_argument("--project-epochs", type=int, default=20)

    args = parser.parse_args()

    if args.repeats < 1 or args.val_repeats < 1:
        parser.error("Measured repeat counts must be positive")

    try:
        result = run(args)
    except Exception as exc:
        result = {
            "status": "BLOCKED",
            "model": args.model,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2, default=str), flush=True)

    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
