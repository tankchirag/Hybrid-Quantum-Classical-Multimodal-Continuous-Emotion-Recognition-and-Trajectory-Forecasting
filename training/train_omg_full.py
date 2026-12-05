"""Full-data OMG B2 development training on HPC.

Uses the existing BaselineB2 and unified Trainer.
Training and internal validation only; no held-out test access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
from models.wrappers.baseline_b1 import BaselineB1
from models.wrappers.baseline_b2 import BaselineB2
from models.wrappers.baseline_b3 import BaselineB3
from models.wrappers.qsal import QSAL

MODEL_REGISTRY = {
    "b1": BaselineB1,
    "b2": BaselineB2,
    "b3": BaselineB3,
    "qsal": QSAL,
}
from training.trainer import Trainer
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    assert_optimizer_complete,
)


def ns(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [ns(v) for v in value]
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    return value


def validate_config(cfg):
    assert cfg["modalities"] == {
        "video": True, "audio": True, "text": True
    }
    assert cfg["model"]["feature_input_mode"] == "pretrained_cached"
    assert cfg["model"]["missing_observation_encoding"] == "learned"
    assert cfg["model"]["cached_feature_dims"] == {
        "video": 512, "audio": 768, "text": 384
    }
    assert cfg["history"]["enabled"] is False
    assert cfg["history_encoder"]["enabled"] is False
    assert cfg["forecasting"]["horizon"] == 10
    assert cfg["forecasting"]["forecast_horizon"] == 10
    assert cfg["omg_development"]["K_input"] == 0
    assert cfg["dataset"]["test_split"] is None

    training = cfg["training"]
    if training.get("max_train_batches") is not None:
        raise ValueError("Full-data training forbids train batch caps")
    if training.get("max_val_batches") is not None:
        raise ValueError("Full-data validation forbids validation batch caps")
    if int(training["epochs"]) < 1:
        raise ValueError("Invalid epoch count")
    if int(training["batch_size"]) < 1:
        raise ValueError("Invalid batch size")
    if cfg["optimizer"]["name"].lower() != "adamw":
        raise ValueError("Only configured AdamW is supported by this runner")


def make_loader(dataset, batch_size, seed, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=omg_training_collate,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method", required=True, choices=MODEL_REGISTRY
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    window_dir = args.window_dir.resolve(strict=True)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate_config(cfg)
    expected_name = f"omg_{args.method}_gpu_dev_v1"
    if cfg["experiment"]["name"] != expected_name:
        raise ValueError(
            f"Expected experiment {expected_name}, "
            f"got {cfg['experiment']['name']}"
        )

    if Path(cfg["dataset"]["root_dir"]).resolve() != window_dir:
        raise ValueError("Configured dataset does not match --window-dir")

    seed = int(cfg["runtime"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Full-data GPU run requires CUDA")

    epochs = int(cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    patience = int(cfg["training"]["patience"])

    train_ds = OMGNativeVAWindowDataset(
        window_dir, "train", verify_hashes=True
    )
    val_ds = OMGNativeVAWindowDataset(
        window_dir, "validation", verify_hashes=True
    )

    val_loader = make_loader(val_ds, batch_size, seed, False)

    model = MODEL_REGISTRY[args.method](ns(cfg)).to(device)
    if model.history_enabled:
        raise RuntimeError("Ground-truth VA history unexpectedly enabled")

    # Materialize B2's lazy fusion projection before optimizer creation.
    example_batch = to_device(next(iter(val_loader)), device)
    initialize_model_parameters(model, example_batch)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )
    coverage = assert_optimizer_complete(model, optimizer)

    scheduler = None
    scfg = cfg.get("scheduler", {})
    if scfg.get("name", "").lower() == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scfg["factor"]),
            patience=int(scfg["patience"]),
            min_lr=float(scfg["min_lr"]),
        )
    elif scfg.get("name", "").lower() not in ("", "none"):
        raise ValueError("Unsupported scheduler; refusing to ignore it")

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        device=device,
        patience=patience,
        gradient_clip=float(cfg["training"]["gradient_clip"]),
        alpha=float(cfg["loss"]["alpha"]),
        recognition_weight=float(cfg["loss"]["recognition_weight"]),
        forecast_weight=float(cfg["loss"]["forecast_weight"]),
        max_train_batches=None,
        max_val_batches=None,
        use_tqdm=False,
    )

    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    history_path = run_dir / "history.json"
    summary_path = run_dir / "summary.json"

    config_hash = sha256(config_path)
    history = []
    best_loss = float("inf")
    bad_epochs = 0
    start_epoch = 1

    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(last_path)
        # Read only our own trusted checkpoint from this experiment.
        ckpt = torch.load(
            last_path, map_location=device, weights_only=False
        )
        if ckpt["config_sha256"] != config_hash:
            raise RuntimeError("Resume config hash mismatch")
        if ckpt["window_dir"] != str(window_dir):
            raise RuntimeError("Resume dataset mismatch")

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        history = ckpt["history"]
        best_loss = ckpt["best_loss"]
        bad_epochs = ckpt["bad_epochs"]
        start_epoch = int(ckpt["epoch"]) + 1

        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])

    elif last_path.exists() or best_path.exists():
        raise FileExistsError(
            "Existing checkpoints found. Use --resume or a new run-dir."
        )

    provenance = {
        "experiment": cfg["experiment"]["name"],
        "method": args.method,
        "model_class": MODEL_REGISTRY[args.method].__name__,
        "stage": "OMG_SOURCE_DISJOINT_DEVELOPMENT",
        "config": str(config_path),
        "config_sha256": config_hash,
        "git_commit": os.environ.get(
            "OMG_GIT_COMMIT", "unavailable"
        ),
        "window_dir": str(window_dir),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "seed": seed,
        "train_windows": len(train_ds),
        "validation_windows": len(val_ds),
        "batch_size": batch_size,
        "planned_epochs": epochs,
        "optimizer_coverage": coverage,
        "held_out_test_access": False,
    }

    print(json.dumps(provenance, indent=2), flush=True)

    for epoch in range(start_epoch, epochs + 1):
        # Epoch-specific shuffle is reproducible even after resuming.
        train_loader = make_loader(
            train_ds, batch_size, seed + epoch, True
        )

        train_stats = trainer.train_one_epoch(
            train_loader, epoch=epoch, total_epochs=epochs
        )
        val_stats = trainer.eval_one_epoch(
            val_loader, epoch=epoch, total_epochs=epochs
        )

        train_loss = float(train_stats["loss"])
        val_loss = float(val_stats["loss"])
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError("Nonfinite training or validation loss")

        if scheduler is not None:
            scheduler.step(val_loss)

        improved = val_loss < best_loss - 1e-8
        if improved:
            best_loss = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "train_recognition_loss": float(
                train_stats["recognition_loss"]
            ),
            "train_forecasting_loss": float(
                train_stats["forecasting_loss"]
            ),
            "validation_recognition_loss": float(
                val_stats["recognition_loss"]
            ),
            "validation_forecasting_loss": float(
                val_stats["forecasting_loss"]
            ),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "best_so_far": improved,
        }
        history.append(record)

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": (
                scheduler.state_dict() if scheduler is not None else None
            ),
            "config_sha256": config_hash,
            "window_dir": str(window_dir),
            "best_loss": best_loss,
            "bad_epochs": bad_epochs,
            "history": history,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }

        save_checkpoint(last_path, checkpoint)
        if improved:
            save_checkpoint(best_path, checkpoint)

        save_json(history_path, {
            **provenance,
            "history": history,
        })

        print(
            f"EPOCH {epoch}/{epochs} | "
            f"train={train_loss:.6f} | "
            f"val={val_loss:.6f} | "
            f"best={best_loss:.6f} | "
            f"lr={record['learning_rate']:.8f}",
            flush=True,
        )

        if bad_epochs >= patience:
            print("Early stopping activated", flush=True)
            break

    summary = {
        **provenance,
        "status": "DEVELOPMENT_TRAINING_COMPLETED",
        "completed_at_utc": utc_now(),
        "epochs_completed": len(history),
        "best_validation_loss": best_loss,
        "best_epoch": min(
            history, key=lambda x: x["validation_loss"]
        )["epoch"],
        "last_checkpoint": str(last_path),
        "best_checkpoint": str(best_path),
        "history_file": str(history_path),
        "final_benchmark_approved": False,
    }
    save_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
