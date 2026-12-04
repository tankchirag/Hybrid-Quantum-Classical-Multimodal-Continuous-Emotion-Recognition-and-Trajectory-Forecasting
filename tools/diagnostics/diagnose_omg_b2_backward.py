"""OMG B2 development backward/loss integration diagnostic.

Uses source-disjoint training windows only.
Explicitly aligns recognition supervision to the final history step.
Does not certify unmodified Trainer compatibility or benchmark readiness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from datasets.adapters.omg_to_case_batch import omg_case_collate
from models.wrappers.baseline_b2 import BaselineB2
from training.trainer import UnifiedMultiTaskLoss
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    assert_optimizer_complete,
)


def namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [namespace(v) for v in obj]
    return obj


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_batch(dataset, batch_size):
    # Deterministic selection that includes a missing-observation sample.
    missing = next(
        (
            i for i in range(len(dataset))
            if any(
                not bool(dataset[i]["inputs"][f"{m}_mask"].all())
                for m in ("video", "audio", "text")
            )
        ),
        None,
    )
    if missing is None:
        raise RuntimeError("No missing-observation sample available")

    indices = [missing]
    indices += [
        i for i in range(len(dataset))
        if i != missing
    ][:batch_size - 1]

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_case_collate,
    )
    return next(iter(loader)), indices


def align_targets(batch, outputs, horizon):
    """Align the supervision objective explicitly, without broadcasting."""
    aligned_rec = {"continuous": {}, "discrete": {}}
    aligned_fore = {"continuous": {}, "discrete": {}}
    shapes = {}

    for name in ("valence", "arousal"):
        rec_prediction = outputs["recognition"]["continuous"][name]
        fore_prediction = outputs["forecasting"]["continuous"][name]
        rec_raw = batch["recognition_targets"]["continuous"][name]
        fore_raw = batch["forecast_targets"]["continuous"][name]

        # Recognition: latest observed HISTORY VA label only.
        if rec_raw.ndim != 3 or rec_raw.shape[1:] != (10, 1):
            raise ValueError(f"{name}: unexpected recognition target shape")
        if fore_raw.ndim != 3 or fore_raw.shape[1:] != (horizon, 1):
            raise ValueError(f"{name}: unexpected forecast target shape")

        rec_target = rec_raw[:, -1, 0]
        fore_target = fore_raw[:, :, 0]

        if rec_prediction.shape != rec_target.shape:
            raise ValueError(f"{name}: recognition prediction/target mismatch")
        if fore_prediction.shape != fore_target.shape:
            raise ValueError(f"{name}: forecast prediction/target mismatch")

        aligned_rec["continuous"][name] = rec_target
        aligned_fore["continuous"][name] = fore_target

        shapes[name] = {
            "raw_recognition": list(rec_raw.shape),
            "aligned_recognition": list(rec_target.shape),
            "prediction_recognition": list(rec_prediction.shape),
            "raw_forecast": list(fore_raw.shape),
            "aligned_forecast": list(fore_target.shape),
            "prediction_forecast": list(fore_prediction.shape),
        }

    return aligned_rec, aligned_fore, shapes


def execute(args):
    config_path = args.config.resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["modalities"] == {
        "video": True, "audio": True, "text": True
    }
    assert config["history"]["enabled"] is False
    assert config["forecasting"]["horizon"] == 10
    assert config["omg_development"]["K_input"] == 0
    assert config["dataset"]["test_split"] is None

    torch.manual_seed(2026)
    torch.set_num_threads(4)

    dataset = OMGNativeVAWindowDataset(
        args.window_dir, "train", verify_hashes=True
    )
    batch, indices = make_batch(dataset, args.batch_size)

    assert not batch["continuous_labels"]
    assert not batch["discrete_labels"]

    model = BaselineB2(namespace(config)).to("cpu")
    assert model.history_enabled is False

    initialize_model_parameters(model, batch)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )
    coverage = assert_optimizer_complete(model, optimizer)

    loss_config = config["loss"]
    criterion = UnifiedMultiTaskLoss(
        alpha=float(loss_config["alpha"]),
        recognition_weight=float(loss_config["recognition_weight"]),
        forecast_weight=float(loss_config["forecast_weight"]),
    )

    model.eval()  # No dropout randomness; gradients remain enabled.
    optimizer.zero_grad(set_to_none=True)

    outputs = model(batch)
    aligned_rec, aligned_fore, shapes = align_targets(
        batch, outputs, horizon=10
    )

    losses = criterion(
        outputs=outputs,
        recognition_targets=aligned_rec,
        forecast_targets=aligned_fore,
    )

    loss = losses["total_loss"]

    if loss.ndim != 0 or not torch.isfinite(loss).item():
        raise ValueError("Loss must be a finite scalar")

    if not loss.requires_grad:
        raise RuntimeError("Loss has no gradient graph")

    loss.backward()

    gradients = [
        (name, p.grad)
        for name, p in model.named_parameters()
        if p.requires_grad
    ]

    nonfinite = [
        name for name, grad in gradients
        if grad is not None and not torch.isfinite(grad).all().item()
    ]
    if nonfinite:
        raise RuntimeError(f"Nonfinite gradients: {nonfinite}")

    with_grad = [name for name, grad in gradients if grad is not None]
    if not with_grad:
        raise RuntimeError("No model parameters received gradients")

    fusion_weight = model.fusion.to_transformer.weight
    if fusion_weight.grad is None:
        raise RuntimeError("B2 lazy fusion layer received no gradient")

    before = fusion_weight.detach().clone()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=float(config["training"]["gradient_clip"]),
    )
    optimizer.step()

    changed = not torch.equal(before, fusion_weight.detach())
    if not changed:
        raise RuntimeError("B2 fusion projection did not update")

    return {
        "status": "B2_ALIGNED_BACKWARD_PREFLIGHT_PASS",
        "scope": "One real development batch; explicit target alignment",
        "config_sha256": sha256(config_path),
        "partition": "train",
        "total_train_windows": len(dataset),
        "selected_window_indices": indices,
        "batch_size": len(indices),
        "target_shapes": shapes,
        "losses": {
            name: float(value.detach().cpu().item())
            for name, value in losses.items()
            if torch.is_tensor(value) and value.numel() == 1
        },
        "optimizer_coverage": coverage,
        "trainable_parameter_tensors_with_gradients": len(with_grad),
        "b2_lazy_projection_updated": changed,
        "original_trainer_target_alignment_verified": False,
        "full_training_approved": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.batch_size < 2:
        parser.error("Use batch-size >= 2 for this diagnostic")

    report = {
        "audit": "omg_b2_aligned_loss_backward",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "full_training_approved": False,
    }

    try:
        report.update(execute(args))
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

    if report["status"] != "B2_ALIGNED_BACKWARD_PREFLIGHT_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
