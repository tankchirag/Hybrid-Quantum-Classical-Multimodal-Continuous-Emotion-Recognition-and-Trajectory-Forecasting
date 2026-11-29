
#!/usr/bin/env python3
"""End-to-end smoke test for CASE-V1 B2 oracle-history conditioning.

Experiment
----------
H1: B2 with the existing two-layer GRU history encoder, ratio 4,
using annotated VA history strictly before the recognition timestamp.

Checks
------
1. Subject-disjoint development Fold 1.
2. Existing CASE-V1 preprocessing and targets.
3. Correct history encoder construction and dimensionality.
4. All trainable parameters registered before forward execution.
5. Valid recognition and 20-step forecasting outputs.
6. Finite MSE loss and gradients.
7. Nonzero gradients in the history encoder and injection layers.
8. Prediction invariance when only the excluded current VA label changes.

This is a smoke test, not model training. No optimizer step occurs.
The sealed CASE test subjects 26-30 are not loaded.
"""

from __future__ import annotations

import argparse
import os
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from datasets import __path__ as _dataset_package_path  # noqa: F401
from training.base_training_script import (
    build_dataloaders,
    to_namespace,
)
from training.case_b2_history_policy import TargetSafeHistoryB2
from training.optimizer import build_optimizer
from training.train_case_b2_grouped_cv import verify_fold
from training.train_case_b2_fixed_mse_safe import MSEMultiTaskLoss
from training.train_case_four_method_cv import (
    build_configuration,
    check_registration,
    validate_batch,
)
from utils.seed import set_seed


FOLD_MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)


def move_to_device(value: Any, device: torch.device) -> Any:
    """Recursively move tensor values while preserving batch structure."""
    if torch.is_tensor(value):
        return value.to(device)

    if isinstance(value, dict):
        return {
            key: move_to_device(item, device)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]

    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)

    return value


def take_examples(value: Any, count: int) -> Any:
    """Select a consistent mini-batch from a collated CASE batch."""
    if torch.is_tensor(value) and value.ndim:
        return value[:count]

    if isinstance(value, dict):
        return {
            key: take_examples(item, count)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return value[:count]

    if isinstance(value, tuple):
        return value[:count]

    return value


def history_configuration(fold_info: dict, args: argparse.Namespace) -> dict:
    """Adapt the frozen B2 configuration for a separate H1 smoke test."""
    cfg = build_configuration("b2", fold_info, args)

    cfg["history"]["enabled"] = True
    cfg["history"]["source"] = "ground_truth"

    cfg["history_encoder"].update(
        {
            "enabled": True,
            "type": "gru",
            "auto_scale": True,
            "ratio": 4,
            "hidden_dim": None,
            "num_layers": 2,
            "history_dropout": 0.20,
            "injection_point": "post_fusion",
        }
    )

    cfg["experiment"]["name"] = "case_b2_h1_ratio4_smoke"
    cfg["experiment"]["description"] = (
        "Target-safe oracle-history B2 Fold 1 smoke test"
    )

    return cfg


def gradient_status(model: torch.nn.Module, prefix: str) -> dict:
    """Validate finite and nonzero gradients for a named model component."""
    matches = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith(prefix) and parameter.requires_grad
    ]

    if not matches:
        raise RuntimeError(f"No trainable parameters found for {prefix}")

    nonzero = 0
    for name, parameter in matches:
        grad = parameter.grad

        if grad is None:
            continue

        if not torch.isfinite(grad).all():
            raise RuntimeError(f"Nonfinite gradient: {name}")

        if torch.count_nonzero(grad).item() > 0:
            nonzero += 1

    if nonzero == 0:
        raise RuntimeError(f"No nonzero gradients in {prefix}")

    return {
        "component": prefix,
        "parameter_tensors": len(matches),
        "nonzero_gradient_tensors": nonzero,
    }


@torch.no_grad()
def check_current_label_exclusion(
    model: torch.nn.Module,
    batch: dict,
) -> None:
    """Verify predictions do not depend on the excluded current VA label.

    All physiological inputs and earlier VA history are held fixed.
    Only the final entry of the model-visible annotation-history field
    is perturbed. Recognition and forecast targets remain unchanged.
    """
    model.eval()

    changed = dict(batch)
    changed["continuous_labels"] = {
        name: values.clone()
        for name, values in batch["continuous_labels"].items()
    }

    for name in ("valence", "arousal"):
        changed["continuous_labels"][name][:, -1] += 7.0

    original_output = model(batch)
    changed_output = model(changed)

    for task in ("recognition", "forecasting"):
        for name in ("valence", "arousal"):
            before = original_output[task]["continuous"][name]
            after = changed_output[task]["continuous"][name]

            torch.testing.assert_close(
                before,
                after,
                rtol=1e-5,
                atol=1e-6,
                msg=f"Current-label exclusion failed: {task}/{name}",
            )


def main() -> None:
    """Execute the bounded GPU test and write an auditable JSON result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: run on the SLURM GPU partition")

    if not 1 <= args.examples <= args.batch_size:
        parser.error("--examples must be between 1 and --batch-size")

    # Required attributes for the existing unified configuration builder.
    args.epochs = 3
    args.lr = 1e-4
    args.weight_decay = 1e-4
    args.clip = 0.5

    info = verify_fold(FOLD_MANIFEST, args.fold)
    cfg = history_configuration(info, args)
    namespace = to_namespace(cfg)

    set_seed(
        seed=args.seed,
        deterministic=namespace.runtime.deterministic,
    )

    device = torch.device("cuda")
    train_loader, val_loader = build_dataloaders(namespace, device)

    if len(train_loader.dataset) != 28560:
        raise RuntimeError("Unexpected training-window count")

    if len(val_loader.dataset) != 7140:
        raise RuntimeError("Unexpected validation-window count")

    model = TargetSafeHistoryB2(namespace).to(device)

    if not model.history_enabled:
        raise RuntimeError("History branch unexpectedly disabled")

    if model.history_dim != 64:
        raise RuntimeError(
            f"Expected ratio-4 history dimension 64, got {model.history_dim}"
        )

    optimizer = build_optimizer(model, namespace)
    registered = check_registration(model, optimizer)

    batch = next(iter(train_loader))
    sample = move_to_device(
        take_examples(batch, args.examples),
        device,
    )

    # The original batch retains 120 history labels for target validation.
    # TargetSafeHistoryB2 removes the final label only for model input.
    model.train()
    optimizer.zero_grad(set_to_none=True)

    outputs = model(sample)
    validate_batch(sample, outputs, torch)

    loss_dict = MSEMultiTaskLoss()(
        outputs,
        sample["recognition_targets"],
        sample["forecast_targets"],
    )

    total_loss = loss_dict["total_loss"]

    if not torch.isfinite(total_loss):
        raise RuntimeError("Nonfinite H1 loss")

    total_loss.backward()

    components = [
        gradient_status(model, "history_encoder."),
        gradient_status(model, "history_injection."),
        gradient_status(model, "fusion."),
    ]

    # No optimization step; verify label-exclusion invariance in eval mode.
    check_current_label_exclusion(model, sample)

    torch.cuda.synchronize()

    result = {
        "status": "PASS",
        "method": "b2",
        "history_mode": "H1_oracle_lagged",
        "history_enabled": True,
        "history_source": "ground_truth_previous_only",
        "history_ratio": 4,
        "history_dim": model.history_dim,
        "history_input_steps": 119,
        "physiological_input_steps": 120,
        "forecast_steps": 20,
        "fold": args.fold,
        "seed": args.seed,
        "examples": args.examples,
        "loss": float(total_loss.detach().cpu()),
        "registered_parameters": registered,
        "gradient_checks": components,
        "current_target_invariance": True,
        "gpu_peak_memory_mib": round(
            torch.cuda.max_memory_allocated() / 1024**2, 2
        ),
        "git_commit": os.environ.get("CASE_GIT_COMMIT", "unknown"),
        "test_set_accessed": False,
        "optimizer_steps": 0,
    }

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output_dir = Path("runs/case_history_ablation/smoke")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"b2_h1_fold{args.fold}_{timestamp}.json"

    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")

    print("H1 SMOKE PASS")
    print(json.dumps(result, indent=2))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
