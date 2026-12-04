"""OMG Phase 2 configuration and B2 optimizer-registration preflight.

Read-only with respect to source YAMLs and datasets.
Does not initialize a full training experiment or alter CASE models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from models.fusion.unified_concat_fusion import UnifiedConcatFusion


METHODS = ("b1", "b2", "b3", "qsal")
EXPECTED_DIMS = {"video": 512, "audio": 768, "text": 384}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_config(root, method):
    path = root / "configs" / f"omg_{method}_full_dev.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert cfg["modalities"] == {
        "video": True, "audio": True, "text": True
    }
    assert cfg["model"]["feature_input_mode"] == "pretrained_cached"
    assert cfg["model"]["cached_feature_dims"] == EXPECTED_DIMS
    assert cfg["history"]["enabled"] is False
    assert cfg["history_encoder"]["enabled"] is False
    assert cfg["forecasting"]["horizon"] == 10
    assert cfg["forecasting"]["forecast_horizon"] == 10
    assert cfg["dataset"]["test_split"] is None
    assert cfg["omg_development"]["K_input"] == 0
    assert cfg["omg_development"]["benchmark_approved"] is False

    for key in ("training", "optimizer", "scheduler", "loss", "logging"):
        assert isinstance(cfg[key], dict), f"{method}: missing {key}"

    training = cfg["training"]
    epochs = int(training["epochs"])
    train_cap = training.get("max_train_batches")
    val_cap = training.get("max_val_batches")

    bounded = (
        epochs <= 2
        or train_cap is not None
        or val_cap is not None
    )

    return {
        "method": method,
        "config": str(path.relative_to(root)),
        "sha256": sha256(path),
        "status": "CONFIGURATION_CHECK_PASS",
        "epochs": epochs,
        "batch_size": training["batch_size"],
        "max_train_batches": train_cap,
        "max_val_batches": val_cap,
        "patience": training["patience"],
        "optimizer": cfg["optimizer"],
        "scheduler": cfg["scheduler"],
        "loss": cfg["loss"],
        "bounded_pilot_settings": bounded,
        "training_approved": False,
    }


def audit_b2_lazy_optimizer():
    """Check optimizer coverage before and after the fusion's first forward."""

    torch.manual_seed(2026)

    fusion = UnifiedConcatFusion(
        emb_dim=128,
        proj_dim=64,
        transformer_dim=256,
        dropout=0.0,
    )

    # Reproduce the risky sequence:
    # construct optimizer BEFORE the first forward.
    optimizer = torch.optim.AdamW(
        fusion.parameters(),
        lr=0.0003,
    )

    before_ids = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }

    tokens = torch.randn(2, 10, 3, 128)

    with torch.no_grad():
        output = fusion(tokens)

    after_parameters = {
        name: param
        for name, param in fusion.named_parameters()
        if param.requires_grad
    }

    missing = [
        name for name, param in after_parameters.items()
        if id(param) not in before_ids
    ]

    # Check that creating an optimizer AFTER initialization
    # would include all current parameters.
    corrected_optimizer = torch.optim.AdamW(
        fusion.parameters(),
        lr=0.0003,
    )

    corrected_ids = {
        id(param)
        for group in corrected_optimizer.param_groups
        for param in group["params"]
    }

    corrected_missing = [
        name for name, param in after_parameters.items()
        if id(param) not in corrected_ids
    ]

    assert output.shape == (2, 10, 256)
    assert not corrected_missing

    return {
        "status": (
            "OPTIMIZER_REGISTRATION_RISK_CONFIRMED"
            if missing
            else "NO_REGISTRATION_GAP_OBSERVED"
        ),
        "output_shape": list(output.shape),
        "optimizer_created_before_forward_missing_parameters": missing,
        "optimizer_created_after_forward_missing_parameters": corrected_missing,
        "recommended_action": (
            "Initialize all lazy parameters before optimizer creation "
            "and add a complete-parameter-registration assertion"
        ),
        "scope": "B2 fusion submodule only",
        "full_B2_model_verified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/omg_model_training_readiness.json"),
    )
    args = parser.parse_args()

    root = args.repo_root.resolve(strict=True)

    configurations = [
        validate_config(root, method)
        for method in METHODS
    ]

    b2 = audit_b2_lazy_optimizer()

    report = {
        "audit": "omg_model_training_readiness_preflight",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
        ).strip(),
        "configuration_status": "PASS",
        "model_training_status": "NOT_YET_APPROVED",
        "configurations": configurations,
        "b2_optimizer_preflight": b2,
        "pending": [
            "Full model construction and mask contract",
            "Complete optimizer parameter registration",
            "Recognition and forecasting shape/loss validation",
            "B1/B3/QSAL quantum and classical forward/backward integration",
            "Controlled GPU integration pilots",
            "Encoder checkpoint provenance verification",
        ],
    }

    destination = args.report
    if not destination.is_absolute():
        destination = root / destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== OMG TRAINING READINESS PREFLIGHT ===")
    for item in configurations:
        print(
            item["method"].upper(),
            item["status"],
            "epochs=", item["epochs"],
            "bounded=", item["bounded_pilot_settings"],
        )

    print("\nB2 optimizer:", b2["status"])
    print(
        "Missing parameters:",
        b2["optimizer_created_before_forward_missing_parameters"],
    )
    print("Report saved:", destination)
    print("Full training approved: NO")


if __name__ == "__main__":
    main()
