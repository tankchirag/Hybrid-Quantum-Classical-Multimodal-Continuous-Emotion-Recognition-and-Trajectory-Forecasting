"""Full BaselineB2 forward and optimizer integration diagnostic.

Uses real OMG V2 development windows.
Does not train, access held-out test data, or approve benchmarking.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch.utils.data import DataLoader

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from datasets.adapters.omg_to_case_batch import omg_case_collate
from models.wrappers.baseline_b2 import BaselineB2
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    assert_optimizer_complete,
)


def namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(
            **{key: namespace(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return [namespace(item) for item in value]
    return value


def tensor_shapes(value):
    if torch.is_tensor(value):
        return list(value.shape)
    if isinstance(value, dict):
        return {key: tensor_shapes(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_shapes(item) for item in value]
    return type(value).__name__


def flatten_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_tensors(item)


def run(args):
    config_path = args.config.resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["modalities"] == {
        "video": True, "audio": True, "text": True
    }
    assert config["history"]["enabled"] is False
    assert config["history_encoder"]["enabled"] is False
    assert config["forecasting"]["horizon"] == 10
    assert config["model"]["feature_input_mode"] == "pretrained_cached"
    assert config["omg_development"]["K_input"] == 0
    assert config["dataset"]["test_split"] is None

    torch.manual_seed(2026)

    dataset = OMGNativeVAWindowDataset(
        args.window_dir, "train", verify_hashes=True
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_case_collate,
    )

    # Select a reproducible batch that contains missing observations.
    # Do not assume the first sequential batch has missing frames.
    missing_index = None

    for index in range(len(dataset)):
        sample = dataset[index]

        has_missing = any(
            bool((~sample["inputs"][f"{m}_mask"]).any().item())
            for m in ("video", "audio", "text")
        )

        if has_missing:
            missing_index = index
            break

    if missing_index is None:
        raise AssertionError(
            "No missing-observation window exists in training partition"
        )

    selected_indices = [missing_index]

    for index in range(len(dataset)):
        if len(selected_indices) >= args.batch_size:
            break

        if index != missing_index:
            selected_indices.append(index)

    # Reuse the production DataLoader and collate implementation.
    from torch.utils.data import Subset

    selected_loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=omg_case_collate,
    )

    batch = next(iter(selected_loader))

    print("Selected dataset indices:", selected_indices)
    print("Missing-observation sample index:", missing_index)

    assert not batch["continuous_labels"]
    assert not batch["discrete_labels"]
    assert "modality_masks" in batch

    # For B2 integration, use a small real CPU batch.
    model = BaselineB2(namespace(config))
    assert model.history_enabled is False

    # Critical: materialize lazy layers BEFORE creating optimizer.
    initialize_model_parameters(model, batch)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )

    coverage = assert_optimizer_complete(model, optimizer)

    model.eval()
    with torch.no_grad():
        output = model(batch)

    if not isinstance(output, dict):
        raise AssertionError("B2 output is not a dictionary")

    if "recognition" not in output or "forecasting" not in output:
        raise AssertionError("Recognition/forecasting outputs are missing")

    for name in ("recognition", "forecasting"):
        values = list(flatten_tensors(output[name]))
        if not values:
            raise AssertionError(f"No tensors in {name}")
        if not all(torch.isfinite(x).all().item() for x in values):
            raise AssertionError(f"Nonfinite {name} outputs")

    # Check that changing hidden raw feature values cannot affect
    # predictions while retaining the same observation masks.
    altered = copy.deepcopy(batch)
    modified_count = 0

    for modality in ("video", "audio", "text"):
        mask = altered["modality_masks"][modality]
        modified_count += int((~mask).sum())
        altered["modalities"][modality][~mask] = 1000.0

    if modified_count == 0:
        raise AssertionError(
            "Selected batch has no missing observations; "
            "cannot test hidden-feature invariance"
        )

    with torch.no_grad():
        altered_output = model(altered)

    for name in ("recognition", "forecasting"):
        original_tensors = list(flatten_tensors(output[name]))
        altered_tensors = list(flatten_tensors(altered_output[name]))

        assert len(original_tensors) == len(altered_tensors)

        for original, changed in zip(original_tensors, altered_tensors):
            torch.testing.assert_close(
                original, changed, atol=1e-5, rtol=1e-5
            )

    return {
        "status": "FULL_MODEL_FORWARD_PREFLIGHT_PASS",
        "model": "BaselineB2",
        "train_windows": len(dataset),
        "batch_size": args.batch_size,
        "device": "cpu",
        "history_enabled": model.history_enabled,
        "optimizer_coverage": coverage,
        "output_shapes": tensor_shapes(output),
        "missing_positions_tested": modified_count,
        "hidden_feature_invariance": True,
        "structural_attention_masking_verified": False,
        "backward_and_loss_verified": False,
        "training_approved": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Invalid batch size")

    report = {
        "audit": "omg_b2_full_model_integration",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config.resolve()),
        "window_dir": str(args.window_dir.resolve()),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }

    try:
        report.update(run(args))
    except Exception as exc:
        report.update({
            "status": "BLOCKED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "training_approved": False,
        })

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(report, indent=2))

    if report["status"] != "FULL_MODEL_FORWARD_PREFLIGHT_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
