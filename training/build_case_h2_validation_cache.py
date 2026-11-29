"""Build causal H2 predicted-history cache for outer validation.

Uses an existing physiology-only H0 recognition model trained on
outer-training subjects. Does NOT create H2 training histories.

No training or optimizer steps. Sealed test remains untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from training.base_training_script import build_dataloaders, to_namespace
from training.evaluate_case_b2_h1 import (
    collect, move, read_json, sha256,
)
from training.evaluate_case_b2_h2_matched import build_mask
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.train_case_b2_grouped_cv import verify_fold


FOLD_MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)

DEFAULT_RUN = Path(
    "runs/case_four_method_cv/b2/fold_01/"
    "20261128_121138_003033"
)

DEFAULT_ELIGIBILITY = Path(
    "runs/case_h2_eligibility/"
    "fold_01_20261128T205337_933407Z"
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def assert_target_independence(model, loader, device):
    """Ensure H0 predictions cannot depend on target or label values."""
    batch = move(next(iter(loader)), device)

    def prediction(source):
        with torch.inference_mode():
            output = model(source)
            return torch.stack([
                output["recognition"]["continuous"][name]
                for name in ("valence", "arousal")
            ], dim=-1).detach().cpu()

    model.eval()
    original = prediction(batch)

    modified = dict(batch)
    modified["continuous_labels"] = {
        key: torch.full_like(value, 123.0)
        for key, value in batch["continuous_labels"].items()
    }

    for target_key in ("recognition_targets", "forecast_targets"):
        target = dict(batch[target_key])
        continuous = {
            key: torch.full_like(value, -123.0)
            for key, value in target["continuous"].items()
        }
        target["continuous"] = continuous
        modified[target_key] = target

    changed = prediction(modified)

    torch.testing.assert_close(
        original, changed, atol=1e-6, rtol=1e-6
    )

    print("PASS: H0 predictions independent of labels and targets")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--eligibility-dir", type=Path,
        default=DEFAULT_ELIGIBILITY,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda"
    )
    parser.add_argument(
        "--output-base", type=Path,
        default=Path("runs/case_h2_teacher_cache"),
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    run = args.run_dir.resolve(strict=True)
    cfg_path = run / "config_used.json"
    protocol_path = run / "protocol.json"
    summary_path = run / "summary.json"
    checkpoint_path = run / "best.pt"

    cfg = read_json(cfg_path)
    protocol = read_json(protocol_path)
    summary = read_json(summary_path)

    info = verify_fold(FOLD_MANIFEST, 1)

    if summary.get("fold") != 1:
        raise RuntimeError("Wrong teacher fold")

    if summary.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid teacher provenance")

    if protocol.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid teacher protocol")

    if (
        protocol.get("fold_info", {}).get("training_subject_ids")
        != info["training_subject_ids"]
    ):
        raise RuntimeError("Teacher training subjects differ")

    if (
        protocol.get("fold_info", {}).get("validation_subject_ids")
        != info["validation_subject_ids"]
    ):
        raise RuntimeError("Teacher validation subjects differ")

    if cfg["history"]["enabled"] is not False:
        raise RuntimeError("H0 history must be disabled")

    if cfg["history_encoder"]["enabled"] is not False:
        raise RuntimeError("H0 history encoder must be disabled")

    if Path(cfg["dataset"]["root_dir"]).resolve() != (
        Path(info["fold_root"]).resolve()
    ):
        raise RuntimeError("Teacher dataset root mismatch")

    if set(info["training_subject_ids"]) & set(
        info["validation_subject_ids"]
    ):
        raise RuntimeError("Subject overlap detected")

    device = torch.device(args.device)
    cfg["training"]["batch_size"] = args.batch_size

    _, loader = build_dataloaders(to_namespace(cfg), device)

    mask, subjects, index_hash = build_mask(
        loader, args.eligibility_dir, info
    )

    model = FixedNoHistoryB2(to_namespace(cfg)).to(device)

    if model.history_enabled or model.history_encoder is not None:
        raise RuntimeError("Not a physiology-only teacher")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )

    if int(checkpoint["epoch"]) != int(
        summary["best_epoch"]
    ):
        raise RuntimeError("Teacher checkpoint epoch mismatch")

    assert_target_independence(model, loader, device)

    # Uses the existing verified evaluation collector.
    rp, rt, fp, ft, previous = collect(model, loader, device)

    from evaluation.case_trajectory_metrics import summarize

    full = summarize(rp, rt, fp, ft, previous)
    actual = float(full["combined_model_mse"])
    expected = float(summary["best_val_combined_mse"])

    if abs(actual - expected) > 1e-4:
        raise RuntimeError(
            f"H0 checkpoint fidelity failed: {actual} != {expected}"
        )

    if rp.shape != (7140, 2):
        raise RuntimeError("Unexpected teacher prediction shape")

    if not np.isfinite(rp).all():
        raise RuntimeError("Nonfinite teacher predictions")

    dataset = loader.dataset
    files = dataset.base_dataset.files

    # Exact row-to-recording identity; validation loader is sequential,
    # as independently enforced by build_mask().
    per_recording = defaultdict(dict)

    for row, (file_idx, window_idx) in enumerate(
        dataset.window_index
    ):
        filename = Path(files[file_idx]).name
        if window_idx in per_recording[filename]:
            raise RuntimeError("Duplicate recording/window key")

        per_recording[filename][int(window_idx)] = rp[row]

    eligibility_rows = [
        row for row in read_csv(
            args.eligibility_dir / "eligible_window_index.csv"
        )
        if row["split"] == "validation"
    ]

    if len(eligibility_rows) != 2485:
        raise RuntimeError("Eligibility count mismatch")

    grouped = defaultdict(list)

    for row in eligibility_rows:
        grouped[row["file_name"]].append(row)

    results = {}
    generated = 0

    for filename, rows in sorted(grouped.items()):
        teacher_predictions = per_recording[filename]

        n_windows = len(teacher_predictions)
        if sorted(teacher_predictions) != list(range(n_windows)):
            raise RuntimeError(
                f"Noncontiguous teacher window indices: {filename}"
            )

        timeline = np.stack([
            teacher_predictions[j] for j in range(n_windows)
        ]).astype(np.float32)

        index_list = []
        history_list = []

        for row in sorted(
            rows, key=lambda x: int(x["current_window_index"])
        ):
            i = int(row["current_window_index"])
            first = int(row["teacher_first_index"])
            last = int(row["teacher_last_index"])

            if first != i - 119 or last != i - 1:
                raise RuntimeError("Noncausal teacher range")

            if not 119 <= i < n_windows:
                raise RuntimeError("Invalid H2 current index")

            history = timeline[first:i]

            if history.shape != (119, 2):
                raise RuntimeError("Invalid predicted history dimensions")

            index_list.append(i)
            history_list.append(history)

        index_array = np.asarray(index_list, dtype=np.int32)
        history_array = np.stack(history_list).astype(np.float32)

        generated += len(index_array)

        results[filename] = {
            "window_index": index_array,
            "predicted_history": history_array,
            "teacher_timeline": timeline,
        }

    if generated != int(mask.sum()) or generated != 2485:
        raise RuntimeError("Generated history count mismatch")

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = args.output_base / f"fold_01_validation_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)

    cache_dir = output / "predictions"
    cache_dir.mkdir()

    cache_manifest = []

    for filename, values in sorted(results.items()):
        path = cache_dir / filename
        np.savez_compressed(path, **values)

        cache_manifest.append({
            "file_name": filename,
            "n_eligible": int(len(values["window_index"])),
            "cache_sha256": sha256(path),
        })

    metadata = {
        "experiment": "CASE H2 validation predicted-history cache",
        "fold": 1,
        "split": "validation",
        "history_source": "physiology_only_H0_teacher_predictions",
        "teacher_training_subject_ids": info["training_subject_ids"],
        "prediction_subject_ids": info["validation_subject_ids"],
        "n_eligible": generated,
        "history_steps": 119,
        "history_channels": ["valence", "arousal"],
        "teacher_checkpoint_sha256": sha256(checkpoint_path),
        "teacher_config_sha256": sha256(cfg_path),
        "teacher_protocol_sha256": sha256(protocol_path),
        "eligibility_index_sha256": index_hash,
        "teacher_verified_full_combined_mse": actual,
        "test_set_accessed": False,
        "note": (
            "Validation-only teacher cache. Must not be reused "
            "as H2 training histories."
        ),
        "recordings": cache_manifest,
    }

    (output / "cache_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("H2 VALIDATION TEACHER CACHE PASS")
    print("Output:", output)
    print("Teacher checkpoint verified MSE:", actual)
    print("Predicted histories:", generated)
    print("Training subjects:", info["training_subject_ids"])
    print("Prediction subjects:", info["validation_subject_ids"])
    print("No H2 training performed")


if __name__ == "__main__":
    main()
