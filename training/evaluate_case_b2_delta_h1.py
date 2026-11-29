#!/usr/bin/env python3
"""Evaluate a completed CASE-V1 B2 H1 checkpoint on a development fold.

No training, no optimizer steps, no sealed test participants. Rebuilds the
model from the saved config, verifies source/fold and checkpoint consistency,
then computes recognition, forecast, change, horizon and subject metrics.

Usage (from repository root)
----------------------------
python -m training.evaluate_case_b2_h1 \\
  --run-dir runs/case_b2_history_h1_cv/b2/fold_01/20261128_180117_120833

Dependencies: repository's existing torch, numpy, config and CASE loaders.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from evaluation.case_trajectory_metrics import LABELS, summarize
from training.base_training_script import build_dataloaders, to_namespace
from training.case_b2_history_policy import TargetSafeHistoryB2
from training.train_case_b2_grouped_cv import verify_fold

DEFAULT_MANIFEST = Path("runs/case_b2_cv_folds/20261126/fold_manifest.json")


def sha256(path: Path) -> str:
    """Hash source metadata without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return data


def move(obj: Any, device: torch.device) -> Any:
    """Recursively transfer tensors while preserving collated metadata."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move(v, device) for v in obj)
    return obj


def extract_window_subjects(val_loader: Any, allowed_ids: set[int]) -> np.ndarray:
    """Derive subject IDs from CASE window_index -> source filenames.

    This relies on a sequential validation sampler, not on mutable batch
    metadata, and therefore fails rather than producing misaligned scores.
    """
    if not isinstance(val_loader.sampler, SequentialSampler):
        raise RuntimeError("Validation loader is not sequential; cannot align subjects")
    if getattr(val_loader, "drop_last", False):
        raise RuntimeError("Validation loader drops windows; refusing partial evaluation")
    dataset = val_loader.dataset
    window_index = getattr(dataset, "window_index", None)
    base = getattr(dataset, "base_dataset", None)
    files = getattr(base, "files", None)
    if window_index is None or files is None:
        raise RuntimeError("CASE window_index/base_dataset.files mapping unavailable")
    result = []
    for file_idx, _window_idx in window_index:
        filename = Path(files[file_idx]).name
        match = re.fullmatch(r"sub_(\d+)_vid_\d+\.npz", filename)
        if match is None:
            raise RuntimeError(f"Unexpected CASE filename: {filename}")
        subject = int(match.group(1))
        if subject not in allowed_ids:
            raise RuntimeError(f"Subject {subject} is outside this fold's validation set")
        result.append(subject)
    if len(result) != len(dataset):
        raise RuntimeError("Window index and dataset length disagree")
    return np.asarray(result, dtype=np.int16)


def collect(model: torch.nn.Module, val_loader: Any, device: torch.device) -> tuple[np.ndarray, ...]:
    """Forward the whole development validation loader without gradients."""
    pred_rec, true_rec, pred_fore, true_fore, previous = [], [], [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            batch = move(batch, device)
            outputs = model(batch)
            def pair(task: str, truth_key: str) -> tuple[np.ndarray, np.ndarray]:
                pred = torch.stack([outputs[task]["continuous"][k] for k in LABELS], dim=-1)
                truth = torch.stack([batch[truth_key]["continuous"][k] for k in LABELS], dim=-1)
                if pred.shape != truth.shape:
                    raise RuntimeError(f"{task}: prediction/target mismatch {pred.shape} != {truth.shape}")
                if not torch.isfinite(pred).all() or not torch.isfinite(truth).all():
                    raise RuntimeError(f"{task}: nonfinite predictions or targets")
                return pred.detach().cpu().numpy(), truth.detach().cpu().numpy()
            rp, rt = pair("recognition", "recognition_targets")
            fp, ft = pair("forecasting", "forecast_targets")
            prev = torch.stack([batch["continuous_labels"][k][:, -2] for k in LABELS], dim=-1)
            if prev.shape != rt.shape:
                raise RuntimeError("Previous ground-truth VA has wrong shape")
            pred_rec.append(rp)
            true_rec.append(rt)
            pred_fore.append(fp)
            true_fore.append(ft)
            previous.append(prev.detach().cpu().numpy())
    return tuple(np.concatenate(chunks, axis=0) for chunks in
                 (pred_rec, true_rec, pred_fore, true_fore, previous))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write a fixed-schema CSV atomically (new output directory only)."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-root", type=Path, default=Path("runs/case_b2_delta_h1_cv/evaluation"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; submit using GPU SLURM")

    run = args.run_dir.resolve(strict=True)
    cfg_path = run / "config_used.json"
    ckpt_path = run / "best.pt"
    protocol_path = run / "protocol.json"
    summary_path = run / "summary.json"
    for path in (cfg_path, ckpt_path, protocol_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    cfg = read_json(cfg_path)
    protocol = read_json(protocol_path)
    summary = read_json(summary_path)
    if (
        protocol.get("trajectory_loss") != "adjacent_step_mse"
        or float(protocol.get("delta_weight", -1)) != 10.0
        or cfg.get("loss", {}).get("method") != "mse_plus_delta"
    ):
        raise RuntimeError("Not a lambda=10 H1+Delta experiment")
    if protocol.get("model_class") != "TargetSafeHistoryB2":
        raise RuntimeError("Checkpoint is not from the target-safe H1 B2 runner")
    if not protocol.get("oracle_lagged_history") or protocol.get("test_set_accessed") is not False:
        raise RuntimeError("Unexpected H1 history policy or test-set provenance")
    if cfg["history"]["enabled"] is not True or cfg["history_encoder"]["enabled"] is not True:
        raise RuntimeError("Saved config does not enable history")
    if cfg["history_encoder"]["ratio"] != 4 or cfg["history"]["source"] != "ground_truth":
        raise RuntimeError("Not the requested oracle-history ratio-4 setting")
    if summary.get("method") != "b2" or not isinstance(summary.get("fold"), int):
        raise RuntimeError("Unexpected summary method/fold")
    fold = int(summary["fold"])
    info = verify_fold(args.fold_manifest, fold)
    if protocol.get("manifest_sha256") != sha256(args.fold_manifest):
        raise RuntimeError("Development fold manifest checksum mismatch")
    if protocol.get("fold_info", {}).get("validation_subject_ids") != info["validation_subject_ids"]:
        raise RuntimeError("Validation subject group mismatch")
    if Path(cfg["dataset"]["root_dir"]).resolve() != Path(info["fold_root"]).resolve():
        raise RuntimeError("Saved model dataset root differs from frozen fold")
    # Verify all source hashes recorded by the training experiment.
    for filename, expected in protocol.get("source_hashes", {}).items():
        path = Path(filename)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Source changed since training: {filename}")
    # The current adapter is also part of the scientific data contract.
    # If absent from training provenance, record its current hash separately.
    adapter_path = Path("datasets/adapters/case_training_adapter.py")
    adapter_hash = sha256(adapter_path)

    device = torch.device(args.device)
    cfg["training"]["batch_size"] = args.batch_size
    _, val_loader = build_dataloaders(to_namespace(cfg), device)
    if len(val_loader.dataset) != 7140:
        raise RuntimeError(f"Expected full 7140 windows, got {len(val_loader.dataset)}")
    subjects = extract_window_subjects(val_loader, set(info["validation_subject_ids"]))
    model = TargetSafeHistoryB2(to_namespace(cfg)).to(device)
    if model.history_dim != 64:
        raise RuntimeError("Unexpected GRU history dimension")
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("PyTorch with torch.load(weights_only=True) is required") from exc
    if "model_state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint does not contain model_state_dict")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if int(checkpoint.get("epoch", -1)) != int(summary["best_epoch"]):
        raise RuntimeError("Checkpoint epoch differs from selected best epoch")

    rp, rt, fp, ft, previous = collect(model, val_loader, device)
    if len(rp) != len(subjects):
        raise RuntimeError("Prediction and subject indices are misaligned")
    whole = summarize(rp, rt, fp, ft, previous)
    expected = float(summary["best_val_combined_mse"])
    actual = whole["combined_model_mse"]
    if abs(actual - expected) > 1e-4:
        raise RuntimeError(f"Checkpoint fidelity failure: recalculated {actual:.8f}, saved {expected:.8f}")
    per_subject = {}
    for sid in sorted(set(subjects.tolist())):
        index = subjects == sid
        per_subject[str(sid)] = summarize(rp[index], rt[index], fp[index], ft[index], previous[index])
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_root / f"b2_h1_delta_fold{fold:02d}_{now}"
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "scope": "CASE-V1 development-only held-out-participant evaluation",
        "model": "B2 H1 + Delta lambda10 oracle-lagged VA ratio4",
        "interpretation": "Historical validation VA labels are oracle context, not deployable predicted history",
        "fold": fold, "validation_subject_ids": info["validation_subject_ids"],
        "checkpoint": str(ckpt_path), "checkpoint_sha256": sha256(ckpt_path),
        "saved_best_epoch": summary["best_epoch"],
        "expected_combined_mse": expected, "recalculated_combined_mse": actual,
        "config_sha256": sha256(cfg_path), "adapter_sha256": adapter_hash,
        "fold_manifest_sha256": sha256(args.fold_manifest),
        "test_set_accessed": False,
        "notes": [
            "CCC on pooled future levels is not trajectory-change CCC",
            "Within-horizon deltas exclude future step 1 (baseline for each window)",
            "Overlap among sliding windows makes them non-independent",
            "Single fold; no across-fold generalization claim",
            "Persistence has identical access to latest annotated VA y_(t-1)",
        ],
        "overall": whole, "per_subject": per_subject,
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    subject_rows = []
    for sid, scores in per_subject.items():
        for label in LABELS:
            subject_rows.append({
                "subject_id": sid, "label": label, "n_windows": scores["n_windows"],
                "recognition_mse": scores["recognition"][label]["model"]["mse"],
                "forecast_mse": scores["forecast"][label]["model"]["mse"],
                "oracle_persistence_mse": scores["forecast"][label]["oracle_previous_persistence"]["mse"],
                "recognition_hold_mse": scores["forecast"][label]["recognition_hold"]["mse"],
                "forecast_minus_oracle_mse": scores["forecast"][label]["model_minus_oracle_mse"],
                "change_ccc": scores["delta"][label]["ccc"],
                "delta_std_ratio": scores["delta"][label]["prediction_to_truth_std_ratio"],
            })
    write_csv(output / "per_subject.csv", subject_rows, list(subject_rows[0]))
    horizon_rows = []
    for step in whole["horizon"]:
        for label in LABELS:
            horizon_rows.append({
                "step": step["step"], "label": label,
                "model_mse": step[label]["model"]["mse"],
                "oracle_persistence_mse": step[label]["oracle_previous_persistence"]["mse"],
                "recognition_hold_mse": step[label]["recognition_hold"]["mse"],
                "model_ccc": step[label]["model"]["ccc"],
            })
    write_csv(output / "per_horizon.csv", horizon_rows, list(horizon_rows[0]))
    md = [
        "# CASE-V1 B2 H1 + Delta — held-out-participant trajectory evaluation", "",
        f"- Development Fold: **{fold}**; participants: {info['validation_subject_ids']}",
        f"- Best checkpoint epoch: **{summary['best_epoch']}**", 
        f"- Recomputed four-term combined MSE: **{actual:.6f}** (saved {expected:.6f})", 
        f"- Full validation windows: **{len(rp)}**", "",
        "## Comparison against input-matched oracle persistence", "",
        "| Label | H1 forecast MSE | Oracle persistence MSE | H1 − oracle | Change CCC | Delta SD ratio |", 
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        f = whole["forecast"][label]
        d = whole["delta"][label]
        fmt = lambda x: "undefined" if x is None else f"{x:.5f}"
        md.append(f"| {label} | {f['model']['mse']:.6f} | {f['oracle_previous_persistence']['mse']:.6f} | {f['model_minus_oracle_mse']:+.6f} | {fmt(d['ccc'])} | {fmt(d['prediction_to_truth_std_ratio'])} |")
    md.extend(["", "## Interpretation rules", "",
        "- Negative H1-minus-oracle MSE means H1 improves upon persistence; positive means worse.",
        "- Strong level CCC alone does not establish forecasting of within-horizon change.",
        "- This is an oracle-label-history experiment, **not** a prediction-only deployment test.",
        "- The participant split is held out from training, but the model is supplied previous annotations from those participants.",
        "- This development-fold checkpoint was selected using the same validation data; it is not an unbiased final-test estimate.",
        "- CASE-V1 preprocessing and its acknowledged limitations remain unchanged.", "",
        "## Provenance", "",
        f"- Checkpoint SHA256: `{sha256(ckpt_path)}`", 
        f"- Fold manifest SHA256: `{sha256(args.fold_manifest)}`", 
        f"- Adapter SHA256: `{adapter_hash}`", "",
        "See `evaluation.json`, `per_subject.csv`, and `per_horizon.csv` for exact values.", ""])
    (output / "case_b2_delta_h1_trajectory_evaluation_report.md").write_text("\n".join(md), encoding="utf-8")
    print("EVALUATION PASS", output, flush=True)
    print("Combined MSE:", actual, "saved:", expected, flush=True)
    for label in LABELS:
        print(label, "forecast-minus-oracle MSE:",
              whole["forecast"][label]["model_minus_oracle_mse"],
              "change CCC:", whole["delta"][label]["ccc"], flush=True)


if __name__ == "__main__":
    main()
