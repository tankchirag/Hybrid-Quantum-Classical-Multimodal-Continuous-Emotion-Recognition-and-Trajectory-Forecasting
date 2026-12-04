#!/usr/bin/env python3
"""Read-only development-fold CASE-V2 B2 checkpoint diagnostics.

Evaluate recognition and 20-step forecasting for train and/or validation using
existing V2 manifest indices. Include subject-wise, step-wise, prediction
change and recognition-hold diagnostics. Never accesses subjects 26-30.

Example (inside a SLURM GPU allocation):
 python -u -m tools.diagnostics.evaluate_case_v2_b2_checkpoint \
   --run runs/case_v2/b2/fold_01/20261204_155800_999479 \
   --dataset-root /hpc/faststorage/chandrayan/thesis_case_v2/dataset \
   --splits validation --device cuda --batch-size 8 \
   --output-dir runs/case_v2/diagnostics/fold01_12162_validation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LABELS = ("valence", "arousal")
TASKS = ("recognition", "forecasting", "recognition_hold")
EXPECTED = {"train": (28400, set(range(6, 26))),
            "validation": (7100, set(range(1, 6)))}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(truth, predicted):
    """Population CCC/MSE, preserving the original CASE-V1 metric convention."""
    y = np.asarray(truth, dtype=np.float64).reshape(-1)
    p = np.asarray(predicted, dtype=np.float64).reshape(-1)
    require(y.size > 0 and y.shape == p.shape, "Metric arrays empty/mismatched")
    require(np.isfinite(y).all() and np.isfinite(p).all(), "Nonfinite prediction/target")
    my, mp = y.mean(), p.mean()
    vy, vp = np.mean((y - my) ** 2), np.mean((p - mp) ** 2)
    cov = np.mean((y - my) * (p - mp))
    denom = vy + vp + (my - mp) ** 2 + 1e-8
    pcc = float(cov / math.sqrt(vy * vp)) if vy > 1e-12 and vp > 1e-12 else None
    mse = float(np.mean((y - p) ** 2))
    return {"n": int(y.size), "ccc": float(2 * cov / denom), "pcc": pcc,
            "mse": mse, "rmse": math.sqrt(mse),
            "mae": float(np.mean(np.abs(y - p))),
            "target_mean": float(my), "prediction_mean": float(mp),
            "target_std": math.sqrt(float(vy)), "prediction_std": math.sqrt(float(vp))}


def move(value, device):
    import torch
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(move(item, device) for item in value)
    return value


def init_records():
    return {task: {label: {"target": [], "prediction": []} for label in LABELS}
            for task in TASKS}


def append(records, task, label, y, p):
    records[task][label]["target"].append(np.asarray(y))
    records[task][label]["prediction"].append(np.asarray(p))


def summarise(records):
    return {task: {label: metrics(np.concatenate(rec["target"]),
                                   np.concatenate(rec["prediction"]))
                   for label, rec in labels.items()}
            for task, labels in records.items()}


def evaluate_split(model, dataset_root, split, device, batch_size, max_batches):
    import torch
    from torch.utils.data import DataLoader
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset

    ds = CaseV2IndexedDataset(dataset_root, split, cache_size=1)
    expected_count, expected_subjects = EXPECTED[split]
    require(len(ds) == expected_count, f"Unexpected {split} window count: {len(ds)}")
    subjects = {row[4] for row in ds.rows}
    require(subjects == expected_subjects, f"Incorrect {split} subjects: {subjects}")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    global_records = init_records()
    by_subject = defaultdict(init_records)
    horizon = {label: [{"target": [], "prediction": []} for _ in range(20)]
               for label in LABELS}
    delta = {label: {"target": [], "prediction": []} for label in LABELS}
    curve_std = {label: {"target": [], "prediction": []} for label in LABELS}
    pos = 0
    batches = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if max_batches and batches >= max_batches:
                break
            n = len(batch["recognition_targets"]["continuous"]["valence"])
            ids = [row[4] for row in ds.rows[pos:pos+n]]
            require(len(ids) == n, "Index alignment failure")
            on_device = move(batch, device)
            output = model(on_device)
            for label in LABELS:
                r = output["recognition"]["continuous"][label]
                ry = on_device["recognition_targets"]["continuous"][label]
                f = output["forecasting"]["continuous"][label]
                fy = on_device["forecast_targets"]["continuous"][label]
                require(tuple(r.shape) == (n,) and tuple(ry.shape) == (n,),
                        f"Recognition shape mismatch: {label}: {tuple(r.shape)}/{tuple(ry.shape)}")
                require(tuple(f.shape) == (n, 20) and tuple(fy.shape) == (n, 20),
                        f"Forecast shape mismatch: {label}: {tuple(f.shape)}/{tuple(fy.shape)}")
                rec = r.detach().cpu().numpy()
                r_true = ry.detach().cpu().numpy()
                fore = f.detach().cpu().numpy()
                f_true = fy.detach().cpu().numpy()
                hold = np.repeat(rec[:, None], 20, axis=1)
                for task, target, prediction in (("recognition", r_true, rec),
                                                 ("forecasting", f_true, fore),
                                                 ("recognition_hold", f_true, hold)):
                    append(global_records, task, label, target, prediction)
                    for i, subject in enumerate(ids):
                        append(by_subject[subject], task, label,
                               target[i:i+1], prediction[i:i+1])
                for h in range(20):
                    horizon[label][h]["target"].append(f_true[:, h])
                    horizon[label][h]["prediction"].append(fore[:, h])
                delta[label]["target"].append(f_true - f_true[:, :1])
                delta[label]["prediction"].append(fore - fore[:, :1])
                curve_std[label]["target"].append(np.std(f_true, axis=1))
                curve_std[label]["prediction"].append(np.std(fore, axis=1))
            pos += n
            batches += 1
            if batches <= 2 or batches % 250 == 0:
                print(f"{split}: batches={batches} windows={pos}", flush=True)
    require(pos > 0, "Empty split")
    require(max_batches or pos == expected_count, "Incomplete full-split evaluation")
    global_metrics = summarise(global_records)
    per_subject = {str(sid): summarise(records) for sid, records in sorted(by_subject.items())}
    horizon_metrics = {label: [metrics(np.concatenate(item["target"]),
                                       np.concatenate(item["prediction"]))
                               for item in horizon[label]] for label in LABELS}
    change = {label: metrics(np.concatenate(delta[label]["target"]),
                             np.concatenate(delta[label]["prediction"]))
              for label in LABELS}
    curve = {label: {"mean_true_within_window_sd": float(np.concatenate(curve_std[label]["target"]).mean()),
                     "mean_pred_within_window_sd": float(np.concatenate(curve_std[label]["prediction"]).mean())}
             for label in LABELS}
    for label in LABELS:
        t = curve[label]["mean_true_within_window_sd"]
        curve[label]["within_window_sd_ratio"] = (
            curve[label]["mean_pred_within_window_sd"] / t if t > 0 else None)
    hold_improvement = {
        label: {"forecast_mse": global_metrics["forecasting"][label]["mse"],
                "recognition_hold_mse": global_metrics["recognition_hold"][label]["mse"],
                "forecast_minus_hold_mse": global_metrics["forecasting"][label]["mse"] -
                                           global_metrics["recognition_hold"][label]["mse"]}
        for label in LABELS
    }
    obj = sum(global_metrics[task][label]["mse"]
              for task in ("recognition", "forecasting") for label in LABELS)
    return {"split": split, "windows": pos, "batches": batches,
            "partial": bool(max_batches), "subjects": sorted(per_subject.keys(), key=int),
            "checkpoint_objective_mse": obj, "global": global_metrics,
            "per_subject": per_subject, "per_horizon": horizon_metrics,
            "within_horizon_change": change, "per_window_trajectory_variation": curve,
            "recognition_hold_comparison": hold_improvement}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation"), default=["validation"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.max_batches < 0:
        parser.error("Require positive batch size and nonnegative max-batches")
    require(args.run.is_dir(), f"Missing run: {args.run}")
    require(args.dataset_root.is_dir(), f"Missing dataset: {args.dataset_root}")
    require(not args.output_dir.exists(), "Refusing to overwrite existing output directory")
    summary = json.loads((args.run / "summary.json").read_text())
    protocol = json.loads((args.run / "protocol.json").read_text())
    require(summary["status"] == "TRAIN_COMPLETE" and summary["fold"] == 1, "Not a completed Fold1 run")
    require(summary["test_subjects_accessed"] is False and
            protocol["test_subjects_accessed"] is False, "Sealed-test provenance violation")
    for split, expected in (("train", "train"), ("validation", "validation")):
        csv_path = args.dataset_root / "processed_v2" / "manifests" / f"fold1_{split}.csv"
        require(csv_path.is_file(), f"Missing split manifest: {csv_path}")
        require(digest(csv_path) == protocol["manifest_sha256"][expected],
                f"Split manifest changed: {split}")
    import torch
    from training.base_training_script import to_namespace
    from models.wrappers.case_v2_b2 import CaseV2B2
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    # This project-generated checkpoint is trusted. Never load arbitrary .pt files.
    ckpt = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    require(int(ckpt["epoch"]) == int(summary["best_epoch"]), "Checkpoint epoch mismatch")
    config = protocol["config"]
    require(config["history"]["enabled"] is False and
            config["history_encoder"]["enabled"] is False, "Privileged history is enabled")
    model = CaseV2B2(to_namespace(config))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(args.device).eval()
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "checkpoint": str(args.run / "best.pt"),
              "checkpoint_sha256": digest(args.run / "best.pt"),
              "source_commit": protocol.get("git_commit", "not_recorded"),
              "checkpoint_epoch": ckpt["epoch"], "splits": {},
              "definitions": {
                  "recognition_hold": "Model-estimated current VA repeated for 20 future steps, no oracle labels",
                  "within_horizon_change": "Future value at horizon h minus first future-step value",
                  "per_window_trajectory_variation": "Average per-window SD across 20 steps; probes flatness",
                  "caution": "Overlapping windows are correlated; subject-level results and matched V1 comparison required"},
              "sealed_test_accessed": False}
    for split in args.splits:
        result = evaluate_split(model, args.dataset_root, split, args.device,
                                args.batch_size, args.max_batches)
        report["splits"][split] = result
        if split == "validation" and not args.max_batches:
            recorded = summary["best_validation_combined_mse"]
            current = result["checkpoint_objective_mse"]
            require(math.isclose(current, recorded, rel_tol=1e-4, abs_tol=1e-5),
                    f"Validation checkpoint score mismatch: computed={current}, original={recorded}")
            print(f"PASS: checkpoint full-validation MSE {current:.6f} matches original {recorded:.6f}", flush=True)
    if "train" in report["splits"] and "validation" in report["splits"] and not args.max_batches:
        tr = report["splits"]["train"]["checkpoint_objective_mse"]
        val = report["splits"]["validation"]["checkpoint_objective_mse"]
        report["generalisation_gap"] = {"train_inference_mse": tr, "validation_inference_mse": val,
                                        "validation_minus_train_mse": val-tr, "validation_divided_by_train":val/tr if tr else None}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    subject_rows = []
    horizon_rows = []
    for split, result in report["splits"].items():
        for sid, tasks in result["per_subject"].items():
            for task, labels in tasks.items():
                for label, ms in labels.items():
                    subject_rows.append({"split": split, "subject": sid, "task": task,
                                         "label": label, "n": ms["n"], "mse": ms["mse"], "ccc": ms["ccc"]})
        for label, horizons in result["per_horizon"].items():
            for i, ms in enumerate(horizons, 1):
                horizon_rows.append({"split": split, "label": label, "horizon_step": i,
                                     "seconds": i/2, "mse": ms["mse"], "ccc": ms["ccc"],
                                     "prediction_std": ms["prediction_std"], "target_std": ms["target_std"]})
    write_csv(args.output_dir / "by_subject.csv", subject_rows)
    write_csv(args.output_dir / "by_horizon.csv", horizon_rows)
    print("EVALUATION_COMPLETE", args.output_dir, flush=True)
    for split, result in report["splits"].items():
        print(f"{split}: windows={result['windows']}, MSE={result['checkpoint_objective_mse']:.6f}", flush=True)
        for label, cmp in result["recognition_hold_comparison"].items():
            print(f"  {label}: forecast_minus_hold_mse={cmp['forecast_minus_hold_mse']:+.6f}, "
                  f"within_window_SD_ratio={result['per_window_trajectory_variation'][label]['within_window_sd_ratio']}", flush=True)


if __name__ == "__main__":
    main()
