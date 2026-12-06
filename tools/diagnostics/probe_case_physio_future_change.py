"""CASE H0 physiology-only, subject-disjoint future-change feasibility probe.

Uses hand-crafted statistics of the eight physiological input tensors, fits a
fixed-regularization ridge regressor on Fold 1 training subjects, and evaluates
unseen Fold 1 validation subjects. Does not read the sealed test split, and
never gives emotion labels to the predictor as features.

Run from repository root with PYTHONPATH=. python tools/diagnostics/probe_case_physio_future_change.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from datasets.wrappers.case_training_dataset import CaseTrainingDataset
from datasets.loaders.collate import collate

CHANNELS = ("ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap")
LABELS = ("valence", "arousal")


def summarize_tensor(t: torch.Tensor) -> np.ndarray:
    """Six physiology-only statistics for each channel and window."""
    t = torch.as_tensor(t, dtype=torch.float32)
    if t.ndim < 2:
        raise ValueError(f"Expected batch/time dimensions; got {tuple(t.shape)}")
    z = t.reshape(t.shape[0], t.shape[1], -1)
    # First summarize any raw samples inside each 0.5-s timestep.
    means = z.mean(dim=2)
    stds = z.std(dim=2, unbiased=False)
    feats = torch.stack((
        means.mean(1), means.std(1, unbiased=False),
        means[:, -1] - means[:, 0],
        means[:, :max(1, means.shape[1]//2)].mean(1),
        means[:, means.shape[1]//2:].mean(1),
        stds.mean(1),
    ), dim=1)
    return feats.cpu().numpy().astype(np.float64)


def load_split(root: Path, split: str, stride: int, batch_size: int):
    ds = CaseTrainingDataset(dataset_root=str(root), split=split)
    selection = list(range(0, len(ds), stride))
    loader = DataLoader(Subset(ds, selection), batch_size=batch_size,
                        shuffle=False, num_workers=0, collate_fn=collate)
    xs, ys, subject_ids = [], [], []
    names = None
    for batch in loader:
        mods = batch["modalities"]
        if names is None:
            names = tuple(k for k in CHANNELS if k in mods)
            if set(names) != set(CHANNELS):
                raise RuntimeError(f"Expected exactly eight channels, got {tuple(mods)}")
        xs.append(np.concatenate([summarize_tensor(mods[k]) for k in names], axis=1))
        current = np.column_stack([
            torch.as_tensor(batch["recognition_targets"]["continuous"][k]).cpu().numpy()
            for k in LABELS
        ])
        future = np.stack([
            torch.as_tensor(batch["forecast_targets"]["continuous"][k]).cpu().numpy()
            for k in LABELS
        ], axis=-1)
        if future.shape[1] != 20:
            raise RuntimeError(f"Expected 20 forecast steps, got {future.shape}")
        # Labels ONLY appear on the prediction-target side of the experiment.
        ys.append(np.concatenate((current[:, None, :], future), axis=1))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError("Nonfinite values")
    return x, y, len(ds)


def fit_ridge(x_train, y_train, x_val, alpha: float):
    xm, xs = x_train.mean(0), x_train.std(0)
    xs = np.maximum(xs, 1e-8)
    xt = np.clip((x_train - xm) / xs, -20, 20)
    xv = np.clip((x_val - xm) / xs, -20, 20)
    ym = y_train.mean(0)
    design = np.column_stack([np.ones(len(xt)), xt])
    design_val = np.column_stack([np.ones(len(xv)), xv])
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0  # Do not penalize the intercept.
    weights = np.linalg.solve(design.T @ design + reg,
                              design.T @ (y_train - ym))
    return design_val @ weights + ym


def score(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mse = float(np.mean((pred - truth) ** 2))
    pv, tv = float(pred.var()), float(truth.var())
    cov = float(np.mean((pred - pred.mean()) * (truth - truth.mean())))
    denominator = pv + tv + (float(pred.mean()) - float(truth.mean()))**2
    ccc = None if denominator <= 1e-15 else 2 * cov / denominator
    pcc = None if pv <= 1e-15 or tv <= 1e-15 else cov / np.sqrt(pv * tv)
    return {"mse": mse, "ccc": ccc, "pcc": pcc,
            "pred_std": float(pred.std()), "true_std": float(truth.std())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold-root", type=Path, default=Path("runs/case_b2_cv_folds/20261126/fold_01"))
    p.add_argument("--output", type=Path, default=Path("runs/case_forecast_feasibility/fold01_physio_ridge.json"))
    p.add_argument("--stride", type=int, default=10, help="Use every Nth window, avoiding most overlap")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--alpha", type=float, default=100.0)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if args.stride < 1 or args.alpha <= 0 or args.batch_size < 1:
        p.error("Invalid stride/alpha/batch-size")
    torch.set_num_threads(2)
    xtr, ytr, ntr = load_split(args.fold_root, "train", args.stride, args.batch_size)
    xva, yva, nva = load_split(args.fold_root, "val", args.stride, args.batch_size)
    if ntr != 28560 or nva != 7140:
        raise RuntimeError(f"Unexpected fold size: train {ntr}, val {nva}")
    report = {"protocol": "physiology-only input; label delta targets; subject-disjoint Fold 1",
              "fold_root": str(args.fold_root.resolve()), "stride": args.stride,
              "alpha_fixed": args.alpha, "feature_count": int(xtr.shape[1]),
              "train_windows_sampled": len(xtr), "val_windows_sampled": len(xva),
              "test_accessed": False, "results": {}}
    print(f"Loaded: train={len(xtr)}, val={len(xva)}, physiological features={xtr.shape[1]}")
    for seconds, step in ((2, 3), (5, 9), (10, 19)):
        # y[:, 0, :] is recognition truth at t; y[:, 1:, :] future t+0.5,...,t+10.
        target_train = ytr[:, step + 1, :] - ytr[:, 0, :]
        target_val = yva[:, step + 1, :] - yva[:, 0, :]
        pred = fit_ridge(xtr, target_train, xva, args.alpha)
        entry = {}
        for j, label in enumerate(LABELS):
            model = score(pred[:, j], target_val[:, j])
            persistence = score(np.zeros_like(target_val[:, j]), target_val[:, j])
            model["improvement_over_zero_delta_fraction"] = (
                1.0 - model["mse"] / max(persistence["mse"], 1e-15)
            )
            entry[label] = {"ridge": model, "zero_change_baseline": persistence}
            print(f"{seconds}s {label}: ridge_MSE={model['mse']:.6f} "
                  f"zero_delta_MSE={persistence['mse']:.6f} "
                  f"CCC={model['ccc']} PCC={model['pcc']} "
                  f"improvement={model['improvement_over_zero_delta_fraction']:.1%}", flush=True)
        report["results"][f"{seconds}s"] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
    print("Saved", args.output)

if __name__ == "__main__":
    main()
