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


def dynamic_features(x):
    """For each physiology channel: window SD, endpoint change, half-window drift, within-timestep SD.

    This is within-window feature engineering; never uses labels or participant IDs.
    """
    z = x.reshape(len(x), len(CHANNELS), 6)
    derived = np.stack((z[:, :, 1], z[:, :, 2], z[:, :, 4] - z[:, :, 3], z[:, :, 5]), axis=-1)
    return derived.reshape(len(x), -1)


def in_sample_ridge(x_train, y_train, alpha):
    # Fit and score in-sample, only as a diagnostic of model capacity.
    return fit_ridge(x_train, y_train, x_train, alpha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold-root", type=Path, default=Path("runs/case_b2_cv_folds/20261126/fold_01"))
    p.add_argument("--output", type=Path, default=Path("runs/case_forecast_feasibility/fold01_physio_dynamic_ablation.json"))
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--alpha", type=float, default=100.0)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.stride < 1 or args.alpha <= 0:
        p.error("Invalid stride/alpha")
    torch.set_num_threads(2)
    xtr, ytr, ntr = load_split(args.fold_root, "train", args.stride, 32)
    xva, yva, nva = load_split(args.fold_root, "val", args.stride, 32)
    if (ntr, nva) != (28560, 7140):
        raise RuntimeError(f"Unexpected fold size: {(ntr, nva)}")
    results = {}
    for variant, a, b in (("original_48", xtr, xva), ("within_window_dynamic_32", dynamic_features(xtr), dynamic_features(xva))):
        results[variant] = {}
        print("\nFEATURES", variant, a.shape[1], flush=True)
        for seconds, step in ((2, 3), (5, 9), (10, 19)):
            ytrain = ytr[:, step+1, :] - ytr[:, 0, :]
            yval = yva[:, step+1, :] - yva[:, 0, :]
            pred_train = in_sample_ridge(a, ytrain, args.alpha)
            pred_val = fit_ridge(a, ytrain, b, args.alpha)
            sub = {}
            for j, label in enumerate(LABELS):
                tr = score(pred_train[:, j], ytrain[:, j])
                va = score(pred_val[:, j], yval[:, j])
                zero = score(np.zeros_like(yval[:, j]), yval[:, j])
                improvement = 1 - va['mse'] / zero['mse']
                sub[label] = {'train':tr, 'validation':va, 'zero_change_validation':zero, 'validation_improvement':improvement}
                print(f"{seconds}s {label}: train_MSE={tr['mse']:.6f} val_MSE={va['mse']:.6f} baseline={zero['mse']:.6f} improvement={improvement:+.1%} change_CCC={va['ccc']:.4f}", flush=True)
            results[variant][f"{seconds}s"] = sub
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        json.dump({'fold':1,'training_participants':list(range(6,26)),'validation_participants':list(range(1,6)), 'stride':args.stride, 'alpha':args.alpha, 'test_accessed':False, 'results':results}, out, indent=2, allow_nan=False)
    print('Saved', args.output, flush=True)

if __name__ == '__main__':
    main()
