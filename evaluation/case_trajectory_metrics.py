"""Reusable continuous-affect recognition and forecasting metrics.

All calculations accept NumPy arrays in stored CASE-V1 label units.
No assumptions are made about the numerical scale of valence/arousal.

Definitions
-----------
- Full forecast MSE: across all windows and all horizon positions.
- Within-horizon delta: forecast[k] - forecast[0], k=1...H-1.
- Delta CCC: CCC over corresponding within-horizon differences.
- Information-matched oracle persistence: repeat y_(t-1), the latest
  history label supplied to H1, at every forecast position.
- Recognition hold: repeat model-predicted y_t, an H0-compatible reference.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

LABELS = ("valence", "arousal")


def concordance(pred: np.ndarray, truth: np.ndarray) -> float | None:
    """Lin's concordance coefficient, or None for degenerate data."""
    a = np.asarray(pred, dtype=np.float64).reshape(-1)
    b = np.asarray(truth, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or not a.size:
        raise ValueError("CCC requires nonempty, identically shaped arrays")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite values in CCC inputs")
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var()), float(b.var())
    cov = float(np.mean((a - ma) * (b - mb)))
    denominator = va + vb + (ma - mb) ** 2
    return None if denominator <= 1e-15 else float(2 * cov / denominator)


def pearson(pred: np.ndarray, truth: np.ndarray) -> float | None:
    """Pearson correlation, or None for zero-variance data."""
    a = np.asarray(pred, dtype=np.float64).reshape(-1)
    b = np.asarray(truth, dtype=np.float64).reshape(-1)
    va, vb = float(a.var()), float(b.var())
    if va <= 1e-15 or vb <= 1e-15:
        return None
    return float(np.mean((a - a.mean()) * (b - b.mean())) / math.sqrt(va * vb))


def regression(pred: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    """Global regression scores across all supplied dimensions."""
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(truth, dtype=np.float64)
    if a.shape != b.shape or not a.size:
        raise ValueError(f"Prediction/target shape mismatch: {a.shape}/{b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite prediction/target")
    error = a - b
    mse = float(np.mean(np.square(error)))
    return {
        "n": int(a.size), "mse": mse, "rmse": math.sqrt(mse),
        "mae": float(np.mean(np.abs(error))),
        "ccc": concordance(a, b), "pcc": pearson(a, b),
        "target_std": float(b.std()), "prediction_std": float(a.std()),
    }


def summarize(rec_pred: np.ndarray, rec_true: np.ndarray,
              fore_pred: np.ndarray, fore_true: np.ndarray,
              last_allowed: np.ndarray) -> dict[str, Any]:
    """Evaluate model, information-matched persistence, and recognition hold.

    Shapes: recognition and last_allowed [N,2], future [N,H,2], H>=2.
    """
    rp = np.asarray(rec_pred, dtype=np.float64)
    rt = np.asarray(rec_true, dtype=np.float64)
    fp = np.asarray(fore_pred, dtype=np.float64)
    ft = np.asarray(fore_true, dtype=np.float64)
    previous = np.asarray(last_allowed, dtype=np.float64)
    if rp.ndim != 2 or rp.shape[1] != 2 or rt.shape != rp.shape or previous.shape != rp.shape:
        raise ValueError("Recognition inputs must all have shape [N,2]")
    if fp.ndim != 3 or fp.shape != ft.shape or fp.shape[0] != len(rp) or fp.shape[1] < 2 or fp.shape[2] != 2:
        raise ValueError("Future arrays must match shape [N,H,2], H>=2")
    oracle = np.broadcast_to(previous[:, None, :], fp.shape)
    hold = np.broadcast_to(rp[:, None, :], fp.shape)
    out: dict[str, Any] = {
        "n_windows": len(rp), "horizon_steps": fp.shape[1],
        "recognition": {}, "forecast": {}, "delta": {}, "horizon": [],
    }
    scores = []
    for j, label in enumerate(LABELS):
        out["recognition"][label] = {
            "model": regression(rp[:, j], rt[:, j]),
            "oracle_previous": regression(previous[:, j], rt[:, j]),
        }
        forecast_scores = {
            "model": regression(fp[:, :, j], ft[:, :, j]),
            "oracle_previous_persistence": regression(oracle[:, :, j], ft[:, :, j]),
            "recognition_hold": regression(hold[:, :, j], ft[:, :, j]),
        }
        forecast_scores["model_minus_oracle_mse"] = (
            forecast_scores["model"]["mse"] - forecast_scores["oracle_previous_persistence"]["mse"]
        )
        forecast_scores["model_minus_recognition_hold_mse"] = (
            forecast_scores["model"]["mse"] - forecast_scores["recognition_hold"]["mse"]
        )
        out["forecast"][label] = forecast_scores
        scores.extend((out["recognition"][label]["model"]["mse"], forecast_scores["model"]["mse"]))
        pred_delta = fp[:, 1:, j] - fp[:, :1, j]
        true_delta = ft[:, 1:, j] - ft[:, :1, j]
        delta_score = regression(pred_delta, true_delta)
        true_std = float(true_delta.std())
        delta_score["prediction_to_truth_std_ratio"] = (
            float(pred_delta.std()) / true_std if true_std > 1e-15 else None
        )
        out["delta"][label] = delta_score
    out["combined_model_mse"] = float(sum(scores))
    out["combined_oracle_persistence_mse"] = float(sum(
        out["recognition"][label]["oracle_previous"]["mse"]
        + out["forecast"][label]["oracle_previous_persistence"]["mse"]
        for label in LABELS
    ))
    for step in range(fp.shape[1]):
        entry: dict[str, Any] = {"step": step + 1}
        for j, label in enumerate(LABELS):
            entry[label] = {
                "model": regression(fp[:, step, j], ft[:, step, j]),
                "oracle_previous_persistence": regression(oracle[:, step, j], ft[:, step, j]),
                "recognition_hold": regression(hold[:, step, j], ft[:, step, j]),
            }
        out["horizon"].append(entry)
    return out
