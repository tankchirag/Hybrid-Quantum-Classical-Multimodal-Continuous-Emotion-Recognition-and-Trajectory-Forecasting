"""Read-only CASE development experiments and cutoff-safe metric definitions."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from datasets.preprocessing.case_causal import CHANNELS, HISTORY_STEPS, FORECAST_STEPS, sha256_stream
from evaluation.case_trajectory_metrics import LABELS, regression


SUBJECTS = {"train": set(range(6, 26)), "validation": set(range(1, 6))}


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def manifest_groups(root, split):
    """Validate all identities before opening any participant artifact."""
    path = root / "processed_v2" / "manifests" / f"fold1_{split}.csv"
    groups = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            s, v, k = (int(row[n]) for n in ("subject_id", "video_id", "v1_window_start"))
            if (s not in SUBJECTS[split] or not 1 <= v <= 8 or k < 1
                    or row["split"] != split or int(row["frame_start"]) != k - 1
                    or (int(row["observation_steps"]), int(row["forecast_steps"])) != (120, 20)):
                raise ValueError("Invalid CASE Fold 1 identity or temporal contract")
            groups.setdefault((s, v), []).append(k)
    if {s for s, _ in groups} != SUBJECTS[split]:
        raise ValueError("Incomplete CASE Fold 1 participant set")
    for starts in groups.values():
        if sorted(starts) != list(range(1, len(starts) + 1)):
            raise ValueError("Missing or duplicate historical window keys")
    return path, groups


def channel_features(x):
    """Endpoint, trailing level, variability, slope and slow level per channel."""
    if x.ndim != 3 or x.shape[1:] != (HISTORY_STEPS, len(CHANNELS)) or not np.isfinite(x).all():
        raise ValueError("Invalid scalar observation history")
    recent = x[:, -20:]
    t = np.arange(20) * .5
    t -= t.mean()
    slope = np.einsum("ntc,t->nc", recent, t) / (t @ t)
    return np.concatenate([x[:, -1], recent.mean(1), recent.std(1), slope, x.mean(1)], axis=1)


@dataclass
class Observations:
    keys: np.ndarray
    features: np.ndarray
    phase: np.ndarray
    current: np.ndarray
    future: np.ndarray
    input_contract: str


def align_predictions(observed_keys, prediction_keys, recognition, future):
    """Align independent predictions by exact subject, video, start and cutoff."""
    registered = [tuple(row) for row in observed_keys]
    supplied = [tuple(row) for row in prediction_keys]
    if (len(registered) != len(set(registered)) or len(supplied) != len(set(supplied))
            or set(registered) != set(supplied)):
        raise ValueError("Prediction keys are incomplete, duplicated or misaligned")
    order = {key: i for i, key in enumerate(supplied)}
    indices = [order[key] for key in registered]
    if len(future) != len(supplied) or (recognition is not None and len(recognition) != len(supplied)):
        raise ValueError("Prediction arrays and keys have different row counts")
    return None if recognition is None else recognition[indices], future[indices]


def load_historical(v1_fold, v2_root, split):
    manifest, groups = manifest_groups(v2_root, split)
    scalar_manifest = v1_fold / "manifests" / f"{split}_manifest.csv"
    pieces = []
    provenance = []
    for (s, v), indices in sorted(groups.items()):
        starts = np.sort(indices)
        name = f"sub_{s:02d}_vid_{v:02d}.npz"
        source = v1_fold / "samples" / name
        target = v2_root / "processed" / "samples" / name
        timing = v2_root / "processed_v2" / "sequences" / name
        if any(path.resolve().name != name for path in (source, target, timing)):
            raise ValueError("Resolved source filename changes subject/video identity")
        with np.load(source, allow_pickle=False) as data, np.load(target, allow_pickle=False) as linked:
            if tuple(data[n].item() for n in ("subject_id", "video_id")) != (s, v):
                raise ValueError("Scalar identity mismatch")
            if tuple(linked[n].item() for n in ("subject_id", "video_id")) != (s, v):
                raise ValueError("Linked target identity mismatch")
            x, history, y = data["X"], data["label_history"], data["y"]
            if (x.shape != (len(starts) + 1, HISTORY_STEPS, len(CHANNELS))
                    or history.shape != (len(x), HISTORY_STEPS, 2)
                    or y.shape != (len(x), FORECAST_STEPS, 2)
                    or not np.isfinite(history).all() or not np.isfinite(y).all()
                    or not np.array_equal(history, linked["label_history"])
                    or not np.array_equal(y, linked["y"])):
                raise ValueError("Historical target or alignment mismatch")
            x = x[starts]
            current = history[starts, -1]
            future = y[starts]
        with np.load(timing, allow_pickle=False) as data:
            ticks = data["timestamps_ms"]
            if (tuple(data[n].item() for n in ("subject_id", "video_id")) != (s, v)
                    or data["v1_frame_index_offset"].item() != 1
                    or ticks.dtype.kind not in "iu" or ticks.shape != (len(starts) + HISTORY_STEPS - 1,)
                    or np.any(ticks % 500) or np.any(np.diff(ticks) != 500)):
                raise ValueError("Derived V2 timestamp or identity mismatch")
        cutoff = ticks[starts + HISTORY_STEPS - 2]
        keys = np.column_stack([np.full(len(starts), s), np.full(len(starts), v), starts, cutoff])
        # First derived frame precedes every forecast origin. No future-derived video length feature.
        phase = (cutoff - ticks[0]) / 1000
        vals = channel_features(x)
        pieces.append((keys, vals, phase, current, future))
        provenance.append({"file": name, "scalar_sha256": digest(source), "target_sha256": digest(target),
                           "derived_frames": len(ticks), "eligible_windows": len(starts),
                           "first_cutoff_ms": int(cutoff[0]), "last_cutoff_ms": int(cutoff[-1]),
                           "history_input_mean": x.mean((0, 1), dtype=float).tolist(),
                           "history_input_sd": x.std((0, 1), dtype=float).tolist()})
    return Observations(*(np.concatenate(column) for column in zip(*pieces)),
                        input_contract="historical_full_record_normalized_v1"), {
        "waveform_manifest_sha256": digest(manifest), "scalar_manifest_sha256": digest(scalar_manifest),
        "sequences": provenance,
    }


def ridge(train_x, train_y, validation_x, alpha=100.0):
    """Fit centering, scaling and coefficients on training rows only."""
    center, sd = train_x.mean(0), train_x.std(0)
    z = (train_x - center) / np.where(sd > 1e-10, sd, 1)
    vz = (validation_x - center) / np.where(sd > 1e-10, sd, 1)
    y = train_y.reshape(len(z), -1).astype(float)
    bias = y.mean(0)
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - bias))
    return (vz @ coef + bias).reshape((len(vz), *train_y.shape[1:]))


def phase_features(data):
    video = np.eye(8)[data.keys[:, 1] - 1]
    phase = data.phase[:, None] / 180
    return np.concatenate([video, video * phase, video * phase**2], axis=1)


def rotate_features(data, seed):
    """Within-video lag control preserving each feature vector and sequence dependence."""
    rng = np.random.default_rng(seed)
    rotated = data.features.copy()
    for pair in np.unique(data.keys[:, :2], axis=0):
        indices = np.flatnonzero((data.keys[:, :2] == pair).all(1))
        if len(indices) >= 2:
            offset = rng.integers(max(1, len(indices)//4), max(2, 3*len(indices)//4))
            rotated[indices] = data.features[np.roll(indices, offset)]
    return rotated


def hold(rec):
    return np.broadcast_to(rec[:, None], (len(rec), FORECAST_STEPS, len(LABELS)))


def baselines(train, val):
    if (set(train.keys[:, 0]) & set(val.keys[:, 0]) or train.input_contract != val.input_contract
            or not set(np.r_[train.keys[:, 0], val.keys[:, 0]]) <= set(range(1, 26))):
        raise ValueError("Probe splits or input contracts are incompatible")
    rmean = np.broadcast_to(train.current.mean(0), val.current.shape)
    fmean = np.broadcast_to(train.future.mean((0, 1)), val.future.shape)
    hmean = np.broadcast_to(train.future.mean(0), val.future.shape)
    rec = ridge(train.features, train.current, val.features)
    delta = train.future - train.current[:, None]
    perm = rotate_features(train, 42)
    phase_rec = ridge(phase_features(train), train.current, phase_features(val))
    return {
        "training_mean": (rmean, fmean),
        "training_horizon_mean": (rmean, hmean),
        "physiology_ridge_hold_zero_change": (rec, hold(rec)),
        "physiology_ridge_levels": (rec, ridge(train.features, train.future, val.features)),
        "physiology_ridge_changes": (rec, rec[:, None] + ridge(train.features, delta, val.features)),
        "blocked_rotate_ridge_changes": (rec, rec[:, None] + ridge(perm, delta, val.features)),
        "video_phase_ridge_shortcut": (phase_rec, ridge(phase_features(train), train.future, phase_features(val))),
        "oracle_true_current_persistence": (None, hold(val.current.copy())),
    }


def scores(pred, truth):
    out = regression(pred, truth)
    out["prediction_mean"] = float(pred.mean())
    out["target_mean"] = float(truth.mean())
    out["variance_ratio"] = (out["prediction_std"]/out["target_std"])**2 if out["target_std"] > 1e-12 else None
    return out


def evaluate(data, predictions):
    """All arrays are keyed by the same ordered observations. Oracle excluded from recognition."""
    rows = []
    subject_rows = []
    horizons = []
    subjects = data.keys[:, 0]
    for name, (rec, future) in predictions.items():
        if future.shape != data.future.shape or (rec is not None and rec.shape != data.current.shape):
            raise ValueError("Prediction shape does not match registered keys/horizons")
        for j, channel in enumerate(LABELS):
            truth, pred = data.future[:, :, j], future[:, :, j]
            analyses = [
                ("forecast", 0, pred, truth),
                ("adjacent_change", 0, np.diff(pred, axis=1), np.diff(truth, axis=1)),
                ("first_future_displacement", 0, pred[:, 1:] - pred[:, :1], truth[:, 1:] - truth[:, :1]),
            ]
            if rec is not None:
                now = data.current[:, j]
                estimate = rec[:, j]
                analyses.extend([
                    ("recognition", 0, estimate, now),
                    ("current_anchor_displacement", 0, pred - estimate[:, None], truth - now[:, None]),
                ])
                for h in range(FORECAST_STEPS):
                    analyses.append(("current_anchor_displacement", h+1, pred[:, h]-estimate, truth[:, h]-now))
            for h in range(FORECAST_STEPS):
                analyses.append(("forecast", h+1, pred[:, h], truth[:, h]))
                if h:
                    analyses.append(("first_future_displacement", h+1, pred[:, h]-pred[:, 0], truth[:, h]-truth[:, 0]))
            for task, step, p, y in analyses:
                key = {"method": name, "channel": channel, "task": task, "step": step}
                stat = scores(p, y)
                if task in ("forecast", "current_anchor_displacement") and rec is not None:
                    if task == "forecast":
                        reference = rec[:, j] if step else np.broadcast_to(rec[:, None, j], y.shape)
                        stat["mse_minus_recognition_hold"] = stat["mse"] - float(np.mean((reference-y)**2))
                if "displacement" in task or task == "adjacent_change":
                    zero = float(np.mean(y**2))
                    stat["zero_change_mse"] = zero
                    stat["skill_vs_zero_change"] = 1-stat["mse"]/zero if zero > 1e-15 else None
                if step:
                    horizons.append({**key, **stat})
                    continue
                groups = [{**key, "group": int(s), **scores(p[subjects == s], y[subjects == s])}
                          for s in np.unique(subjects)]
                subject_rows.extend(groups)
                result = {**key, **stat, "subject_count": len(groups)}
                for field in ("mse", "rmse", "ccc", "pcc"):
                    values = [g[field] for g in groups if g[field] is not None]
                    result[f"macro_{field}"] = float(np.mean(values)) if values else None
                    result[f"macro_{field}_defined_subjects"] = len(values)
                result["worst_subject_mse"] = max(g["mse"] for g in groups)
                result["subject_mse_sd"] = float(np.std([g["mse"] for g in groups]))
                rows.append(result)
    return rows, horizons, subject_rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def select(data, indices):
    return Observations(*(getattr(data, name)[indices] for name in
                          ("keys", "features", "phase", "current", "future")), data.input_contract)


def examples(out, val, predictions, prefix="ridge"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    t = np.arange(1, FORECAST_STEPS+1)*.5
    # Fixed quantile indices of true displacement, for illustrations rather than scoring.
    order = np.argsort(np.linalg.norm(val.future[:, -1] - val.current, axis=1), kind="stable")
    for column, quantile in enumerate((.1, .5, .9)):
        i = order[int(quantile*(len(order)-1))]
        for j, label in enumerate(LABELS):
            ax = axes[j, column]
            ax.plot(t, val.future[i, :, j], label="Target", color="black")
            for name in ("physiology_ridge_hold_zero_change", "physiology_ridge_changes", "offline_b2_v2"):
                if name in predictions:
                    ax.plot(t, predictions[name][1][i, :, j], label=name.replace("_", " "))
            ax.set_title(f"{label.title()} · change quantile {quantile:.0%}", fontsize=9)
            ax.set_xlabel("Seconds after cutoff")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(out / f"{prefix}_trajectory_examples.svg")
    plt.close(fig)


def run(v1_fold, v2_root, out):
    if out.exists():
        raise FileExistsError(out)
    train, p_train = load_historical(v1_fold, v2_root, "train")
    val, p_val = load_historical(v1_fold, v2_root, "validation")
    preds = baselines(train, val)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "data_provenance.json", {
        "contract": train.input_contract, "train_windows": len(train.keys), "validation_windows": len(val.keys),
        "source": "historical CASE-V1 Fold 1 paired with CASE-V2 development manifests",
        "verified": ["identity", "V1 and V2 target equality", "500 ms derived timestamps", "history/forecast cardinality"],
        "train": {k: v for k, v in p_train.items() if k != "sequences"},
        "validation": {k: v for k, v in p_val.items() if k != "sequences"},
        "scalar_target_and_timing_key_sha256": hashlib.sha256(
            json.dumps([p_train["sequences"], p_val["sequences"]], sort_keys=True).encode()).hexdigest(),
    })
    rows, horizons, subject_rows = evaluate(val, preds)
    write_csv(out / "forecast_baseline_comparison.csv", rows)
    write_csv(out / "forecast_horizon_metrics.csv", horizons)
    write_csv(out / "forecast_displacement_metrics.csv", [r for r in rows if "skill_vs_zero_change" in r])
    # Publish only anonymous group codes, with no row-level predictions or timestamps.
    aliases = {s: f"V{chr(65+i)}" for i, s in enumerate(np.unique(val.keys[:, 0]))}
    write_csv(out / "subject_macro_metrics.csv", [
        {**r, "group": aliases[r["group"]]} for r in subject_rows])
    source_groups = p_train["sequences"] + p_val["sequences"]
    shift = []
    for subject in np.unique(val.keys[:, 0]):
        group = [r for r in source_groups if r["file"].startswith(f"sub_{subject:02d}_")]
        counts = np.asarray([r["eligible_windows"] for r in group])
        means = np.asarray([r["history_input_mean"] for r in group])
        sd = np.asarray([r["history_input_sd"] for r in group])
        mean = np.average(means, axis=0, weights=counts)
        variance = np.average(sd**2 + (means-mean)**2, axis=0, weights=counts)
        for j, channel in enumerate(CHANNELS):
            shift.append({"group": aliases[subject], "modality": channel, "windows": int(counts.sum()),
                          "scalar_history_mean": mean[j], "scalar_history_sd": variance[j]**.5})
    write_csv(out / "historical_modality_distribution.csv", shift)
    write_json(out / "information_probe_results.json", {
        "input_contract": train.input_contract, "ridge_alpha": 100, "normalization_fit": "train features only",
        "observations_are_overlapping": True, "validation_subjects": len(aliases),
        "train_subjects": len(set(train.keys[:, 0])), "quantiles_selected_after_scoring_for_display_only": True,
        "forecast_steps": 20, "interval_seconds": .5,
        "primary_change_reference": "zero displacement on identical development keys",
        "anchor_contract": "current target used only for supervision, metrics and oracle diagnostics",
        "blocked_control": "rotate training feature sequence within each subject/video, seed 42",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("v1-fold", "v2-root", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    run(args.v1_fold, args.v2_root, args.out)


if __name__ == "__main__":
    main()
