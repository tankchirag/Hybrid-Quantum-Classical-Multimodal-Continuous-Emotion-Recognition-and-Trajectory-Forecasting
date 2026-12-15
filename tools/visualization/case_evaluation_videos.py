"""Generate retrospective CASE-V2 plots and MP4s from verified H0 replay arrays.

This tool deliberately consumes saved replay outputs; it never trains or guesses
model configurations.  Stimulus playback is not drawn unless a verified media
manifest supplies an independently validated offset.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import imageio.v2 as imageio
from PIL import Image


METHODS = ("b1", "b2", "b3", "qsal")
COLORS = {
    "b1": "#0072B2",
    "b2": "#D55E00",
    "b3": "#009E73",
    "qsal": "#CC79A7",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ccc(prediction, truth):
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    truth = np.asarray(truth, dtype=np.float64).ravel()
    if prediction.size != truth.size or prediction.size < 2:
        return float("nan")
    pm = prediction.mean()
    tm = truth.mean()
    pv = prediction.var()
    tv = truth.var()
    cov = np.mean((prediction - pm) * (truth - tm))
    denom = pv + tv + (pm - tm) ** 2
    return float((2 * cov / denom) if denom > 0 else np.nan)


def load_replay(replay_dir):
    replay = {}
    for method in METHODS:
        path = replay_dir / f"{method}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        replay[method] = np.load(path, allow_pickle=False)
        arrays = replay[method]
        if not (
            arrays["rec"].shape == (160, 2)
            and arrays["future"].shape == (160, 20, 2)
            and arrays["now"].shape == (160, 2)
            and arrays["target"].shape == (160, 20, 2)
        ):
            raise RuntimeError(f"Unexpected replay contract: {path}")
    reference = replay["b1"]
    for method in METHODS[1:]:
        arrays = replay[method]
        if not (
            np.array_equal(reference["indices"], arrays["indices"])
            and np.array_equal(reference["groups"], arrays["groups"])
        ):
            raise RuntimeError(f"Cutoff mismatch between b1 and {method}")
    return replay


def key_manifest(prepared_dir, replay):
    provenance_path = prepared_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    keys = provenance["keys"]
    indices = replay["b1"]["indices"]
    selected_keys = [tuple(keys[int(index)]) for index in indices]
    if len(set(selected_keys)) != len(selected_keys):
        raise RuntimeError("Replay indices do not map to unique sample keys")
    return provenance, selected_keys


def select_examples(replay, keys):
    target = replay["b1"]["target"]
    now = replay["b1"]["now"]
    rows = []
    for row, key in enumerate(keys):
        channel_movement = np.sqrt(np.mean((target[row] - now[row]) ** 2, axis=0))
        val_movement = float(channel_movement[0])
        arousal_movement = float(channel_movement[1])
        joint_movement = float(np.sqrt(np.mean((target[row] - now[row]) ** 2)))
        method_errors = []
        for method in METHODS:
            forecast = replay[method]["future"][row]
            method_errors.append(float(np.sqrt(np.mean((forecast - target[row]) ** 2))))
        rows.append({
            "row": row,
            "key": key,
            "movement": joint_movement,
            "valence_movement": val_movement,
            "arousal_movement": arousal_movement,
            "mean_forecast_rmse": float(np.mean(method_errors)),
        })

    median_movement = float(np.median([row["movement"] for row in rows]))
    median_row = min(rows, key=lambda row: (abs(row["movement"] - median_movement), row["row"]))
    valence_row = max(rows, key=lambda row: (row["valence_movement"], -row["row"]))
    arousal_row = max(rows, key=lambda row: (row["arousal_movement"], -row["row"]))
    poor_row = max(rows, key=lambda row: (row["mean_forecast_rmse"], -row["row"]))

    selected = []
    used = set()
    for name, row in (
        ("median_movement", median_row),
        ("strong_valence", valence_row),
        ("strong_arousal", arousal_row),
        ("poor_mean_forecast", poor_row),
    ):
        selected.append((name, row))
        used.add(row["row"])
    for name, row in (
        ("prespecified_median", next((r for r in rows if r["key"] == (8, "scary-2", 2255500)), None)),
        ("prespecified_maximum_motion", next((r for r in rows if r["key"] == (7, "scary-2", 2029000)), None)),
    ):
        if row is not None and row["row"] not in used:
            selected.append((name, row))
            used.add(row["row"])
    return selected


def metrics(replay, row):
    output = {}
    target = replay["b1"]["target"][row]
    now = replay["b1"]["now"][row]
    for method in METHODS:
        rec = replay[method]["rec"][row]
        future = replay[method]["future"][row]
        method_output = {"recognition": {}, "forecast": {}, "persistence": {}}
        for channel, name in enumerate(("valence", "arousal")):
            method_output["recognition"][name] = {
                "rmse": float(np.sqrt(np.mean((rec[channel] - now[channel]) ** 2))),
            }
            errors = future[:, channel] - target[:, channel]
            method_output["forecast"][name] = {
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "ccc": ccc(future[:, channel], target[:, channel]),
            }
            persistence = np.repeat(rec[channel], target.shape[0])
            method_output["persistence"][name] = {
                "rmse": float(np.sqrt(np.mean((persistence - target[:, channel]) ** 2))),
            }
        output[method] = method_output
    return output


def make_figure(replay, row, key, title, output_png):
    horizon = np.arange(0.5, 10.5, 0.5)
    cutoff_ms = key[2]
    participant, stimulus, _ = key
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle(f"{title} | participant {participant} | {stimulus} | cutoff {cutoff_ms / 1000:.3f} s")

    for channel, ax in zip((0, 1), (axes[0, 0], axes[1, 0])):
        name = ("Valence", "Arousal")[channel]
        truth_now = replay["b1"]["now"][row, channel]
        truth_future = replay["b1"]["target"][row, :, channel]
        ax.axvline(0, color="black", linestyle="-", linewidth=1.5, label="Causal cutoff")
        ax.scatter([0], [truth_now], s=45, color="black", zorder=5, label="Observed/target current")
        ax.plot(horizon, truth_future, color="black", linewidth=2.5, marker="o",
                markersize=2.5, label="Future ground truth")
        for method in METHODS:
            rec = replay[method]["rec"][row, channel]
            future = replay[method]["future"][row, :, channel]
            ax.scatter([0], [rec], s=30, color=COLORS[method], zorder=4)
            ax.plot(horizon, future, color=COLORS[method], linewidth=1.8,
                    linestyle="-", label=f"{method.upper()} forecast")
        ax.axvspan(0, 10, color="#EEEEEE", alpha=0.45)
        ax.set(title=f"{name}: current recognition and 10 s forecast",
               xlabel="Future lead (s)", ylabel=f"{name} (normalized)")
        ax.set_xlim(-0.5, 10.5)
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=8, loc="best")

    media_ax = axes[0, 1]
    media_ax.axis("off")
    media_ax.text(0.5, 0.58, "Stimulus panel unavailable",
                  ha="center", va="center", fontsize=15, weight="bold")
    media_ax.text(
        0.5, 0.42,
        "CASE media/playback alignment was not independently verified.\n"
        "No frame-accurate stimulus claim is made.",
        ha="center", va="center", fontsize=10,
    )

    metrics_ax = axes[1, 1]
    metrics_ax.axis("off")
    metric_text = ["Per-cutoff metrics (normalized units)", ""]
    for method in METHODS:
        method_metrics = metrics(replay, row)[method]
        metric_text.append(
            f"{method.upper()}: "
            f"rec RMSE V/A "
            f"{method_metrics['recognition']['valence']['rmse']:.3f}/"
            f"{method_metrics['recognition']['arousal']['rmse']:.3f}; "
            f"10 s RMSE V/A "
            f"{method_metrics['forecast']['valence']['rmse']:.3f}/"
            f"{method_metrics['forecast']['arousal']['rmse']:.3f}"
        )
    metrics_ax.text(0.03, 0.95, "\n".join(metric_text),
                    transform=metrics_ax.transAxes, va="top", family="monospace", fontsize=9)

    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def make_mp4(replay, row, key, title, output_mp4, fps=8):
    cutoff_ms = key[2]
    participant, stimulus, _ = key
    frames = []
    visible_cutoffs = np.linspace(0, 10, 21)
    for step, lead in enumerate(visible_cutoffs):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        fig.suptitle(
            f"{title} | participant {participant} | {stimulus} | "
            f"cutoff {cutoff_ms / 1000:.3f} s | reveal {lead:.1f} s",
        )
        for channel, ax in zip((0, 1), (axes[0, 0], axes[1, 0])):
            name = ("Valence", "Arousal")[channel]
            truth_now = replay["b1"]["now"][row, channel]
            truth_future = replay["b1"]["target"][row, :, channel]
            ax.axvline(0, color="black", linewidth=1.5)
            ax.scatter([0], [truth_now], s=45, color="black", zorder=5)
            reveal_count = int(np.searchsorted(np.arange(0.5, 10.5, 0.5), lead, side="left") + 1)
            reveal_count = min(max(reveal_count, 1), 20)
            horizon = np.arange(0.5, 10.5, 0.5)
            ax.plot(horizon[:reveal_count], truth_future[:reveal_count],
                    color="black", linewidth=2.5, label="Ground truth revealed")
            for method in METHODS:
                rec = replay[method]["rec"][row, channel]
                future = replay[method]["future"][row, :, channel]
                ax.scatter([0], [rec], s=26, color=COLORS[method], zorder=4)
                ax.plot(horizon[:reveal_count], future[:reveal_count],
                        color=COLORS[method], linewidth=1.8, label=f"{method.upper()} forecast")
            ax.set(title=f"{name}", xlabel="Future lead (s)", ylabel="Normalized", xlim=(-0.5, 10.5))
            ax.grid(alpha=0.25)
            ax.legend(ncol=3, fontsize=7)

        axes[0, 1].axis("off")
        axes[0, 1].text(0.5, 0.55,
                        "No verified CASE stimulus playback",
                        ha="center", va="center", fontsize=14, weight="bold")
        axes[0, 1].text(0.5, 0.42,
                        "Plot-only causal replay fallback",
                        ha="center", va="center", fontsize=10)

        axes[1, 1].axis("off")
        all_metrics = metrics(replay, row)
        text = ["Retrospective forecast reveal", ""]
        for method in METHODS:
            va = all_metrics[method]["forecast"]
            text.append(
                f"{method.upper()} +10 s RMSE V/A "
                f"{va['valence']['rmse']:.3f}/{va['arousal']['rmse']:.3f}"
            )
        axes[1, 1].text(0.03, 0.95, "\n".join(text),
                        transform=axes[1, 1].transAxes, va="top", family="monospace", fontsize=10)

        canvas = fig.canvas
        canvas.draw()
        image = np.asarray(canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(image))
        plt.close(fig)

    imageio.mimsave(output_mp4, frames, fps=fps, codec="libx264", pixelformat="yuv420p")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path,
                        default=Path("/hpc/faststorage/chandrayan/experiments/guarded_width_v1.JQypRUe2/pilot"))
    parser.add_argument("--prepared", type=Path,
                        default=Path("/hpc/faststorage/chandrayan/experiments/case_v2_causal_h0_h2_v1.AABz5zXs/prepared_v2"))
    parser.add_argument("--out", type=Path,
                        default=Path("/hpc/faststorage/chandrayan/research/case_evaluation_videos_v1"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    replay = load_replay(args.replay_dir)
    provenance, keys = key_manifest(args.prepared, replay)
    selected = select_examples(replay, keys)

    selections = []
    selected_arrays = []
    for name, row in selected:
        row_index = row["row"]
        key = row["key"]
        slug = f"{name}_p{key[0]}_{key[1]}_{key[2]}ms"
        png = args.out / f"{slug}.png"
        mp4 = args.out / f"{slug}.mp4"
        make_figure(replay, row_index, key, name.replace("_", " ").title(), png)
        make_mp4(replay, row_index, key, name.replace("_", " ").title(), mp4)
        selected_arrays.append({
            "selection": name,
            "participant": key[0],
            "stimulus": key[1],
            "cutoff_ms": key[2],
            "row": row_index,
        })
        selections.append({
            "selection": name,
            "participant": key[0],
            "stimulus": key[1],
            "cutoff_ms": key[2],
            "joint_movement": row["movement"],
            "valence_movement": row["valence_movement"],
            "arousal_movement": row["arousal_movement"],
            "mean_forecast_rmse": row["mean_forecast_rmse"],
            "metrics": metrics(replay, row_index),
            "png": str(png),
            "mp4": str(mp4),
            "png_sha256": sha256(png),
            "mp4_sha256": sha256(mp4),
        })

    npz_payload = {}
    npz_payload["selected_row"] = np.asarray([item["row"] for item in selected_arrays], dtype=np.int64)
    npz_payload["selected_participant"] = np.asarray([item["participant"] for item in selected_arrays], dtype=np.int64)
    npz_payload["selected_cutoff_ms"] = np.asarray([item["cutoff_ms"] for item in selected_arrays], dtype=np.int64)
    npz_payload["selected_selection"] = np.asarray([item["selection"] for item in selected_arrays])
    npz_payload["selected_stimulus"] = np.asarray([item["stimulus"] for item in selected_arrays])
    for method in METHODS:
        npz_payload[f"{method}_recognition"] = replay[method]["rec"][npz_payload["selected_row"]]
        npz_payload[f"{method}_future"] = replay[method]["future"][npz_payload["selected_row"]]
    npz_payload["ground_truth_now"] = replay["b1"]["now"][npz_payload["selected_row"]]
    npz_payload["ground_truth_future"] = replay["b1"]["target"][npz_payload["selected_row"]]
    npz_payload["horizon_seconds"] = np.arange(0.5, 10.5, 0.5, dtype=np.float32)
    prediction_path = args.out / "selected_predictions.npz"
    np.savez(prediction_path, **npz_payload)

    summary = {
        "experiment": "CASE_V2_H0_four_method_evaluation_visualization_v1",
        "replay_dir": str(args.replay_dir),
        "prepared_dir": str(args.prepared),
        "methods": list(METHODS),
        "cutoff_count": 160,
        "future_horizon_seconds": [float(x) for x in np.arange(0.5, 10.5, 0.5)],
        "media_status": "unavailable_or_unverified; plot-only fallback",
        "selected_predictions": str(prediction_path),
        "selected_predictions_sha256": sha256(prediction_path),
        "selected": selections,
    }
    summary_path = args.out / "visualization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary_sha = sha256(summary_path)
    print(json.dumps({"summary": str(summary_path), "summary_sha256": summary_sha,
                      "selected": selections}, indent=2))


if __name__ == "__main__":
    main()
