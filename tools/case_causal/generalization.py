"""Grouped uncertainty, phase controls and aggregate figures for CASE probes."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.case_causal.information import (
    LABELS, baselines, channel_features, evaluate, load_historical, phase_features, ridge, write_csv, write_json,
)


def paired_group_interval(rows, a, b, task, channel, seed=42):
    def group_mse(method):
        return {r["group"]: float(r["mse"]) for r in rows if
                (r["method"], r["task"], r["channel"]) == (method, task, channel)}
    left, right = group_mse(a), group_mse(b)
    if not left or left.keys() != right.keys():
        raise ValueError("Group sets must match for paired uncertainty")
    diff = np.array([left[group] - right[group] for group in sorted(left)])
    rng = np.random.default_rng(seed)
    distribution = rng.choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    return {
        "candidate": a, "reference": b, "task": task, "channel": channel,
        "groups": len(diff), "macro_mse_difference": float(diff.mean()),
        "groups_with_lower_error": int((diff < 0).sum()),
        "minimum_group_difference": float(diff.min()), "maximum_group_difference": float(diff.max()),
        "descriptive_bootstrap_percentile_95": np.quantile(distribution, [.025, .975]).tolist(),
    }


def load_causal(root, split, representation="v1"):
    """Read causal artifacts efficiently by sequence for the same scalar endpoint probe."""
    from datasets.wrappers.case_causal_dataset import CaseCausalDataset
    from tools.case_causal.information import Observations, SUBJECTS

    dataset = CaseCausalDataset(root, split, representation)
    pieces = []
    for seq_index, row in enumerate(dataset.entries):
        frames, ticks, starts, history, y = dataset._load(seq_index)
        indices = starts[:, None] - 1 + np.arange(120)
        endpoint = frames[:, :, -1]
        cutoffs = ticks[indices[:, -1]]
        keys = np.column_stack([np.full(len(starts), row["subject_id"]),
                                np.full(len(starts), row["video_id"]), starts, cutoffs])
        pieces.append((keys, channel_features(endpoint[indices]), (cutoffs-ticks[0])/1000, history[:, -1], y))
    arrays = [np.concatenate(column) for column in zip(*pieces)]
    if not set(arrays[0][:, 0]) <= SUBJECTS[split]:
        raise ValueError("Unexpected participant set in causal probe")
    order = np.lexsort((arrays[0][:, 2], arrays[0][:, 1], arrays[0][:, 0]))
    return Observations(*(array[order] for array in arrays),
                        input_contract=f"prospective_causal_manifest_{dataset.manifest_sha256}")


def plot_horizons(out, horizons):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "case-causal-information-v1"
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    names = {
        "physiology_ridge_hold_zero_change": "Recognition hold",
        "physiology_ridge_changes": "Physiology ridge",
        "video_phase_ridge_shortcut": "Video and phase",
        "video_phase_plus_physiology": "Video, phase and physiology",
    }
    for j, channel in enumerate(LABELS):
        for i, task in enumerate(("forecast", "first_future_displacement")):
            metric = "mse" if i == 0 else "skill_vs_zero_change"
            ax = axes[i, j]
            for name, label in names.items():
                points = [r for r in horizons if (r["method"], r["channel"], r["task"]) == (name, channel, task)]
                if points:
                    ax.plot([.5*r["step"] for r in points], [r[metric] for r in points], label=label)
            if i:
                ax.axhline(0, color="0.5", linewidth=.7)
                ax.set_xlabel("Seconds after cutoff")
            ax.set_title(channel.title())
            ax.set_ylabel("Level MSE" if i == 0 else "Displacement skill")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, .13, 1, 1))
    svg = out / "aggregate_horizon_diagnostics.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def run(args):
    if args.causal_root:
        train, val = (load_causal(args.causal_root, split) for split in ("train", "validation"))
    elif args.v1_fold and args.v2_root:
        (train, _), (val, _) = (load_historical(args.v1_fold, args.v2_root, split) for split in ("train", "validation"))
    else:
        raise ValueError("Supply both legacy roots or a causal manifest root")
    probes = baselines(train, val)
    tx = np.column_stack([phase_features(train), train.features])
    vx = np.column_stack([phase_features(val), val.features])
    probes["video_phase_plus_physiology"] = (ridge(tx, train.current, vx), ridge(tx, train.future, vx))
    rows, horizons, groups = evaluate(val, probes)
    contrasts = [
        paired_group_interval(groups, a, b, task, label)
        for a, b, task in (
            ("physiology_ridge_changes", "physiology_ridge_hold_zero_change", "current_anchor_displacement"),
            ("physiology_ridge_changes", "blocked_rotate_ridge_changes", "current_anchor_displacement"),
            ("video_phase_plus_physiology", "video_phase_ridge_shortcut", "recognition"),
            ("video_phase_plus_physiology", "video_phase_ridge_shortcut", "forecast"),
            ("video_phase_plus_physiology", "video_phase_ridge_shortcut", "first_future_displacement"),
        ) for label in LABELS
    ]
    if args.replay_dir:
        if args.causal_root:
            raise ValueError("Historical replay intervals cannot be pooled with causal inputs")
        with (args.replay_dir / "replay_subject_metrics.csv").open(newline="") as stream:
            replay = list(csv.DictReader(stream))
        contrasts.extend(
            paired_group_interval(replay, "offline_b2_v2", "offline_b2_v1", task, label)
            for task in ("recognition", "forecast", "first_future_displacement") for label in LABELS
        )
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "paired_subject_uncertainty.json", {
        "contract": train.input_contract, "resampling_unit": "participant", "bootstrap_draws": 10000,
        "interpretation": "Descriptive for five development participants; model fit held fixed",
        "contrasts": contrasts,
    })
    write_csv(args.out / "phase_adjusted_probe.csv", [
        r for r in rows if r["method"] in {"video_phase_plus_physiology", "video_phase_ridge_shortcut"}])
    write_csv(args.out / "phase_adjusted_horizons.csv", [
        r for r in horizons if r["method"] in {"video_phase_plus_physiology", "video_phase_ridge_shortcut"}])
    plot_horizons(args.out, horizons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v1-fold", "v2-root", "causal-root", "replay-dir"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
