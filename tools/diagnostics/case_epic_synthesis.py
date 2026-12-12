"""Recompute historical organizer contrasts and render thesis figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


METHODS = ("b1", "b2", "b3", "qsal")
BASELINES = ("mean", "eda_ridge", "all_ridge")
CHANNELS = ("valence", "arousal")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def participant_clip_rmse(path, fields):
    with np.load(path, allow_pickle=False) as data:
        keys, times = data["keys"].T
        people = data["participants"]
        truth = data["truth"]
        ids = np.unique(people)
        if len(ids) != 6:
            raise ValueError(f"Expected six held participants in {path}")
        result = {field: [] for field in fields}
        for person in ids:
            clips = np.unique(keys[people == person])
            if len(clips) != 8:
                raise ValueError("Expected eight clips per participant")
            by_clip = {field: [] for field in fields}
            for clip in clips:
                indices = keys == clip
                if not np.all(people[indices] == person):
                    raise ValueError("A clip key spans multiple participants")
                np.testing.assert_array_equal(times[indices].astype(int), np.arange(10000, 40001, 50))
                for field in fields:
                    error = data[field][indices].astype(np.float64) - truth[indices]
                    by_clip[field].append(np.sqrt(np.mean(error**2, axis=0)))
            for field in fields:
                result[field].append(np.mean(by_clip[field], axis=0))
        return ids, result


def contrasts(run, published):
    arrays = {m: [] for m in (*METHODS, *BASELINES)}
    seen = set()
    for fold in range(5):
        for method in METHODS:
            fields = (method, *BASELINES) if method == "b1" else (method,)
            ids, scores = participant_clip_rmse(run / f"evaluate_f{fold}_{method}/predictions_private.npz", fields)
            if method == "b1":
                if seen.intersection(ids):
                    raise ValueError("Held participant appeared twice")
                seen.update(ids)
                reference = ids
            np.testing.assert_array_equal(reference, ids)
            for name, value in scores.items():
                arrays[name].append(value)
    if seen != set(range(1, 31)):
        raise ValueError("Held folds must cover 30 participants")
    observed = {(row["method"], row["channel"], row["fold"]): float(row["file_macro_rmse"])
                for row in published}
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    for name, value in arrays.items():
        for dim, channel in enumerate(CHANNELS):
            for fold in range(5):
                np.testing.assert_allclose(value[fold, :, dim].mean(), observed[name, channel, str(fold)],
                                           atol=1e-12, rtol=0)
            for start, label in ((0, "all_five"), (1, "exclude_previously_seen_fold_0")):
                np.testing.assert_allclose(value[start:, :, dim].mean(), observed[name, channel, label],
                                           atol=1e-12, rtol=0)
    rng = np.random.default_rng(42)
    pairs = [(m, ref, dim) for dim, ref in enumerate(("mean", "eda_ridge")) for m in METHODS]
    pairs.extend((("qsal", "b1", 0), ("b1", "b2", 1)))
    results = []
    for start in (0, 1):
        selectors = rng.integers(0, 6, size=(10000, 5-start, 6))
        for method, ref, dim in pairs:
            delta = arrays[method][start:, :, dim] - arrays[ref][start:, :, dim]
            replicate = delta[np.arange(5-start)[None, :, None], selectors].mean(axis=(1, 2))
            results.append(dict(method=method, reference=ref, channel=CHANNELS[dim], excluded_fold0=bool(start),
                                estimate=float(delta.mean()), ci95=np.quantile(replicate, [.025, .975]).tolist()))
    return results


def figures(repo, out, published):
    import matplotlib.pyplot as plt

    old = repo / "reports/case_epic_four_method_v1"
    new = repo / "reports/case_epic_training_adequacy_v1"
    references = json.loads((old / "organizer_reference.json").read_text())["archived_final_scenario_2"]
    scores = {(r["method"], r["channel"]): float(r["file_macro_rmse"]) for r in published if r["fold"] == "all_five"}
    groups = [(m.upper().replace("_", " "), [scores[m, c] for c in CHANNELS], "#0072B2")
              for m in (*METHODS, *BASELINES)]
    groups += [(label, [references[key][c] for c in CHANNELS], "#D55E00") for label, key in
               (("VSL", "EPiC23_VSL_Attempt_3"), ("ZHANG", "EPiC23_ZHANG_Attempt_2"),
                ("LinyingJi", "EPiC23_LinyingJi_Attempt_3"))]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.5), sharex=True, sharey=True, layout="constrained")
    for dim, ax in enumerate(axes):
        for pos, (name, values, color) in enumerate(groups):
            ax.scatter(values[dim], pos, color=color, marker="D" if color == "#D55E00" else "o", s=32)
            ax.annotate(f"{values[dim]:.3f}", (values[dim], pos), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_yticks(range(len(groups)), [g[0] for g in groups])
        ax.set(xlim=(.8, 1.65), title=CHANNELS[dim].title(), xlabel="Organizer RMSE (lower is better)")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    save_figure(fig, out, "scenario2_rmse")
    plt.close(fig)

    fits = json.loads((new / "development.json").read_text())
    styles = {("dense",42):("#0072B2","-"), ("dense",43):("#009E73","--"),
              ("sparse",42):("#D55E00","-."), ("frozen",42):("#CC79A7",":")}
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharex=True, sharey="row", layout="constrained")
    for column, method in enumerate(METHODS):
        for fit in (f for f in fits if f["method"] == method):
            group = fit["arm"], fit["seed"]
            color, style = styles[group]
            h = fit["history"]
            axes[0,column].plot([x["epoch"] for x in h], [x["selection"] for x in h], color=color, ls=style,
                                label=f"{group[0]} {group[1]}")
            selected = h[fit["selected_epoch"]]
            axes[0,column].scatter(selected["epoch"], selected["selection"], marker="D", s=18, color=color)
            axes[1,column].plot([x["epoch"] for x in h[1:]], [x["train_loss"] for x in h[1:]], color=color, ls=style)
        axes[0,column].set_title(method.upper())
        axes[1,column].set_xlabel("Epoch")
        for ax in axes[:,column]:
            ax.grid(alpha=.2)
    axes[0,0].set_ylabel("Inner joint MSE")
    axes[1,0].set_ylabel("Normalized fit MSE")
    axes[0,3].legend(fontsize=8, loc="upper left")
    save_figure(fig, out, "training_adequacy")
    plt.close(fig)


def save_figure(fig, out, name):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    scores = read_csv(args.repo / "reports/case_epic_four_method_v1/organizer_metrics.csv")
    results = contrasts(args.historical, scores)
    (args.out / "paired_organizer_rmse.json").write_text(json.dumps(results, indent=2) + "\n")
    figures(args.repo, args.out, scores)
