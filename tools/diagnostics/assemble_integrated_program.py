"""Publish guarded CASE diagnostics without copying private model weights."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, read_json


LEVEL = ("recognition", "forecast")
CHANGE = ("first_future_displacement", "terminal_displacement")
CHANNELS = ("valence", "arousal")
ARMS = ("reference", "offset", "interior_change")
SEEDS = (42, 43)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def endpoints(stats, tasks):
    return [stats[t][c] for t in tasks for c in CHANNELS]


def joint(stats):
    return sum(v["group_macro_mse"] for v in endpoints(stats, LEVEL))


def differences(left, right, tasks):
    by_endpoint = [np.asarray(a["anonymous_group_mse"]) - b["anonymous_group_mse"]
                   for a, b in zip(endpoints(left, tasks), endpoints(right, tasks), strict=True)]
    return np.sum(by_endpoint, axis=0)


def interval(delta):
    samples = np.random.default_rng(20261209).choice(delta, size=(10000, len(delta)), replace=True)
    return {"group_differences": delta.tolist(), "mean": float(delta.mean()),
            "interval_95": np.quantile(samples.mean(1), [.025, .975]).tolist()}


def flatten(stats, prefix, group_rows, horizon_rows):
    for task, channels in stats.items():
        for channel, values in channels.items():
            meta = {**prefix, "task": task, "channel": channel}
            scalars = {k: v for k, v in values.items() if not isinstance(v, (list, dict))}
            for i, mse in enumerate(values["anonymous_group_mse"], 1):
                group_rows.append({**meta, "group": i, "group_mse": mse, **scalars})
            for h, row in enumerate(values.get("horizon_metrics", []), 1):
                horizon_rows.append({**meta, "horizon_step": h, "seconds": h / 2, **row})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    study = args.private / "study"
    if read_json(study / "completion.json") != {"runs": 6, "smoke": False}:
        raise ValueError("Incomplete matched study")
    json_out(args.out / "case_provenance.json", read_json(study / "provenance.json"))
    json_out(args.out / "case_smoke_provenance.json", read_json(args.private / "smoke/provenance.json"))
    group_rows, horizons, matrix = [], [], []
    archives, selections, picked = {}, {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig2, change_axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for seed, ax in zip(SEEDS, axes, strict=True):
        ax.set(title=f"Seed {seed}", xlabel="Epoch", ylabel="Joint group-macro MSE")
        for arm in ARMS:
            name = f"{arm}_{seed}"
            folder = study / name
            selected = read_json(folder / "selection.json")
            epochs = [read_json(p) for p in sorted(folder.glob("epoch_*.json"))]
            snapshots = [e["evaluation"] for e in epochs]
            chosen = snapshots[selected["epoch"]]
            confirmation = read_json(folder / "confirmation.json")
            picked[(arm, seed)] = {"inner": chosen["held"], "confirmation": confirmation}
            compact = [{k: v for k, v in e.items() if k != "evaluation"} for e in epochs]
            archives[name] = {"optimization": compact, "selected_metrics": chosen,
                              "confirmation_metrics": confirmation}
            selections[name] = {**selected, "checkpoint": str(folder / "best.pt")}
            for split, stats in (("fit", chosen["train"]), ("inner", chosen["held"]), ("confirmation", confirmation)):
                flatten(stats, {"arm": arm, "seed": seed, "split": split}, group_rows, horizons)
            matrix.append({"arm": arm, "seed": seed, "stage": "B/C/D", "status": "completed",
                           "selected_epoch": selected["epoch"], "fit_initial": joint(snapshots[0]["train"]),
                           "inner_initial": joint(snapshots[0]["held"]), "fit_selected": joint(chosen["train"]),
                           "inner_selected": joint(chosen["held"]), "fit_final": joint(snapshots[-1]["train"]),
                           "inner_final": joint(snapshots[-1]["held"]), "confirmation": joint(confirmation)})
            line, = ax.plot([e["epoch"] for e in epochs], [joint(v["held"]) for v in snapshots],
                            marker="o", label=f"{arm} inner")
            ax.plot([e["epoch"] for e in epochs], [joint(v["train"]) for v in snapshots],
                    linestyle="--", color=line.get_color())
        ax.legend(fontsize=8)
    refs = {}
    for split in ("inner", "confirmation"):
        refs[split] = read_json(study / f"references_{split}.json")
        for label, stats in refs[split].items():
            flatten(stats, {"arm": label, "seed": "", "split": split}, group_rows, horizons)

    comparisons, gates = {}, {}
    for arm in ARMS[1:]:
        gates[arm] = {"per_seed_and_partition": {}}
        comparisons[arm] = {}
        for split in ("inner", "confirmation"):
            comparisons[arm][split] = {}
            joint_by_seed, first_by_seed = [], []
            for seed in SEEDS:
                now, ref = (picked[(name, seed)][split] for name in (arm, "reference"))
                joint_delta = differences(now, ref, LEVEL)
                first_delta = differences(now, ref, CHANGE[:1])
                joint_by_seed.append(joint_delta)
                first_by_seed.append(first_delta)
                outputs = {"joint": interval(joint_delta)}
                for task in (*LEVEL, *CHANGE, "anchored_displacement", "adjacent_change"):
                    outputs[task] = {
                        c: interval(np.asarray(now[task][c]["anonymous_group_mse"])
                                    - ref[task][c]["anonymous_group_mse"]) for c in CHANNELS}
                comparisons[arm][split][str(seed)] = outputs
                safe = all(a["group_macro_mse"] <= 1.05 * b["group_macro_mse"]
                           for a, b in zip(endpoints(now, LEVEL), endpoints(ref, LEVEL), strict=True))
                meaningful = (joint_delta.mean() < 0 if arm == "offset" else all(
                    a["group_macro_mse"] < b["group_macro_mse"] and a["skill_vs_zero"] > 0
                    for a, b in zip(endpoints(now, CHANGE), endpoints(ref, CHANGE), strict=True)))
                gates[arm]["per_seed_and_partition"][f"{split}_{seed}"] = bool(safe and meaningful)
            comparisons[arm][split]["seed_average"] = {
                "joint": interval(np.mean(joint_by_seed, axis=0)),
                "first_future_displacement": interval(np.mean(first_by_seed, axis=0)),
            }
        criterion = "joint" if arm == "offset" else "first_future_displacement"
        upper = comparisons[arm]["confirmation"]["seed_average"][criterion]["interval_95"][1]
        gates[arm]["passed"] = upper < 0 and all(gates[arm]["per_seed_and_partition"].values())
    for ax, channel in zip(change_axes, CHANNELS, strict=True):
        labels = [f"{arm} {seed}" for arm in ARMS for seed in SEEDS]
        values = [picked[(arm, seed)]["confirmation"]["first_future_displacement"][channel]["skill_vs_zero"]
                  for arm in ARMS for seed in SEEDS]
        ax.barh(labels, values)
        ax.axvline(0, color="black", linewidth=1)
        ax.set(title=channel.capitalize(), xlabel="First-future displacement skill vs zero")
    for figure, name in ((fig, "learning_curves.svg"), (fig2, "forecast_change.svg")):
        path = args.out / name
        figure.savefig(path, metadata={"Date": None})
        path.write_text("".join(f"{line.rstrip()}\n" for line in path.read_text().splitlines()))
    json_out(args.out / "selected_checkpoints.json", selections)
    json_out(args.out / "references.json", refs)
    json_out(args.out / "selected_metrics_and_optimization.json", archives)
    json_out(args.out / "paired_comparisons.json", comparisons)
    json_out(args.out / "hypotheses_and_decisions.json", {
        "preregistered": read_json(Path("configs/case_integrated_program_v1.json")),
        "gates": gates, "promotion": "Candidate-specific; see gates",
    })
    write_csv(args.out / "experiment_matrix.csv", matrix)
    write_csv(args.out / "metrics_by_group.csv", group_rows)
    write_csv(args.out / "forecast_horizon_metrics.csv", horizons)


if __name__ == "__main__":
    main()
