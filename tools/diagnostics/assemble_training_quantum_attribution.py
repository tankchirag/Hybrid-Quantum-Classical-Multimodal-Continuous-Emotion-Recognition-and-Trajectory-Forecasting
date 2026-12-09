"""Publish paired, source-aware thesis results from completed allocations."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, read_json, sha


TASKS = ("recognition", "forecast")
CHANNELS = ("valence", "arousal")
DYNAMICS = ("anchored_displacement", "first_future_displacement", "terminal_displacement", "adjacent_change")


def endpoints(stats, tasks):
    return [stats[t][c] for t in tasks for c in CHANNELS]


def joint(stats):
    return sum(v["group_macro_mse"] for v in endpoints(stats, TASKS))


def effects(now, ref, tasks):
    return sum(np.asarray(a["anonymous_group_mse"]) - b["anonymous_group_mse"]
               for a, b in zip(endpoints(now, tasks), endpoints(ref, tasks), strict=True))


def interval(delta, alpha=.05):
    rng = np.random.default_rng(20261209)
    sampled = rng.choice(delta, (20000, len(delta)), replace=True).mean(1)
    return {"mean": float(np.mean(delta)), "interval": np.quantile(sampled, [alpha / 2, 1 - alpha / 2]).tolist(),
            "confidence": 1 - alpha, "anonymous_group_differences": delta.tolist()}


def flatten(stats, base, summary, horizons):
    for task, channels in stats.items():
        for channel, values in channels.items():
            meta = {**base, "task": task, "channel": channel}
            scalars = {k: v for k, v in values.items() if not isinstance(v, (dict, list))}
            summary.append({**meta, "group": "all", **scalars})
            bias = values.get("anonymous_group_bias", [])
            for i, mse in enumerate(values["anonymous_group_mse"], 1):
                summary.append({**meta, "group": i, "mse": mse, "signed_bias": bias[i - 1] if bias else None})
            for i, row in enumerate(values.get("horizon_metrics", []), 1):
                horizons.append({**meta, "horizon_step": i, "seconds": i / 2, **row})


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_plot(fig, path):
    fig.savefig(path, metadata={"Date": None})
    path.write_text("".join(f"{line.rstrip()}\n" for line in path.read_text().splitlines()))


def collect_runs(private):
    runs = {}
    refs = {}
    provenance = {}
    for folder in (private / "b2", *(private / f"quantum{seed}" for seed in (42, 43, 44))):
        if not (folder / "complete.json").is_file():
            continue
        provenance[folder.name] = {p.stem: read_json(p) for p in folder.glob("*_provenance.json")}
        for p in folder.glob("*_references_*.json"):
            refs[f"{folder.name}/{p.stem}"] = read_json(p)
        for directory in sorted(p for p in folder.iterdir() if p.is_dir()):
            domain, topology, suffix = directory.name.split("_", 2)
            arm, seed = suffix.rsplit("_", 1)
            key = domain, topology, arm, int(seed)
            chosen = read_json(directory / "selection.json")
            contract = read_json(directory / "run_contract.json")
            epochs = [read_json(p) for p in sorted(directory.glob("epoch_*.json"))]
            score = read_json(directory / "confirmation.json")
            if min(epochs[1:], key=lambda x: x["criterion"])["epoch"] != chosen["epoch"]:
                raise ValueError(f"{directory} selected the wrong epoch")
            if sha(directory / "best.pt") != chosen["checkpoint_sha256"]:
                raise ValueError(f"{directory} checkpoint hash mismatch")
            runs[key] = {"chosen": chosen, "epochs": epochs, "confirmation": score,
                         "contract": contract, "file": str(directory / "best.pt")}
    return runs, refs, provenance


def selected(run, split):
    return (run["confirmation"] if split == "confirmation"
            else run["epochs"][run["chosen"]["epoch"]]["evaluation"]["held"])


def paired(runs):
    results = {}
    designs = [("omg", "b2", "dropout", "reference"), ("case", "b2", "late_weight", "reference")]
    designs += [("omg", topology, "trainable", control)
                for topology in ("b3", "qsal") for control in ("frozen", "nonentangling", "classical")]
    for domain, topology, arm, ref in designs:
        label = f"{domain}/{topology}/{arm}_minus_{ref}"
        seeds = [s for s in (42, 43, 44) if (domain, topology, arm, s) in runs and (domain, topology, ref, s) in runs]
        if not seeds:
            continue
        alpha = .05 / 3 if topology in ("b3", "qsal") else .05
        results[label] = {}
        for split in ("inner", "confirmation"):
            by_seed = {}
            joint_delta, first_delta = [], []
            for seed in seeds:
                a = selected(runs[(domain, topology, arm, seed)], split)
                b = selected(runs[(domain, topology, ref, seed)], split)
                level = effects(a, b, TASKS)
                change = effects(a, b, ("first_future_displacement",))
                joint_delta.append(level)
                first_delta.append(change)
                fields = {"joint": interval(level, alpha), "first_future_sum": interval(change, alpha)}
                for task in (*TASKS, *DYNAMICS):
                    fields[task] = {c: interval(np.asarray(a[task][c]["anonymous_group_mse"]) -
                                                b[task][c]["anonymous_group_mse"], alpha) for c in CHANNELS}
                by_seed[str(seed)] = fields
            results[label][split] = {"by_seed": by_seed, "seed_average": {
                "joint": interval(np.mean(joint_delta, axis=0), alpha),
                "first_future_sum": interval(np.mean(first_delta, axis=0), alpha)}}
    return results


def decisions(runs, comparisons):
    result = {}
    for domain, arm in (("omg", "dropout"), ("case", "late_weight")):
        label = f"{domain}/b2/{arm}_minus_reference"
        if label not in comparisons:
            continue
        tests = {}
        for seed in (42, 43):
            trial = runs[(domain, "b2", arm, seed)]
            reference = runs[(domain, "b2", "reference", seed)]
            assert trial["contract"]["initial"] == reference["contract"]["initial"]
            assert [len(e["steps"]) for e in trial["epochs"]] == [len(e["steps"]) for e in reference["epochs"]]
            assert trial["epochs"][0]["criterion"] == reference["epochs"][0]["criterion"]
            for split in ("inner", "confirmation"):
                a, b = selected(trial, split), selected(reference, split)
                protected = all(x["group_macro_mse"] <= 1.05 * y["group_macro_mse"]
                                for x, y in zip(endpoints(a, TASKS), endpoints(b, TASKS), strict=True))
                if arm == "dropout":
                    improved = joint(a) < joint(b)
                else:
                    change = ("first_future_displacement", "terminal_displacement")
                    improved = all(x["group_macro_mse"] < y["group_macro_mse"] and
                                   x["skill_vs_zero"] is not None and x["skill_vs_zero"] > 0
                                   for x, y in zip(endpoints(a, change), endpoints(b, change), strict=True))
                tests[f"{split}_{seed}"] = {"protected_level_endpoints": protected, "improved_primary": improved}
        metric = "joint" if arm == "dropout" else "first_future_sum"
        bounds = comparisons[label]["confirmation"]["seed_average"][metric]["interval"]
        result[label] = {"per_seed_and_partition": tests, "paired_confirmation_interval": bounds,
                         "passed": all(all(v.values()) for v in tests.values()) and bounds[1] < 0}
    for topology in ("b3", "qsal"):
        contrasts = {name: v for name, v in comparisons.items() if name.startswith(f"omg/{topology}/")}
        if not contrasts:
            continue
        tests = {name: {
            "consistent_level_direction": all(r["joint"]["mean"] < 0
                                               for v in x.values() for r in v["by_seed"].values()),
            "simultaneous_confirmation_upper": x["confirmation"]["seed_average"]["joint"]["interval"][1]
        } for name, x in contrasts.items()}
        seeds = len(next(iter(contrasts.values()))["confirmation"]["by_seed"])
        result[topology] = {"seeds": seeds, "contrasts": tests,
                            "passed": seeds >= 3 and all(v["consistent_level_direction"] and
                               v["simultaneous_confirmation_upper"] < 0 for v in tests.values())}
    return result


def draw(out, runs, comparisons):
    fig, grid = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    panels = (("omg", "b2"), ("case", "b2"), ("omg", "b3"), ("omg", "qsal"))
    for ax, pair in zip(grid.flat, panels, strict=True):
        ax.set(title=" / ".join(pair).upper(), xlabel="Epoch", ylabel="Joint group-macro MSE")
        for (domain, topology, arm, seed), run in runs.items():
            if (domain, topology) != pair or seed != 42:
                continue
            ep = run["epochs"]
            line, = ax.plot([e["epoch"] for e in ep], [joint(e["evaluation"]["held"]) for e in ep], label=arm)
            ax.plot([e["epoch"] for e in ep], [joint(e["evaluation"]["train"]) for e in ep],
                    color=line.get_color(), linestyle="--")
        if ax.lines:
            ax.legend(fontsize=8)
    save_plot(fig, out / "learning_curves.svg")
    case = {k[2]: v["confirmation"] for k, v in runs.items() if k[:2] == ("case", "b2") and k[3] == 42}
    if case:
        fig, grid = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, c in zip(grid, CHANNELS, strict=True):
            for name, stats in case.items():
                values = stats["forecast"][c]["horizon_metrics"]
                time = np.arange(1, len(values) + 1) / 2
                ax.plot(time, [x["prediction_mean"] for x in values], label=name)
            ax.plot(time, [x["target_mean"] for x in values], label="observed", linestyle="--")
            ax.set(title=c.capitalize(), xlabel="Seconds after cutoff", ylabel="Confirmation mean VA")
            ax.legend(fontsize=8)
        save_plot(fig, out / "forecast_trajectories.svg")
    pairs = [(k, v["confirmation"]["seed_average"]["joint"]) for k, v in comparisons.items()]
    if pairs:
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        for i, (name, stats) in enumerate(pairs):
            lower, upper = stats["interval"]
            mean = stats["mean"]
            ax.plot([lower, upper], [i, i], color="#294f6d")
            ax.scatter([mean], [i], color="#294f6d")
        ax.set_yticks(range(len(pairs)), [k for k, _ in pairs])
        ax.axvline(0, color="black", linewidth=1)
        ax.set(xlabel="Confirmation joint MSE difference", title="Paired differences across development groups")
        save_plot(fig, out / "paired_source_effects.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    runs, refs, provenance = collect_runs(args.private)
    plan = read_json(Path("configs/training_quantum_attribution_v1.json"))
    json_out(args.out / "experiment_plan.json", plan)
    if not runs:
        raise ValueError("No complete production trials")
    quantum_provenance = [v["omg_quantum_provenance"] for k, v in provenance.items() if k.startswith("quantum")]
    if quantum_provenance and any(v != quantum_provenance[0] for v in quantum_provenance):
        raise ValueError("Quantum plans or keys differ across seeds")
    comparisons = paired(runs)
    json_out(args.out / "paired_group_comparisons.json", comparisons)
    json_out(args.out / "decision_gates.json", decisions(runs, comparisons))
    json_out(args.out / "split_and_input_provenance.json", provenance)
    matrix, classic, quantum, horizons = [], [], [], []
    diagnostics, checkpoints = {}, {}
    for (domain, topology, arm, seed), run in runs.items():
        meta = {"domain": domain, "topology": topology, "arm": arm, "seed": seed}
        key = "/".join(str(v) for v in meta.values())
        chosen, ep = run["chosen"], run["epochs"]
        checkpoints[key] = {"path": run["file"], **chosen}
        diagnostics[key] = {"contract": run["contract"], "epochs": [{
            **{k: v for k, v in e.items() if k not in ("evaluation", "steps")},
            "steps": len(e["steps"]),
            "gradient_norm_mean": float(np.mean([s["gradient_l2_preclip"] for s in e["steps"]])) if e["steps"] else None,
            "first_batch_task_cosine": e["steps"][0]["shared_fusion_task_gradient_cosine"] if e["steps"] else None,
            "fit_joint": joint(e["evaluation"]["train"]), "inner_joint": joint(e["evaluation"]["held"]),
            } for e in ep]}
        row = {**meta, "status": "completed", "selected_epoch": chosen["epoch"],
               "confirmation": joint(run["confirmation"]), "fit_seconds": run["contract"]["fit_seconds"],
               "gpu_peak_bytes": chosen["gpu_peak_bytes"], "trainable_parameters": chosen["parameter_count"]}
        for name, e in (("initial", ep[0]), ("selected", ep[chosen["epoch"]]), ("final", ep[-1])):
            row[f"fit_{name}"] = joint(e["evaluation"]["train"])
            row[f"inner_{name}"] = joint(e["evaluation"]["held"])
        matrix.append(row)
        table = classic if topology == "b2" else quantum
        for split in ("fit", "inner", "confirmation"):
            stats = (ep[chosen["epoch"]]["evaluation"]["train"] if split == "fit" else selected(run, split))
            flatten(stats, {**meta, "split": split}, table, horizons)
    for name, data in refs.items():
        stage, filename = name.split("/")
        prefix, split = filename.split("_references_")
        domain = "case" if prefix == "case" else "omg"
        for arm, stats in data.items():
            flatten(stats, {"domain": domain, "topology": prefix, "arm": arm, "seed": stage, "split": split},
                    (quantum if prefix == "omg_quantum" else classic), horizons)
    distribution_path = args.private / "b2/omg_distribution.json"
    json_out(args.out / "training_diagnostics.json", {"fits": diagnostics,
        "omg_distribution": read_json(distribution_path) if distribution_path.exists() else None})
    json_out(args.out / "checkpoint_manifest.json", checkpoints)
    json_out(args.out / "reference_metrics.json", refs)
    write_csv(args.out / "experiment_matrix.csv", matrix)
    write_csv(args.out / "generalization_metrics.csv", classic)
    write_csv(args.out / "quantum_attribution_metrics.csv", quantum)
    write_csv(args.out / "forecast_horizon_metrics.csv", horizons)
    draw(args.out, runs, comparisons)


if __name__ == "__main__":
    main()
