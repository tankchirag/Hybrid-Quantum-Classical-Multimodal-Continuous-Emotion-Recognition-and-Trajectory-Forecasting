"""Publish paired objectives and selected-checkpoint sensitivity for guarded CASE."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.assemble_training_quantum_attribution import effects, flatten, interval, save_plot, write_csv
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha
from training.case_multitask_benchmark import TASKS, task_error


def valid_metrics(values, tasks):
    if tasks == ("recognition",):
        return {"recognition": values["recognition"]}
    if tasks == ("forecast",):
        selected = {name: v for name, v in values.items() if name not in ("recognition", "anchored_displacement")}
        untrained_comparators = {"mse_minus_recognition_hold", "hold", "anonymous_group_hold_mse"}
        selected["forecast"] = {channel: {k: v for k, v in metrics.items() if k not in untrained_comparators}
                                for channel, metrics in selected["forecast"].items()}
        return selected
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    plan_path = Path("configs/case_multitask_benchmark_v1.json")
    plan = read_json(plan_path)
    prov = read_json(args.private / "provenance.json")
    if read_json(args.private / "complete.json") != {"smoke": False} or prov["plan_sha256"] != sha(plan_path):
        raise ValueError("Study or key provenance incomplete")
    json_out(args.out / "experiment_plan.json", plan)
    json_out(args.out / "provenance.json", {**prov, "assembler_sha256": sha(Path(__file__))})
    eda = read_json(args.private / "eda_loso.json")
    json_out(args.out / "eda_development_loso.json", eda)
    refs = read_json(args.private / "references.json")
    json_out(args.out / "matched_references.json", refs)
    rows, horizons, model_summary = [], [], []
    selected, checkpoints, trajectories, persistence, runs = {}, {}, {}, {}, {}
    fig, grid = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for col, seed in enumerate(plan["seeds"]):
        for arm, tasks in TASKS.items():
            name = f"{arm}_{seed}"
            folder = args.private / name
            comp = read_json(folder / "comparison.json")
            epochs = [read_json(p) for p in sorted(folder.glob("epoch_*.json"))]
            checkpoints[name] = {n: {k: v[k] for k in ("path", "sha256")} for n, v in comp["epochs"].items()}
            for v in checkpoints[name].values():
                if sha(Path(v["path"])) != v["sha256"]:
                    raise ValueError("Checkpoint changed")
            selected[name] = comp["selection"]
            trajectories[name] = []
            for e in epochs:
                values = {"epoch": e["epoch"], "steps": len(e["steps"]),
                          "gradient_cosine_first_batch": e["steps"][0]["shared_fusion_task_gradient_cosine"] if e["steps"] else None,
                          "components_first_update": e["components_first_update"], "seconds": e["seconds"]}
                values.update({s: {t: task_error(v, t) for t in tasks} for s, v in e["evaluation"].items()})
                trajectories[name].append(values)
            for methodology in ("fixed", "selected"):
                for task in tasks:
                    epoch = comp["selection"]["fixed" if methodology == "fixed" else task]
                    last = comp["epochs"][str(epoch)]["confirmation"]
                    held = epochs[epoch]["evaluation"]["held"]
                    fit = epochs[epoch]["evaluation"]["train"]
                    for split, vals in (("fit", fit), ("inner", held), ("confirmation", last)):
                        runs[f"{methodology}/{split}/{task}/{name}"] = vals
                        model_summary.append({"seed": seed, "arm": arm, "task": task, "regime": methodology,
                                              "split": split, "epoch": epoch, "macro_mse": task_error(vals, task)})
            e = comp["selection"]["fixed"]
            for split, stat in (("fit", epochs[e]["evaluation"]["train"]), ("inner", epochs[e]["evaluation"]["held"]),
                                ("confirmation", comp["epochs"][str(e)]["confirmation"])):
                flatten(valid_metrics(stat, tasks), {"arm": arm, "seed": seed, "split": split}, rows, horizons)
            hold = comp["epochs"][str(e)]["recognition_hold"]
            if hold is not None:
                persistence[name] = hold
                flatten(hold, {"arm": arm + "_hold", "seed": seed, "split": "confirmation"}, rows, horizons)
            for task in tasks:
                ax = grid[int(task == "forecast"), col]
                line, = ax.plot([e["epoch"] for e in epochs], [task_error(e["evaluation"]["held"], task) for e in epochs],
                                label=arm, marker="o")
                ax.plot([e["epoch"] for e in epochs], [task_error(e["evaluation"]["train"], task) for e in epochs],
                        color=line.get_color(), linestyle="--")
                ax.set(title=f"{task.capitalize()}, seed {seed}", xlabel="Epoch", ylabel="VA subject-macro MSE sum")
                ax.legend(fontsize=8)
    save_plot(fig, args.out/"training_curves.svg")
    for split, v in refs.items():
        for arm, stat in v.items():
            flatten(stat, {"arm": arm, "seed": "", "split": split}, rows, horizons)
    pairs, gates = {}, {}
    for task, arm in (("recognition", "recognition"), ("forecast", "forecast_only")):
        pairs[task] = {}
        for regime in ("fixed", "selected"):
            pairs[task][regime] = {}
            for split in ("inner", "confirmation"):
                delta = {}
                for seed in plan["seeds"]:
                    p = f"{regime}/{split}/{task}"
                    a, b = [runs[f"{p}/{m}_{seed}"] for m in (arm, "direct")]
                    delta[str(seed)] = interval(effects(a, b, (task,)))
                pairs[task][regime][split] = {"by_seed": delta, "seed_average": interval(np.mean(
                    [x["anonymous_group_differences"] for x in delta.values()], axis=0))}
        main_result = pairs[task]["fixed"]
        gates[task] = (all(x["mean"] < 0 for s in main_result.values() for x in s["by_seed"].values())
                       and main_result["confirmation"]["seed_average"]["interval"][1] < 0)
    motion = {}
    for arm in ("direct", "forecast_only"):
        arm_results, confirm = {}, []
        for split in ("inner", "confirmation"):
            arm_results[split] = {}
            for seed in plan["seeds"]:
                stat = runs[f"fixed/{split}/forecast/{arm}_{seed}"]
                a = stat["first_future_displacement"]
                delta = sum(np.asarray(v["anonymous_group_mse"]) - v["anonymous_group_zero_mse"] for v in a.values())
                arm_results[split][str(seed)] = {t: {ch: v["skill_vs_zero"] for ch, v in stat[t].items()}
                                                for t in ("first_future_displacement", "terminal_displacement")}
                if split == "confirmation":
                    confirm.append(delta)
        result = interval(np.mean(confirm, axis=0))
        motion[arm] = {"skills": arm_results, "confirmation_change_minus_zero": result,
                       "passed": all(x is not None and x > 0 for seed in arm_results.values()
                                     for tasks in seed.values() for ch in tasks.values() for x in ch.values())
                       and result["interval"][1] < 0}
    json_out(args.out/"paired_comparisons.json", pairs)
    json_out(args.out/"decision_gates.json", {"tasks": gates, "motions": motion})
    json_out(args.out/"checkpoint_manifest.json", {"diagnostic_weights": checkpoints, "selected_epochs": selected})
    json_out(args.out/"training_history.json", trajectories)
    json_out(args.out/"recognition_holds.json", persistence)
    write_csv(args.out/"experiment_matrix.csv", model_summary)
    write_csv(args.out/"group_metrics.csv", rows)
    write_csv(args.out/"horizon_metrics.csv", horizons)


if __name__ == "__main__":
    main()
