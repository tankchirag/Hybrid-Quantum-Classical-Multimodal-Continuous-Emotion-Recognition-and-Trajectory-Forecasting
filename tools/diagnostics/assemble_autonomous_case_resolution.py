"""Publish paired seed, subject, exposure and motion results for guarded CASE."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.assemble_training_quantum_attribution import (
    effects, flatten, interval, joint, save_plot, write_csv,
)
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha


TASKS = ("recognition", "forecast", "first_future_displacement", "terminal_displacement", "anchored_displacement")


def motion_delta(stats):
    return sum(np.asarray(v["anonymous_group_mse"]) - v["anonymous_group_zero_mse"]
               for v in stats["first_future_displacement"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    for name in ("transfer", "recovered", "scheduler"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    plan_path = Path("configs/autonomous_case_resolution_v1.json")
    plan = read_json(plan_path)
    prov = read_json(args.private / "provenance.json")
    if read_json(args.private / "complete.json") != {"smoke": False} or prov["plan_sha256"] != sha(plan_path):
        raise ValueError("Study or plan is incomplete")
    controls = read_json(args.private / "controls.json")
    results, rows, horizons, history, matrix, checkpoints = {}, [], [], {}, [], {}
    fig, grid = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for col, seed in enumerate(plan["seeds"]):
        for arm in plan["arms"]:
            label = f"{arm}_{seed}"
            folder = args.private / label
            archived = read_json(folder / "confirmation.json")
            epochs = [read_json(p) for p in sorted(folder.glob("epoch_*.json"))]
            checkpoints[label] = {}
            history[label] = []
            for e in epochs:
                history[label].append({"epoch": e["epoch"], "steps": len(e["steps"]), "seconds": e["seconds"],
                    "fit_joint_mse": joint(e["evaluation"]["train"]), "inner_joint_mse": joint(e["evaluation"]["held"]),
                    "criterion": e["criterion"], "lr": e["lr"], "next_lr": e["next_lr"]})
            for regime, epoch in archived["epochs"].items():
                rec = archived["evaluations"][str(epoch)]
                if sha(Path(rec["path"])) != rec["sha256"]:
                    raise ValueError("Checkpoint changed")
                checkpoints[label][regime] = {"epoch": epoch, **{k: rec[k] for k in ("path", "sha256")}}
                for split, m in (("fit", epochs[epoch]["evaluation"]["train"]),
                                 ("inner", epochs[epoch]["evaluation"]["held"]), ("confirmation", rec["direct"])):
                    results[regime, split, arm, seed] = m
                    base = {"arm": arm, "seed": seed, "regime": regime, "split": split, "epoch": epoch}
                    matrix.append({**base, "joint_mse": joint(m),
                                   **{task: sum(v["group_macro_mse"] for v in m[task].values()) for task in TASKS}})
                    flatten(m, base, rows, horizons)
                flatten(rec["hold"], {"arm": arm+"_hold", "seed": seed, "regime": regime,
                                      "split": "confirmation", "epoch": epoch}, rows, horizons)
            for i, t in enumerate(TASKS[:2]):
                ax = grid[i, col]
                def curve(split):
                    return [sum(v["group_macro_mse"] for v in e["evaluation"][split][t].values()) for e in epochs]
                line, = ax.plot([e["epoch"] for e in epochs], curve("held"), marker=".", label=arm)
                ax.plot([e["epoch"] for e in epochs], curve("train"), color=line.get_color(), linestyle="--")
                ax.set(title=f"{t.capitalize()}, seed {seed}", xlabel="Epoch", ylabel="VA subject-macro MSE")
                ax.legend(fontsize=8)
    save_plot(fig, args.out/"training_curves.svg")
    for split, methods in controls.items():
        for arm, m in methods.items():
            flatten(m, {"arm": arm, "seed": "", "regime": "control", "split": split, "epoch": ""}, rows, horizons)
    pairs, gates = {}, {}
    for arm in ("winsor", "eda"):
        pairs[arm] = {}
        for regime in ("short", "selected", "final"):
            pairs[arm][regime] = {}
            for split in ("inner", "confirmation"):
                effects_seed = {str(s): effects(results[regime, split, arm, s],
                                                results[regime, split, "reference", s], TASKS[:2])
                                for s in plan["seeds"]}
                pairs[arm][regime][split] = {"by_seed": {k: interval(a) for k, a in effects_seed.items()},
                                            "seed_average": interval(np.mean(list(effects_seed.values()), axis=0)),
                                            "by_task": {task: interval(np.mean([
                                                effects(results[regime, split, arm, seed],
                                                        results[regime, split, "reference", seed], (task,))
                                                for seed in plan["seeds"]], axis=0)) for task in TASKS}}
        g = pairs[arm]["selected"]
        gates[arm] = {
            "joint_level_improvement": all(a["mean"] < 0 for x in g.values() for a in x["by_seed"].values())
              and g["confirmation"]["seed_average"]["interval"][1] < 0,
            "beats_eda_hold": all(
                sum(v["group_macro_mse"] for v in results["selected", x, arm, s]["forecast"].values()) <
                sum(v["group_macro_mse"] for v in controls[x]["eda_hold"]["forecast"].values())
                for x in ("inner", "confirmation") for s in plan["seeds"])}
    motion = {}
    for name in (*plan["arms"], "all_shape", "winsor_shape", "eda_shape"):
        motion[name] = {}
        for split in ("inner", "confirmation"):
            stats = ([results["selected", split, name, s] for s in plan["seeds"]] if name in plan["arms"]
                     else [controls[split][name]])
            motion[name][split] = {"first_future_minus_zero": interval(np.mean([motion_delta(m) for m in stats], axis=0)),
               "by_channel": {ch: interval(np.mean([np.asarray(m["first_future_displacement"][ch]["anonymous_group_mse"])
                   - m["first_future_displacement"][ch]["anonymous_group_zero_mse"] for m in stats], axis=0))
                   for ch in ("valence", "arousal")},
               "skills": [{t: {ch: v["skill_vs_zero"] for ch, v in m[t].items()} for t in TASKS[2:4]} for m in stats]}
        motion[name]["passed"] = (
            motion[name]["confirmation"]["first_future_minus_zero"]["interval"][1] < 0 and
            all(v is not None and v > 0 for split in ("inner", "confirmation") for m in motion[name][split]["skills"]
                for channels in m.values() for v in channels.values()))
    json_out(args.out/"experiment_plan.json", plan)
    json_out(args.out/"provenance.json", {**prov, "assembler_sha256": sha(Path(__file__))})
    json_out(args.out/"checkpoint_manifest.json", checkpoints)
    json_out(args.out/"training_history.json", history)
    json_out(args.out/"controls.json", controls)
    json_out(args.out/"paired_comparisons.json", pairs)
    json_out(args.out/"decision_gates.json", {"neural": gates, "motion": motion})
    write_csv(args.out/"experiment_matrix.csv", matrix)
    write_csv(args.out/"subject_metrics.csv", rows)
    write_csv(args.out/"horizon_metrics.csv", horizons)
    transfer = read_json(args.transfer)
    recovered = read_json(args.recovered)
    transfer_plan = Path("configs/case_eda_motion_transfer_v1.json")
    recovery_plan = Path("configs/research_checkpoint_recovery_v1.json")
    if transfer["plan_sha256"] != sha(transfer_plan) or recovered["config_sha256"] != sha(recovery_plan):
        raise ValueError("Follow-up plan changed")
    json_out(args.out/"eda_crossed_clip_motion.json", transfer)
    json_out(args.out/"recovered_checkpoint_manifest.json", recovered["checkpoints"])
    json_out(args.out/"environment.json", {"current_cpu_environment": recovered["environment"],
        "gpu_worker": {k: prov[k] for k in ("python", "torch", "numpy", "platform", "cuda", "gpu")},
        "requirements_sha256": sha(Path("requirements.txt")),
        "scope": "Current shared virtual environment and new GPU worker, not a reconstruction of past package locks"})
    with args.scheduler.open() as stream:
        jobs = list(csv.DictReader(stream, delimiter="|"))
    gpu_jobs = [j for j in jobs if j["Partition"] == "gpu"]
    json_out(args.out/"resource_usage.json", {"jobs": jobs,
        "gpu_seconds": sum(int(j["ElapsedRaw"]) for j in gpu_jobs),
        "gpu_requested_minutes": sum(int(j["TimelimitRaw"]) for j in gpu_jobs),
        "gpu_budget_minutes": plan["gpu_budget_minutes"], "max_concurrent_gpu_allocations": 1})
    json_out(args.out/"followup_provenance.json", {"transfer_code_sha256": transfer["source_sha256"],
        "recovery_code_sha256": recovered["code_sha256"], "recovery_config_sha256": recovered["config_sha256"]})


if __name__ == "__main__":
    main()
