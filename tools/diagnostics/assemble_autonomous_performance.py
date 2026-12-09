"""Publish paired comparisons and measured scope from the CPU information probes."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.assemble_training_quantum_attribution import effects, interval, joint
from tools.diagnostics.omg_expressive_information import csv_out, json_out, read_json, sha


TASKS = ("recognition", "forecast")
CHANGE = ("first_future_displacement",)


def paired(case, omg, plan):
    record = {"case": {}, "omg": {}}
    for cohort in (1, 2):
        prefix = f"cohort{cohort}"
        for comparison in ("clip_held_minus_familiar", "conditioned_minus_schedule",
                           "conditioned_minus_joint_ridge"):
            record["case"][prefix + "/" + comparison] = {}
            for task in (TASKS, CHANGE):
                differences = []
                for suffix in plan["case"]["clip_suffixes"]:
                    base = f"{prefix}_clips{suffix}"
                    familiar = case[base + "_clip_familiar"]
                    crossed = case[base + "_clip_held"]
                    if familiar["held"] != crossed["held"] or familiar["fit"]["windows"] != crossed["fit"]["windows"]:
                        raise ValueError("CASE matched evaluation keys or sample counts changed")
                    if comparison == "clip_held_minus_familiar":
                        a, b = crossed["metrics"]["conditional_residual"], familiar["metrics"]["conditional_residual"]
                    else:
                        models = crossed["metrics"]
                        a = models["conditional_residual"]
                        b = models["schedule" if comparison.endswith("schedule") else "joint_ridge"]
                    differences.append(effects(a, b, task))
                record["case"][prefix + "/" + comparison]["+".join(task)] = interval(np.mean(differences, axis=0))
    for split, entry in omg.items():
        cell = entry["metrics"]
        for contrast in ("ordered_minus_pool", "ordered_minus_shuffled", "pool_minus_mean"):
            record["omg"][split + "/" + contrast] = {}
            for task in (TASKS, CHANGE):
                if contrast == "ordered_minus_shuffled":
                    delta = np.mean([effects(cell["ordered"], cell[f"shuffle_{s}"], task)
                                     for s in plan["omg"]["shuffle_seeds"]], axis=0)
                else:
                    a, b = ("ordered", "pool") if contrast == "ordered_minus_pool" else ("pool", "train_mean")
                    delta = effects(cell[a], cell[b], task)
                record["omg"][split + "/" + contrast]["+".join(task)] = interval(delta)
    return record


def flatten(domain, cells):
    for cell, payload in cells.items():
        for model, stats in payload["metrics"].items():
            for task, channels in stats.items():
                for channel, values in channels.items():
                    base = {"domain": domain, "cell": cell, "model": model, "task": task, "channel": channel}
                    yield {**base, "group": "all",
                           **{k: v for k, v in values.items() if not isinstance(v, (dict, list))}}
                    bias = values.get("anonymous_group_bias", [])
                    for i, err in enumerate(values["anonymous_group_mse"], 1):
                        yield {**base, "group": i, "mse": err, "signed_bias": bias[i - 1] if bias else None}


def plot(cells, other, path):
    fig, grid = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax = grid[0]
    clips = sorted(k for k in cells if k.endswith("_clip_held"))
    x = np.arange(len(clips))
    for name in ("schedule", "physiology", "conditional_residual"):
        ax.plot(x, [joint(cells[k]["metrics"][name]) for k in clips], marker="o", label=name)
    ax.set_xticks(x, ["People 1–5\nClips 1", "People 1–5\nClips 2", "People 6–10\nClips 1", "People 6–10\nClips 2"])
    ax.set(title="CASE: unseen people and clips", ylabel="Joint group-macro MSE")
    ax.legend(fontsize=8)
    ax = grid[1]
    names = ("train_mean", "mask_only", "pool", "ordered", "pool_persistence")
    for x, name in enumerate(names):
        values = [joint(other[k]["metrics"][name]) for k in ("inner", "confirmation")]
        ax.scatter([x - .08, x + .08], values, color=["#436488", "#aa5231"])
    ax.scatter([], [], color="#436488", label="Inner")
    ax.scatter([], [], color="#aa5231", label="Confirmation")
    ax.set_xticks(range(len(names)), ["Mean", "Mask", "Pooled", "Ordered", "Ridge hold"], rotation=20)
    ax.set(title="OMG: unseen development sources", ylabel="Joint group-macro MSE")
    ax.legend(fontsize=8)
    fig.savefig(path, metadata={"Date": None})
    path.write_text("".join(f"{line.rstrip()}\n" for line in path.read_text().splitlines()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robust", type=Path, required=True)
    parser.add_argument("--breadth", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    plan_path = Path("configs/autonomous_performance_v1.json")
    plan = read_json(plan_path)
    run = read_json(args.private / "run.json")
    if run["plan_sha256"] != sha(plan_path):
        raise ValueError("Experiment plan changed")
    case, omg = (read_json(args.private / f"{k}.json") for k in ("case", "omg"))
    json_out(args.out / "experiment_plan.json", plan)
    comparisons = paired(case["cells"], omg["cells"], plan)
    robust = read_json(args.robust)
    followup_path = Path("configs/autonomous_case_extrapolation_v1.json")
    if robust["plan_sha256"] != sha(followup_path):
        raise ValueError("Follow-up plan changed")
    comparisons["extrapolation"] = {}
    for cell, payload in robust["cells"].items():
        models = payload["metrics"]
        comparisons["extrapolation"][cell] = {
            f"{a}_minus_{b}": {"+".join(t): interval(effects(models[a], models[b], t)) for t in (TASKS, CHANGE)}
            for a, b in (("output_bound", "raw"), ("robust", "output_bound"), ("robust", "schedule"))}
    breadth = read_json(args.breadth)
    breadth_path = Path("configs/autonomous_omg_breadth_v1.json")
    breadth_plan = read_json(breadth_path)
    if breadth["plan_sha256"] != sha(breadth_path):
        raise ValueError("Source breadth plan changed")
    for key, v in breadth["fit_identities"].items():
        if key != "all_fit" and v["windows"] != breadth_plan["window_budget"]:
            raise ValueError("Source breadth window budget differed")
    comparisons["source_breadth"] = {}
    narrow, wide = breadth_plan["source_counts"]
    for split, entry in breadth["cells"].items():
        models = entry["metrics"]
        comparisons["source_breadth"][split] = {
            "+".join(t): interval(np.mean([effects(models[f"{wide}_sources_{i}"],
                                                   models[f"{narrow}_sources_{i}"], t)
                                          for i in breadth_plan["selection_seeds"]], axis=0))
            for t in (TASKS, CHANGE)}
    json_out(args.out / "paired_comparisons.json", comparisons)
    json_out(args.out / "source_breadth_followup.json", breadth)
    json_out(args.out / "source_breadth_plan.json", breadth_plan)
    json_out(args.out / "robustness_followup.json", robust)
    json_out(args.out / "robustness_plan.json", read_json(followup_path))
    json_out(args.out / "provenance.json", {**run, "case_raw_sha256": case["source_sha256"],
        "omg_window_manifest_sha256": omg["manifest_sha256"], "omg_partitions": omg["partitions"],
        "assembler_sha256": sha(Path(__file__)), "scope": "Development only; no new model checkpoints"})
    output = {"case": case["cells"], "omg": omg["cells"], "case_extrapolation": robust["cells"], "omg_source_breadth": breadth["cells"]}
    json_out(args.out / "evaluation.json", {k: output[k] for k in ("case", "omg")})
    csv_out(args.out / "metrics.csv", [row for domain, cells in output.items() for row in flatten(domain, cells)])
    plot(case["cells"], omg["cells"], args.out / "held_group_errors.svg")


if __name__ == "__main__":
    main()
