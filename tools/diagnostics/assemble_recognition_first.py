"""Publish paired state/forecast evidence and verify matched archived references."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.assemble_training_quantum_attribution import effects, flatten, interval, save_plot, write_csv
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha


TASKS = ("recognition", "forecast", "first_future_displacement", "terminal_displacement",
         "anchored_displacement")
CHANNELS = ("valence", "arousal")


def group_delta(a, b, task, c):
    return np.asarray(a[task][c]["anonymous_group_mse"]) - b[task][c]["anonymous_group_mse"]


def comparisons(evaluation, followup, seeds, ref_seeds):
    result = {}
    for split, entry in evaluation.items():
        metrics = entry["metrics"]
        candidates = followup["cells"][split]
        comparisons_by_seed = {}
        for seed in seeds:
            tests = {
                "coverage_vs_static_hold": (metrics[f"coverage_hold_{seed}"], metrics[f"static_hold_{seed}"]),
                "coverage_vs_pooled_hold": (metrics[f"coverage_hold_{seed}"], metrics["pooled_ridge_hold"]),
                "coverage_dynamics_vs_hold": (metrics[f"coverage_dynamics_{seed}"], metrics[f"coverage_hold_{seed}"]),
                "static_dynamics_vs_hold": (metrics[f"static_dynamics_{seed}"], metrics[f"static_hold_{seed}"]),
                "centered_coverage_vs_hold": (candidates[f"coverage_{seed}"]["centered_shape"]["metrics"],
                                              metrics[f"coverage_hold_{seed}"]),
            }
            for ref in ref_seeds:
                tests[f"coverage_hold_vs_b2_hold_{ref}"] = (metrics[f"coverage_hold_{seed}"], metrics[f"b2_hold_{ref}"])
                tests[f"coverage_hold_vs_b2_direct_{ref}"] = (metrics[f"coverage_hold_{seed}"], metrics[f"b2_direct_{ref}"])
            comparisons_by_seed[str(seed)] = {
                name: {t: {"sum": interval(effects(a, b, (t,))),
                          **{c: interval(group_delta(a, b, t, c)) for c in CHANNELS}}
                       for t in TASKS} for name, (a, b) in tests.items()}
        average = {}
        for name, tasks in next(iter(comparisons_by_seed.values())).items():
            average[name] = {}
            for task, endpoints in tasks.items():
                average[name][task] = {
                    channel: interval(np.mean([all_tests[name][task][channel]["anonymous_group_differences"]
                                               for all_tests in comparisons_by_seed.values()], axis=0))
                    for channel in endpoints}
        result[split] = {"by_seed": comparisons_by_seed, "seed_average": average}
    return result


def decide(scores, pairs, seeds, reference_seeds):
    controls = ["coverage_vs_static_hold", "coverage_vs_pooled_hold"]
    controls += [f"coverage_hold_vs_b2_hold_{s}" for s in reference_seeds]
    per_split = {split: {seed: {k: cases[k]["recognition"]["sum"]["mean"] < 0 for k in controls}
                         for seed, cases in v["by_seed"].items()} for split, v in pairs.items()}
    lower = all(all(v.values()) for vals in per_split.values() for v in vals.values())
    ci = pairs["confirmation"]["seed_average"]
    recognition = lower and all(ci[k]["recognition"]["sum"]["interval"][1] < 0 for k in controls[1:])
    motion = {}
    for arm in ("coverage", "static"):
        skill = {split: {str(seed): {t: [v["skill_vs_zero"] for v in m["metrics"][f"{arm}_dynamics_{seed}"][t].values()]
                                    for t in TASKS[2:4]} for seed in seeds} for split, m in scores.items()}
        meets = all(s is not None and s > 0 for split in skill.values()
                    for metrics in split.values() for endpoints in metrics.values() for s in endpoints)
        motion[arm] = {"skills": skill, "passed": meets and
                       ci[f"{arm}_dynamics_vs_hold"]["first_future_displacement"]["sum"]["interval"][1] < 0}
    return {"recognition": {"passed": recognition, "coverage_candidate_by_partition_seed": per_split},
            "motion": motion, "production_extension": "Deferred when primary promotion gate fails"}


def draw(out, results, nested, hist, seed, ref):
    names = (f"b2_direct_{ref}", f"b2_hold_{ref}", "pooled_ridge_hold", f"static_hold_{seed}",
             f"coverage_hold_{seed}", f"coverage_dynamics_{seed}", f"centered_{seed}")
    labels = ("B2 direct", "B2 hold", "Pooled hold", "Static hold", "Coverage hold", "Dynamics", "Centered shape")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, task in zip(axes, ("recognition", "forecast"), strict=True):
        for i, name in enumerate(names):
            vals = []
            for split, entry in results.items():
                source = (nested["cells"][split][f"coverage_{seed}"]["centered_shape"]["metrics"]
                          if name.startswith("centered") else entry["metrics"][name])
                vals.append(sum(v["group_macro_mse"] for v in source[task].values()))
            ax.scatter([i - .1, i + .1], vals, color=["#426a88", "#9d503b"])
        ax.scatter([], [], color="#426a88", label="Inner")
        ax.scatter([], [], color="#9d503b", label="Confirmation")
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_title(f"{task.capitalize()} sum of VA source-macro MSE")
        ax.legend()
    save_plot(fig, out / "recognition_and_forecast.svg")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, epochs in hist.items():
        line, = ax.plot([e["epoch"] for e in epochs], [e["inner_joint"] for e in epochs], marker="o",
                        label=f"B2 {name} inner")
        ax.plot([e["epoch"] for e in epochs], [e["fit_joint"] for e in epochs], linestyle="--", color=line.get_color())
    ax.set(xlabel="Epoch", ylabel="Joint VA level MSE", title="Original B2 checkpoint training histories")
    ax.legend()
    save_plot(fig, out / "frozen_b2_training.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("private", "followup", "out", "previous"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    plan_path = Path("configs/recognition_first_v1.json")
    shape_path = Path("configs/recognition_shape_v1.json")
    plan = read_json(plan_path)
    results, fit, provenance = (read_json(args.private / f"{n}.json")
                                for n in ("evaluation", "fit_diagnostics", "provenance"))
    followup = read_json(args.followup)
    if provenance["plan_sha256"] != sha(plan_path) or followup["plan_sha256"] != sha(shape_path):
        raise ValueError("Frozen experiment plan changed")
    seeds, ref = plan["crossfit_seeds"], plan["reference_checkpoint_seeds"]
    pair = comparisons(results, followup, seeds, ref)
    hist = read_json(args.previous / "training_diagnostics.json")["fits"]
    history = {str(seed): [{"epoch": e["epoch"], "fit_joint": e["fit_joint"], "inner_joint": e["inner_joint"],
                           "steps": e["steps"]} for e in hist[f"omg/b2/reference/{seed}"]["epochs"]] for seed in ref}
    json_out(args.out / "experiment_plan.json", plan)
    json_out(args.out / "shape_plan.json", read_json(shape_path))
    json_out(args.out / "evaluation.json", results)
    json_out(args.out / "fit_diagnostics.json", {**fit, "frozen_b2_training_history": history})
    json_out(args.out / "shape_followup.json", followup)
    json_out(args.out / "provenance.json", {**provenance, "assembler_sha256": sha(Path(__file__)),
        "prior_training_history_sha256": sha(args.previous / "training_diagnostics.json")})
    json_out(args.out / "paired_comparisons.json", pair)
    json_out(args.out / "decision_gates.json", decide(results, pair, seeds, ref))
    rows, horizons = [], []
    for split, content in results.items():
        for name, value in content["metrics"].items():
            flatten(value, {"arm": name, "split": split}, rows, horizons)
        for label, cases in followup["cells"][split].items():
            flatten(cases["centered_shape"]["metrics"], {"arm": f"{label}_centered", "split": split}, rows, horizons)
    write_csv(args.out / "group_metrics.csv", rows)
    write_csv(args.out / "horizon_metrics.csv", horizons)
    draw(args.out, results, followup, history, seeds[0], ref[0])


if __name__ == "__main__":
    main()
