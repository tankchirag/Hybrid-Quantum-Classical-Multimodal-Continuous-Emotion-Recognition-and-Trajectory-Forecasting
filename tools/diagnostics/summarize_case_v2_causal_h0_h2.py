"""Publish aggregate metrics from the private CASE H0/H2 run directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


CHANNELS = ("valence", "arousal")
TASKS = ("recognition", "forecast", "anchored_displacement",
         "first_future_displacement", "adjacent_change", "terminal_displacement")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def table(path, rows):
    if rows:
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(run, out, prepared, replay=None):
    out.mkdir()
    provenance = read(prepared / "provenance.json")
    config = provenance["config"]
    reference = read(prepared / "references.json")
    records, curves, checkpoints, metrics, horizons, motion, pairs = [], [], [], [], [], [], []
    arms, replay_checks, direction, forecast_examples = {}, [], [], []
    workload = {p.parent: read(p) for p in sorted(run.glob("*/run.json"))}
    primary = [path for path, meta in workload.items()
               if meta.get("teacher_variant", "raw_waveform_ridge") == "raw_waveform_ridge"]
    followups = [path for path in workload if path not in primary]
    write(out / "git_and_workload_provenance.json", list(workload.values()))
    write(out / "causal_waveform_correctness.json", read(prepared / "waveform_audit.json"))
    write(out / "teacher_crossfit.json", read(prepared / "teacher_models.json"))
    write(out / "baselines.json", reference)
    write(out / "preprocessing_provenance.json", provenance)
    write(out / "splits.json", {split: {"participants": config[split],
          "examples": sum(key[0] in config[split] for key in provenance["keys"])}
          for split in ("fit", "inner", "confirmation")})
    write(out / "teacher_quality_and_availability.json", {
        "metrics": {split: reference[split]["waveform_teacher_persistence"]["recognition"]
                    for split in reference},
        "valid_slots": 110, "cold_start_slots": 10, "observed_lag_ms": 500,
        "teacher_uses_completed_frames": 10, "valid_history_fraction": 110 / 120,
    })
    for method in config["methods"]:
        for seed in config["seeds"]:
            for condition in ("h0", "h2"):
                name = f"{method}_{condition}_{seed}"
                candidates = [p / name for p in primary if (p / name / "held_results.json").exists()]
                meta = {"method": method, "seed": seed, "condition": condition}
                if len(candidates) > 1:
                    raise ValueError(f"Duplicate completed arm {name}")
                if not candidates:
                    partial = [file for path in primary for file in (path / name).glob("epoch_*.json")]
                    records.append({**meta, "status": "incomplete" if partial else "not measured",
                                    "last_recorded_epoch": max((int(p.stem[-2:]) for p in partial), default=None)})
                    continue
                path = candidates[0]
                chosen = read(path / "selection.json")
                digest = sha(path / "best.pt")
                if digest != chosen["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint hash mismatch for {name}")
                record = {**meta, "status": "completed", **chosen, "path": str(path / "best.pt"),
                          "training_provenance": read(path.parent / "run.json")}
                records.append({**meta, "status": record["status"], "selected_epoch": chosen["epoch"]})
                checkpoints.append(record)
                evaluation_path = path
                if replay and (replay / name / "held_results.json").exists():
                    evaluation_path = replay / name
                    replay_checks.append({**meta, **read(evaluation_path / "replay_parity.json")})
                held = read(evaluation_path / "held_results.json")
                if (evaluation_path / "example_private.npz").exists():
                    forecast_examples.append((meta, evaluation_path / "example_private.npz"))
                arms[method, seed, condition] = held
                for file in sorted(path.glob("epoch_*.json")):
                    row = read(file)
                    fit = row["evaluation"]["train"]
                    curves.append({**meta, "epoch": row["epoch"], "inner_joint_mse": row["criterion"],
                                   "fit_joint_mse": sum(fit[t][c]["mse"] for t in TASKS[:2] for c in CHANNELS),
                                   "lr": row["lr"], "seconds": row["seconds"],
                                   "updates": len(row["steps"])})
                for split, result in held.items():
                    for treatment in ("metrics", "zero_history_control"):
                        if treatment not in result:
                            continue
                        for task in TASKS:
                            for ch in CHANNELS:
                                if task not in result[treatment]:
                                    continue
                                stats = result[treatment][task][ch]
                                row = {**meta, "split": split, "evaluation": treatment,
                                       "task": task, "channel": ch,
                                       **{k: v for k, v in stats.items() if not isinstance(v, (list, dict))}}
                                metrics.append(row)
                                if task == "forecast":
                                    if stats.get("direction_strata"):
                                        direction.append({**meta, "split": split, "evaluation": treatment,
                                                          "channel": ch, "strata": stats["direction_strata"]})
                                    for step, values in enumerate(stats["horizon_metrics"], 1):
                                        horizons.append({**meta, "split": split, "evaluation": treatment,
                                                         "channel": ch, "seconds": step * .5, **values})
                                if task in TASKS[2:]:
                                    motion.append(row)
    for method in config["methods"]:
        paired = [(arms[method, seed, "h0"], arms[method, seed, "h2"]) for seed in config["seeds"]
                  if (method, seed, "h0") in arms and (method, seed, "h2") in arms]
        if not paired:
            continue
        for split in ("inner", "confirmation"):
            for task in TASKS:
                for ch in CHANNELS:
                    common = ("eda_direct_ridge", "eda_persistence", "waveform_teacher_persistence",
                              "train_mean", "own_current_persistence", "zero_change")
                    for condition, comparisons in (("h0", common), ("h2", common + ("h0", "zero_history_control"))):
                        for comparator in comparisons:
                            if ((comparator == "zero_change" and task in TASKS[:2])
                                    or (comparator == "own_current_persistence" and task != "forecast")
                                    or (comparator.endswith("persistence") and task in TASKS[2:])):
                                continue
                            differences = []
                            for h0, h2 in paired:
                                student = h0 if condition == "h0" else h2
                                if task not in student[split]["metrics"]:
                                    continue
                                stats = student[split]["metrics"][task][ch]
                                if comparator == "h0":
                                    base = h0[split]["metrics"][task][ch]["anonymous_group_mse"]
                                elif comparator == "zero_change":
                                    base = stats["anonymous_group_zero_mse"]
                                elif comparator == "own_current_persistence":
                                    base = stats["anonymous_group_hold_mse"]
                                elif comparator == "zero_history_control":
                                    base = student[split][comparator][task][ch]["anonymous_group_mse"]
                                else:
                                    if task not in reference[split][comparator]:
                                        continue
                                    base = reference[split][comparator][task][ch]["anonymous_group_mse"]
                                differences.append(np.asarray(stats["anonymous_group_mse"]) - base)
                            if not differences:
                                continue
                            scores = np.mean(differences, axis=0)
                            draws = np.random.default_rng(42).choice(scores, (10000, len(scores))).mean(1)
                            pairs.append({"method": method, "split": split, "task": task, "channel": ch,
                                          "comparison": f"{condition}_minus_{comparator}", "seed_pairs": len(differences),
                                          "participants": len(scores), "group_mean": float(scores.mean()),
                                          "ci95": np.quantile(draws, (.025, .975)).tolist(),
                                          "seed_mean_differences": np.mean(differences, axis=1).tolist(),
                                          "paired_group_differences": scores.tolist()})
    table(out / "experiment_matrix.csv", records)
    table(out / "recognition_metrics.csv", [r for r in metrics if r["task"] == "recognition"])
    table(out / "forecast_level_metrics.csv", [r for r in metrics if r["task"] == "forecast"])
    table(out / "forecast_horizons.csv", horizons)
    table(out / "forecast_change_metrics.csv", motion)
    clipped_checkpoints, clipped_results = clipped_followup(
        followups, workload, arms, curves, forecast_examples)
    write(out / "clipped_teacher_followup.json", clipped_results)
    write(out / "clipped_teacher_checkpoint_manifest.json", clipped_checkpoints)
    write(out / "decision_gates.json", assess_gates(pairs, records, clipped_results))
    write(out / "checkpoint_manifest.json", checkpoints)
    write(out / "paired_subject_uncertainty.json", pairs)
    write(out / "stimulus_forecast_errors.json", [
        {"method": m, "seed": s, "condition": c, "split": split, **result["clip_forecast_mse"]}
        for (m, s, c), held in arms.items() for split, result in held.items()])
    write(out / "prediction_direction_strata.json", direction)
    write(out / "label_free_replay_parity.json", replay_checks)
    table(out / "training_curves.csv", curves)
    figure(curves, out / "learning_curves.svg")
    example_figure(forecast_examples, run / "predeclared_trajectory_examples.svg")
    return len(checkpoints)


def interval(sample):
    draws = np.random.default_rng(42).choice(sample, (10000, len(sample))).mean(1)
    return np.quantile(draws, (.025, .975)).tolist()


def clipped_followup(paths, workload, arms, curves, examples):
    checkpoints, comparisons = [], []
    actual = {}
    for directory in paths:
        for path in sorted(directory.glob("b2_h2_*")):
            if not (path / "held_results.json").exists():
                continue
            seed = int(path.name.rsplit("_", 1)[1])
            selection = read(path / "selection.json")
            checkpoint = path / "best.pt"
            if sha(checkpoint) != selection["checkpoint_sha256"] or seed in actual:
                raise ValueError(f"Clipped teacher checkpoint mismatch: {path}")
            checkpoints.append({"seed": seed, "path": str(checkpoint),
                                **selection, "training_provenance": workload[directory]})
            actual[seed] = read(path / "held_results.json")
            for file in sorted(path.glob("epoch_*.json")):
                row = read(file)
                fit = row["evaluation"]["train"]
                curves.append(dict(method="b2", condition="h2 clipped", seed=seed, epoch=row["epoch"],
                                   inner_joint_mse=row["criterion"],
                                   fit_joint_mse=sum(fit[t][c]["mse"] for t in TASKS[:2] for c in CHANNELS),
                                   lr=row["lr"], seconds=row["seconds"], updates=len(row["steps"])))
            examples.append(({"method": "b2", "seed": seed, "condition": "h2 clipped"},
                             path / "example_private.npz"))
    for split in ("inner", "confirmation"):
        for task in TASKS:
            for channel in CHANNELS:
                for reference in ("h0", "h2", "zero_history_control"):
                    differences, levels = [], []
                    for seed, result in sorted(actual.items()):
                        paired = arms.get(("b2", seed, reference))
                        if reference == "zero_history_control":
                            baseline = result[split][reference]
                        elif paired:
                            baseline = paired[split]["metrics"]
                        else:
                            continue
                        model = result[split]["metrics"]
                        if task not in baseline:
                            continue
                        level = model[task][channel]
                        differences.append(np.asarray(level["anonymous_group_mse"])
                                           - baseline[task][channel]["anonymous_group_mse"])
                        levels.append(level)
                    if differences:
                        scores = np.mean(differences, axis=0)
                        comparisons.append({"split": split, "task": task, "channel": channel,
                                            "reference": reference, "seed_pairs": len(differences),
                                            "group_mean": float(scores.mean()), "ci95": interval(scores),
                                            "seed_mean_differences": np.mean(differences, axis=1).tolist(),
                                            "mean_clipped_h2_mse": float(np.mean([d["mse"] for d in levels]))})
    return checkpoints, comparisons


def assess_gates(pairs, records, clipped):
    gate = {}
    for method in sorted({record["method"] for record in records}):
        scoped = [r for r in pairs if r["method"] == method]
        checks = {}
        for task, reference in (
            ("recognition", "h0"),
            ("forecast", "h0"),
            ("forecast", "eda_persistence"),
            ("forecast", "own_current_persistence"),
            ("first_future_displacement", "zero_change"),
            ("terminal_displacement", "zero_change"),
        ):
            rows = [r for r in scoped if r["task"] == task and r["comparison"] == f"h2_minus_{reference}"]
            complete = len(rows) == 4 and all(r["seed_pairs"] == 3 for r in rows)
            passed = complete and all(r["ci95"][1] < 0 and max(r["seed_mean_differences"]) < 0 for r in rows)
            checks[f"{task}_versus_{reference}"] = {"complete": complete, "passed": passed}
        gate[method] = checks
    return {"rule": "Both channels and held cohorts, every paired seed direction favorable, upper paired 95% bound below zero",
            "method_gates": gate, "clipped_teacher_result_scope": "exploratory follow-up on previously studied cohorts",
            "clipped_teacher_comparisons": len(clipped), "sealed_test_accessed": False}


def figure(curves, destination):
    if not curves:
        return
    from matplotlib import pyplot as plt
    methods = sorted({row["method"] for row in curves})
    fig, axes = plt.subplots(len(methods), 2, squeeze=False, figsize=(10, 2.8 * len(methods)))
    for i, method in enumerate(methods):
        combinations = sorted({(x["seed"], x["condition"]) for x in curves if x["method"] == method})
        for j, field in enumerate(("fit_joint_mse", "inner_joint_mse")):
            ax = axes[i, j]
            for seed, condition in combinations:
                rows = [r for r in curves if (r["method"], r["seed"], r["condition"]) ==
                        (method, seed, condition)]
                ax.plot([r["epoch"] for r in rows], [r[field] for r in rows], label=f"{condition}, {seed}")
            ax.set(title=f"{method.upper()} · {field.split('_')[0]}", xlabel="Epoch", ylabel="Joint MSE")
            ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def example_figure(examples, destination):
    if not examples or destination.exists():
        return
    from matplotlib import pyplot as plt
    methods = sorted({meta["method"] for meta, _ in examples})
    fig, grid = plt.subplots(len(methods), 2, squeeze=False, figsize=(10, 2.5 * len(methods)))
    for i, method in enumerate(methods):
        eligible = [(meta, path) for meta, path in examples if meta["method"] == method and meta["seed"] == 42]
        for j, channel in enumerate(CHANNELS):
            ax = grid[i, j]
            for k, (meta, path) in enumerate(eligible):
                with np.load(path, allow_pickle=False) as data:
                    t = np.arange(21) * .5
                    if k == 0:
                        ax.plot(t, np.r_[data["now"][j], data["future"][:, j]], label="observed", color="black")
                    ax.plot(t, np.r_[data["recognition"][j], data["prediction"][:, j]], label=meta["condition"])
            ax.set(title=f"{method.upper()} · {channel}", xlabel="Seconds after cutoff", ylabel="Scaled VA")
            if eligible:
                ax.legend()
    fig.suptitle("First eligible confirmation window, fixed before scoring")
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    print(f"Verified completed checkpoints: {summarize(args.run, args.out, args.prepared, args.replay)}")
