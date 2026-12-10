"""Publish paired CASE convergence results and audit checkpoint selection."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from training.case_causal_convergence import read_curves
from training.convergence_pilot import joint

CHANNELS = ("valence", "arousal")
TASKS = ("recognition", "forecast")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def participant_joint(frame):
    return np.sum([frame[task][channel]["anonymous_group_mse"]
                   for task in TASKS for channel in CHANNELS],axis=0)


def rank_audit(curves):
    epochs = [r["epoch"] for r in curves if r["epoch"]>0]
    scores = np.stack([participant_joint(r["evaluation"]["held"]) for r in curves if r["epoch"]>0])
    draws = np.random.default_rng(42).integers(0,scores.shape[1],size=(10000,scores.shape[1]))
    winners = np.argmin(scores[:,draws].mean(2),axis=0)
    return dict(epochs=epochs,macro_joint=scores.mean(1).tolist(),
                selected_after_dropping_each_participant=[
                    epochs[int(np.delete(scores,person,axis=1).mean(1).argmin())]
                    for person in range(scores.shape[1])],
                bootstrap_selection_frequency={epoch:float((winners==j).mean())
                                               for j,epoch in enumerate(epochs)},
                max_macro_pool_difference=max(abs(joint(row["evaluation"]["held"],"mse") -
                                                   joint(row["evaluation"]["held"],"group_macro_mse"))
                                              for row in curves))


def compact(stats, meta):
    return dict(**meta,**{key:value for key,value in stats.items() if not isinstance(value,(list,dict))})


def paired(values, seed=42):
    average = np.mean(values,axis=0)
    draws = np.random.default_rng(seed).choice(average,(10000,len(average))).mean(1)
    return dict(average=float(average.mean()),ci95=np.quantile(draws,(.025,.975)).tolist(),
                participant_differences=average.tolist(),seed_means=np.mean(values,axis=1).tolist())


def summarize(run, previous, prepared, out):
    out.mkdir()
    baseline = read(previous/"baselines/baselines.json")
    config = read(run/"seed_42/run.json")["config"]
    rows, group_rows, horizons, stimuli, curves, checkpoints, schedules, audit, directions = ([] for _ in range(9))
    pairs = defaultdict(list)
    for seed in config["seeds"]:
        fit = run/f"seed_{seed}"
        lock = read(fit/"locked_selection.json")
        raw_curves = read_curves(fit/"fit")
        provenance = read(fit/"run.json")
        checkpoints.append(dict(**lock,workload=provenance))
        schedules.append(dict(seed=seed,pool=2505,traversals=len(raw_curves)-1,
            total_updates=sum(len(row["steps"]) for row in raw_curves),selected_epoch=lock["selection"]["epoch"],
            selected_updates=lock["snapshots"]["selected"]["updates"],status="completed"))
        prior_dir = previous/f"b2_{seed}"
        prior_fixed = previous/"fixed_exposure"/f"b2_{seed}"
        old_optimization = read_curves(prior_dir/"broad")
        audit.append(dict(seed=seed,full_traversal=rank_audit(raw_curves),
                          historical_update_blocks=rank_audit(old_optimization)))
        for treatment, source in (("full_traversal",raw_curves),("broad_update_blocks",old_optimization)):
            updates = 0
            for record in source:
                steps = record["steps"]
                updates += len(steps)
                values = {}
                for split, record_split in (("fit","train"),("inner","held")):
                    for task in TASKS:
                        values[f"{split}_{task}"] = sum(record["evaluation"][record_split][task][c]["group_macro_mse"]
                                                         for c in CHANNELS)
                curves.append(dict(seed=seed,treatment=treatment,epoch_or_block=record["epoch"],
                    cumulative_updates=updates,updates=len(steps),seconds=record["seconds"],lr=record["lr"],
                    training_step_mse=float(np.mean([s["objective"] for s in steps])) if steps else None,**values))
        refs = {tag:{split:scores[tag] for split,scores in baseline.items()} for tag in baseline["inner"]}
        refs.update(historical_480=read(prior_dir/"historical.json"),
                    historical_broad_selected=read(prior_dir/"broad.json"),
                    historical_broad_fixed_9=read(prior_fixed/"fixed_09.json"))
        predictions = {tag:read(run/"evaluation"/f"{seed}_{tag}.json") for tag in lock["snapshots"]}
        diagnostics = {}
        for tag, record in lock["snapshots"].items():
            diagnostics[record["epoch"]] = {
                split:float(participant_joint(predictions[tag][split]).mean())
                for split in ("inner","confirmation")
            }
        audit[-1]["locked_snapshot_joint_mse"] = diagnostics
        audit[-1]["confirmation_rank_of_inner_choice"] = (
            sorted(diagnostics,key=lambda epoch:(diagnostics[epoch]["confirmation"],epoch))
            .index(lock["selection"]["epoch"])+1
        )
        for policy, splits in predictions.items():
            for split, tasks in splits.items():
                for stimulus,scores in tasks["stimulus_forecast_mse"].items():
                    stimuli.append(dict(seed=seed,policy=policy,split=split,stimulus=stimulus,
                                        valence_mse=scores[0],arousal_mse=scores[1]))
                for task,channels in tasks.items():
                    if task=="stimulus_forecast_mse":
                        continue
                    for channel, stats in channels.items():
                        meta = dict(seed=seed,policy=policy,split=split,task=task,channel=channel)
                        rows.append(compact(stats,meta))
                        group_rows.extend(dict(**meta,participant=person,mse=error) for person,error in
                            zip(config["splits"][split],stats["anonymous_group_mse"],strict=True))
                        for step, value in enumerate(stats.get("horizon_metrics", []),1):
                            horizons.append(compact(value,dict(**meta,seconds=step*.5)))
                        if "direction_strata" in stats:
                            directions.append(dict(**meta,strata=stats["direction_strata"]))
                        err = np.asarray(stats["anonymous_group_mse"])
                        comparisons = {name:group[split][task][channel]["anonymous_group_mse"] for name,group in refs.items()
                                       if task in group[split]}
                        for alternative, scores in predictions.items():
                            if lock["snapshots"][alternative]["epoch"] != lock["snapshots"][policy]["epoch"]:
                                comparisons[f"same_fit_{alternative}"] = scores[split][task][channel]["anonymous_group_mse"]
                        for tag,key in (("own_persistence","anonymous_group_hold_mse"),
                                        ("zero_change","anonymous_group_zero_mse")):
                            if key in stats:
                                comparisons[tag] = stats[key]
                        for name, ref in comparisons.items():
                            pairs[policy,split,task,channel,name].append(err-ref)
        for tag, splits in refs.items():
            if seed!=config["seeds"][0] and tag in baseline["inner"]:
                continue
            for split, tasks in splits.items():
                for task in TASKS:
                    for c in CHANNELS:
                        rows.append(compact(tasks[task][c],dict(seed=seed,policy=tag,split=split,task=task,channel=c)))
    comparison = [dict(policy=policy,split=split,task=task,channel=channel,comparator=name,**paired(values))
                  for (policy,split,task,channel,name),values in sorted(pairs.items())]
    for name,value in (("checkpoint_manifest.json",checkpoints),("selection_stability.json",audit),
                       ("paired_comparisons.json",comparison),("prediction_direction.json",directions),
                       ("source_provenance.json",dict(preparation=read(prepared/"provenance.json"),
                                                    current_run=str(run),previous_run=str(previous)))):
        write(out/name,value)
    for name,value in (("experiment_matrix.csv",schedules),("train_validation_curves.csv",curves),
                       ("participant_errors.csv",group_rows),("forecast_horizons.csv",horizons),
                       ("stimulus_errors.csv",stimuli),
                       ("recognition_metrics.csv",[r for r in rows if r["task"]=="recognition"]),
                       ("forecast_level_metrics.csv",[r for r in rows if r["task"]=="forecast"]),
                       ("motion_metrics.csv",[r for r in rows if r["task"] not in TASKS])):
        table(out/name,value)
    from matplotlib import pyplot as plt
    fig, grid = plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax, seed in zip(grid,config["seeds"],strict=True):
        for treatment, line in (("full_traversal","-"),("broad_update_blocks",":")):
            data = [r for r in curves if r["treatment"]==treatment and r["seed"]==seed]
            for split,color in (("fit","#3264a8"),("inner","#ba4630")):
                ax.plot([r["cumulative_updates"] for r in data],
                        [r[f"{split}_recognition"]+r[f"{split}_forecast"] for r in data],
                        color=color,linestyle=line,label=f"{split}, {treatment.replace('_',' ')}")
        ax.set(title=f"Seed {seed}",xlabel="Optimizer updates")
    grid[0].set_ylabel("Joint participant-macro MSE")
    grid[-1].legend(fontsize=6,loc="best")
    fig.tight_layout()
    fig.savefig(out/"learning_curves.svg")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","previous","prepared","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.run,args.previous,args.prepared,args.out)
