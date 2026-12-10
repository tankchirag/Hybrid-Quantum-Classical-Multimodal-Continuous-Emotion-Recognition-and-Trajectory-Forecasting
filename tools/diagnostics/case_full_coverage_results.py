"""Publish development-only coverage and matched CASE-V2 results."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil

import numpy as np

def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def finish(root, out):
    out.mkdir()
    prep = root/"prepared"
    prov = read(prep/"provenance.json")
    for name in ("participant_video_coverage.csv","causal_window_eligibility.csv","causal_checks.json"):
        shutil.copyfile(prep/name,out/name)
    with (prep/"participant_video_coverage.csv").open(newline="") as stream:
        audit = list(csv.DictReader(stream))
    counts = {split: {field:sum(int(r[field]) for r in audit if int(r["participant"]) in cohort)
        for field in ("candidate_ticks","historical","previous_candidate_grid","full","broad")}
        for split,cohort in prov["splits"].items()}
    write(out/"window_selection_comparison.json",dict(counts=counts,
        historical="Four evenly spaced eligible positions on five-second stepping, requiring 125 valid frames",
        broad="Five-second grid anchored at each first legal cutoff, plus prior anchors and last legal cutoff",
        full="Every legal 500 ms cutoff with 120 valid history frames and 21 available label ticks",
        historical_parity=prov["historical_parity"]))
    write(out/"reproduction_manifest.json",dict(preparation=prov,private_run=str(root)))
    index = read(prep/"index.json")
    memmaps = {}
    endpoints = []
    for person, _, _, name, tick, old, _ in index:
        if old and person in prov["splits"]["fit"]:
            if name not in memmaps:
                memmaps[name] = np.load(prep/name,mmap_mode="r")
            endpoints.append(memmaps[name][tick-119:tick+1,-1].copy())
    fit_endpoints = np.concatenate(endpoints).astype(np.float64)
    expected = np.stack((fit_endpoints.mean(0),np.maximum(fit_endpoints.std(0),1e-6)))
    error = float(np.max(np.abs(expected-np.array(prov["frozen_scale"]))))
    if error > 1e-10:
        raise ValueError(f"Stored historical scale does not match reconstructed fit-only scale: {error}")
    write(out/"normalization_parity.json",dict(max_abs_error=error,fit_windows=len(endpoints),
        input="indexed old fit endpoints",held_observations_used=0))

    metrics, group_records, summary, checkpoints, curve, comparisons, stimuli = [], [], [], [], [], [], []
    raw = {}
    runs = []
    for path in sorted(root.glob("*/run.json")):
        run = read(path)
        directory = path.parent
        label = directory.name
        runs.append(run)
        for name in ("historical","broad"):
            checkpoint = directory/f"{name}_checkpoint.json"
            if checkpoint.exists():
                entry = read(checkpoint)
                checkpoints.append(dict(run=label,condition=name,**entry))
            result = directory/f"{name}.json"
            if result.exists():
                raw[label,name] = read(result)
        info = read(directory/"exposure.json") if (directory/"exposure.json").exists() else {}
        for file in sorted((directory/"broad").glob("epoch_*.json")):
            epoch = read(file)
            curve.append(dict(run=label, method=run["method"],seed=run["seed"],epoch=epoch["epoch"],
                              updates=len(epoch["steps"]),seconds=epoch["seconds"],inner_joint=epoch["criterion"],
                              fit_joint=sum(epoch["evaluation"]["train"][task][ch]["mse"]
                                            for task in ("recognition","forecast") for ch in ("valence","arousal"))))
        summary.append(dict(run=label,method=run["method"],seed=run["seed"],epochs=run["epochs"],
                            distinct_windows=info.get("distinct_windows"),planned_updates=info.get("planned_optimizer_updates"),
                            status="completed" if (directory/"broad.json").exists() else "incomplete"))
    baseline_file = root/"baselines"/"baselines.json"
    if baseline_file.exists():
        data = read(baseline_file)
        for name in data["inner"]:
            raw["baseline",name] = {split:scores[name] for split,scores in data.items()}
        shutil.copyfile(root/"baselines"/"crossed_baselines.json",out/"crossed_baselines.json")
    horizons, direction = [], []
    for (run,arm), scores in raw.items():
        for split,result in scores.items():
            for task, channels in result.items():
                if task=="stimulus_forecast_mse":
                    stimuli.extend(dict(run=run,arm=arm,split=split,clip=clip,valence=vals[0],arousal=vals[1])
                                   for clip,vals in channels.items())
                    continue
                for channel, values in channels.items():
                    meta = dict(run=run,arm=arm,split=split,task=task,channel=channel)
                    for step, value in enumerate(values.get("horizon_metrics", []), 1):
                        horizons.append(dict(**meta,horizon_seconds=.5*step,**value))
                    if "direction_strata" in values:
                        direction.append(dict(**meta,direction=values["direction_strata"]))
                    metrics.append(dict(**meta,**{k:v for k,v in values.items() if not isinstance(v,(dict,list))}))
                    for person, mse in zip(prov["splits"][split],values["anonymous_group_mse"],strict=True):
                        group_records.append(dict(**meta,participant=person,mse=mse))
    tasks = {"recognition":"recognition_metrics.csv","forecast":"forecast_level_metrics.csv"}
    for task, name in tasks.items():
        subset = [row for row in metrics if row["task"]==task]
        if subset:
            write_csv(out/name,subset)
    for name, records in (("training_coverage_experiment_matrix.csv",summary),
                          ("training_validation_curves.csv",curve),
                          ("participant_generalization.csv",group_records),
                          ("stimulus_generalization.csv",stimuli),
                          ("forecast_change_metrics.csv",[r for r in metrics if r["task"] not in tasks]),
                          ("baseline_comparison.csv",[r for r in metrics if r["run"]=="baseline"])):
        if records:
            write_csv(out/name,records)
    if horizons:
        write_csv(out/"forecast_horizons.csv",horizons)
    write(out/"prediction_direction.json",direction)
    write(out/"selected_checkpoints.json",checkpoints)
    for label,arm in raw:
        if arm!="broad":
            continue
        model = raw[label,arm]
        refs = {tag:scores for (run,tag),scores in raw.items() if run=="baseline"
                or (run==label and tag=="historical")}
        refs["zero_change"] = refs["own_persistence"] = None
        for split, tasks_here in model.items():
            for task, channels in tasks_here.items():
                if task=="stimulus_forecast_mse":
                    continue
                for channel, p in channels.items():
                    error = np.asarray(p["anonymous_group_mse"])
                    for name, ref in refs.items():
                        if name=="zero_change":
                            other = p.get("anonymous_group_zero_mse")
                        elif name=="own_persistence":
                            other = p.get("anonymous_group_hold_mse")
                        else:
                            other = ref[split][task][channel]["anonymous_group_mse"]
                        if other is None:
                            continue
                        delta = error-other
                        draws = np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(1)
                        comparisons.append(dict(run=label,split=split,task=task,channel=channel,
                            comparator=name,mean=float(delta.mean()),participant_differences=delta.tolist(),
                            ci95=np.quantile(draws,(.025,.975)).tolist()))
    by_method = {run["run"]:run["method"] for run in summary}
    merged = defaultdict(list)
    for row in comparisons:
        key = (by_method[row["run"]],row["split"],row["task"],row["channel"],row["comparator"])
        merged[key].append(row["participant_differences"])
    combined = []
    for (method,split,task,channel,comparator), values in sorted(merged.items()):
        avg = np.mean(values,axis=0)
        draws = np.random.default_rng(42).choice(avg,(10000,len(avg))).mean(1)
        combined.append(dict(method=method,split=split,task=task,channel=channel,comparator=comparator,
            seed_count=len(values),mean=float(avg.mean()),ci95=np.quantile(draws,(.025,.975)).tolist(),
            participant_differences=avg.tolist(),seed_means=np.mean(values,axis=1).tolist()))
    write(out/"paired_uncertainty.json",dict(per_seed=comparisons,seed_average=combined))
    if curve:
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots()
        for label in sorted({r["run"] for r in curve}):
            entries = [r for r in curve if r["run"]==label]
            ax.plot([r["epoch"] for r in entries],[r["inner_joint"] for r in entries],label=f"{label} inner")
            ax.plot([r["epoch"] for r in entries],[r["fit_joint"] for r in entries],"--",label=f"{label} fit")
        ax.set(xlabel="Epoch",ylabel="Pooled joint MSE")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out/"validation_curves.svg")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    finish(args.root,args.out)
