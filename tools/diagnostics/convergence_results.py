"""Publish aggregate metrics from the private convergence run."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import csv_out, json_out, read_json, sha


def paired_interval(a,b):
    if len(a)!=len(b) or len(a)<2:
        raise ValueError("Require paired group scores")
    diff = np.asarray(a)-np.asarray(b)
    rng = np.random.default_rng(42)
    boot = diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(axis=1)
    return {"groups":len(diff),"mean_mse_delta":float(diff.mean()),
            "lower95":float(np.quantile(boot,.025)),"upper95":float(np.quantile(boot,.975)),
            "groups_favoring_model":int((diff<0).sum())}


def publish(pilot,smoke,out):
    out.mkdir(exist_ok=True)
    records,diagnostics,selected,comparisons,provenance,horizons = [],[],[],[],[],[]
    refs = {p.stem.split("_")[0]:read_json(p) for p in pilot.glob("*_references.json")}
    states = {}
    for line in (pilot/"progress.jsonl").read_text().splitlines():
        states.update(json.loads(line))
    selected_groups = {}
    for arm in sorted(p for p in pilot.iterdir() if p.is_dir()):
        domain,method,arm_id = arm.name.split("_",2)
        treatment,seed = arm_id.rsplit("_",1)
        meta = {"run":arm.name,"domain":domain,"method":method,"treatment":treatment,"seed":int(seed)}
        selection = read_json(arm/"selection.json") if (arm/"selection.json").exists() else None
        provenance.append({**meta,"selection":selection,"status":states.get(arm.name,"incomplete"),
                           "epoch_hashes":{p.name:sha(p) for p in sorted(arm.glob("epoch_*.json"))}})
        for file in sorted(arm.glob("epoch_*.json")):
            epoch = read_json(file)
            e = epoch["epoch"]
            winning = selection is not None and selection["epoch"]==e
            steps = epoch["steps"]
            norms = [s["gradient_l2_preclip"] for s in steps]
            diagnostics.append({**meta,"epoch":e,"lr":epoch["lr"],"next_lr":epoch["next_lr"],
                                "seconds":epoch["seconds"],"steps":len(steps),
                                "train_step_objective_mean":float(np.mean([s["objective"] for s in steps])) if steps else None,
                                "gradient_norm_mean":float(np.mean(norms)) if norms else None,
                                "gradient_norm_max":max(norms,default=None),
                                "clipped_step_fraction":float(np.mean(np.asarray(norms)>epoch["gradient_clip"])) if norms else None,
                                "first_step_task_gradient_cosine":steps[0]["shared_fusion_task_gradient_cosine"] if steps else None,
                                "components_first_update":epoch["components_first_update"],
                                "activations_first_update":epoch["activations_first_update"]})
            for split,tasks in epoch["evaluation"].items():
                for task,channels in tasks.items():
                    for channel,stats in channels.items():
                        supervised = ((task == "recognition" or treatment != "recognition")
                                      and (task != "recognition" or treatment != "forecast_only")
                                      and (task != "anchored_displacement" or treatment != "forecast_only"))
                        row = {**meta, "supervised_quantity":supervised,"epoch":e,"split":split,"task":task,"channel":channel,
                               "selected":winning,**{k:v for k,v in stats.items() if not isinstance(v,list)}}
                        records.append(row)
                        if winning:
                            selected.append(row)
                            horizons.extend({**meta,"split":split,"channel":channel,"step":i,
                                             "seconds":i/2,"mse":value}
                                            for i,value in enumerate(stats.get("horizon_mse",()),1))
                            if split=="held" and treatment!="small" and supervised:
                                selected_groups[arm.name,task,channel] = stats["anonymous_group_mse"]
                            if split=="held" and treatment!="small" and supervised and task in ("recognition","forecast","anchored_displacement","first_future_displacement"):
                                for ref in ("mean","ridge","ridge_hold"):
                                    base = refs[domain][ref][task][channel]
                                    comparisons.append({**meta,"task":task,"channel":channel,"reference":ref,
                                                        **paired_interval(stats["anonymous_group_mse"],base["anonymous_group_mse"])})
    for item in provenance:
        domain,run = item["domain"],item["run"]
        if item["treatment"] == "small":
            continue
        terms = [(task,channel) for task in ("recognition","forecast") for channel in ("valence","arousal")]
        cells = [selected_groups.get((run,task,channel)) for task,channel in terms]
        if all(cell is not None for cell in cells):
            scores = np.sum(cells,axis=0)
            for reference in ("mean","ridge","ridge_hold"):
                baseline = np.sum([refs[domain][reference][task][channel]["anonymous_group_mse"]
                                   for task,channel in terms],axis=0)
                comparisons.append({**{k:item[k] for k in ("run","domain","method","treatment","seed")},
                                    "task":"joint_level","channel":"va","reference":reference,
                                    **paired_interval(scores,baseline)})
            treatment = item["treatment"]
            if treatment != "direct":
                matched_run = f"{domain}_{item['method']}_direct_{item['seed']}"
                matched = [selected_groups.get((matched_run,task,channel)) for task,channel in terms]
                if all(cell is not None for cell in matched):
                    comparisons.append({**{k:item[k] for k in ("run","domain","method","treatment","seed")},
                                        "task":"joint_level","channel":"va","reference":"matched_direct",
                                        **paired_interval(scores,np.sum(matched,axis=0))})
    for (run,task,channel),scores in selected_groups.items():
        domain,method,arm = run.split("_",2)
        treatment,seed = arm.rsplit("_",1)
        if treatment == "direct":
            continue
        references = ["direct","delta"] if treatment == "residual" else ["direct"]
        for reference in references:
            matched = selected_groups.get((f"{domain}_{method}_{reference}_{seed}",task,channel))
            if matched is not None:
                comparisons.append({"run":run,"domain":domain,"method":method,"treatment":treatment,
                                    "seed":int(seed),"task":task,"channel":channel,"reference":f"matched_{reference}",
                                    **paired_interval(scores,matched)})
    csv_out(out/"learning_curves.csv",records)
    csv_out(out/"selected_metrics.csv",selected)
    csv_out(out/"selected_horizons.csv",horizons)
    csv_out(out/"paired_group_contrasts.csv",comparisons)
    json_out(out/"optimization_diagnostics.json",diagnostics)
    json_out(out/"pilot_provenance.json",provenance)
    json_out(out/"smoke_results.json",[read_json(p) for p in sorted(smoke.glob("*/smoke.json"))])
    json_out(out/"splits.json",{p.stem:read_json(p) for p in sorted(pilot.glob("*_manifest.json"))})
    json_out(out/"references.json",refs)
    errors = [{ "arm":p.name.removesuffix("_error.log"),"sha256":sha(p),
               "classification":states.get(p.name.removesuffix("_error.log"),"unknown")}
              for p in sorted(pilot.glob("*_error.log"))]
    json_out(out/"error_classification.json",errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot","smoke","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    publish(args.pilot,args.smoke,args.out)


if __name__ == "__main__":
    main()
