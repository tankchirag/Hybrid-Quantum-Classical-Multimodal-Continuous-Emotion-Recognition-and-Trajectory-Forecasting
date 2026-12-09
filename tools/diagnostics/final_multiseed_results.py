"""Publish public metrics and paired independent-group inference from private runs."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from tools.diagnostics.convergence_results import paired_interval
from tools.diagnostics.omg_expressive_information import csv_out, json_out, read_json, sha

CHANNELS=("valence","arousal")
LEVELS=("recognition","forecast")


def aggregate_group_effects(model, reference):
    """Average seed-specific paired contrasts inside each held group."""
    if len(model)!=len(reference):
        raise ValueError("Unpaired seeds")
    model,reference=np.asarray(model),np.asarray(reference)
    if model.ndim!=2 or model.shape!=reference.shape or not len(model):
        raise ValueError("Expected matched seed-by-group arrays")
    return paired_interval(model.mean(0),reference.mean(0))


def publish(private,out):
    inputs=read_json(private/"inputs.json")
    domain=inputs["domain"]
    protocol=inputs["protocol"]
    refs=read_json(private/"references.json")
    out.mkdir(exist_ok=False)
    json_out(out/"inputs.json",inputs)
    json_out(out/"references.json",refs)
    curves,selected,horizons,checkpoints,diagnostics=[],[],[],[],[]
    grouped={}
    method_scores=defaultdict(list)
    for seed in protocol["seeds"]:
        for method in protocol["methods"]:
            run=f"{domain}_{method}_direct_{seed}"
            directory=private/run
            selection=directory/"selection.json"
            chosen=read_json(selection) if selection.exists() else None
            if not directory.is_dir():
                continue
            meta={"method":method,"seed":seed}
            tables=[read_json(path) for path in sorted(directory.glob("epoch_*.json"))]
            if chosen:
                if sha(directory/"best.pt") != chosen["checkpoint_sha256"]:
                    raise ValueError(f"{run}: selected checkpoint digest mismatch")
                if len(tables)!=protocol[domain]["epochs"]+1 or chosen["epoch"]!=min(
                    tables[1:],key=lambda row:row["criterion"])["epoch"]:
                    raise ValueError(f"{run}: invalid epoch count or checkpoint selection")
                checkpoints.append({**meta,**chosen,"private_run_identity":run})
                method_scores[method].append(chosen["criterion"])
            for row in tables:
                e=row["epoch"]
                measures={"seconds":row["seconds"],"lr":row["lr"],"criterion":row["criterion"]}
                steps=row["steps"]
                if steps:
                    measures["mean_gradient_norm"]=float(np.mean([s["gradient_l2_preclip"] for s in steps]))
                    measures["mean_objective"]=float(np.mean([s["objective"] for s in steps]))
                diagnostics.append({**meta,"epoch":e,**measures,
                                    "component_gradients_and_updates":row["components_first_update"]})
                for split,tasks in row["evaluation"].items():
                    for task,channels in tasks.items():
                        for channel,stats in channels.items():
                            scalar={key:v for key,v in stats.items() if not isinstance(v,(dict,list))}
                            common={**meta,"epoch":e,"split":split,"task":task,"channel":channel}
                            curves.append({**common,**scalar})
                            if chosen and e==chosen["epoch"]:
                                selected.append({**common,**scalar})
                                if "hold" in stats:
                                    selected.append({**common,"task":"recognition_hold",**stats["hold"]})
                                if split=="held":
                                    grouped[method,seed,task,channel]=stats
                                horizons.extend({**common,"step":i,"seconds":i/2,**s}
                                    for i,s in enumerate(stats.get("horizon_metrics",[]),1))
    effects=[]
    for method in protocol["methods"]:
        for task in ("recognition","forecast","anchored_displacement","first_future_displacement","adjacent_change"):
            for channel in CHANNELS:
                model=[]
                bases=defaultdict(list)
                for seed in protocol["seeds"]:
                    scores=grouped.get((method,seed,task,channel))
                    if not scores:
                        continue
                    model.append(scores["anonymous_group_mse"])
                    for name in ("mean","ridge"):
                        bases[name].append(refs[name][task][channel]["anonymous_group_mse"])
                    if task=="forecast":
                        bases["recognition_hold"].append(scores["anonymous_group_hold_mse"])
                    if "anonymous_group_zero_mse" in scores:
                        bases["zero_change"].append(scores["anonymous_group_zero_mse"])
                    if method=="qsal":
                        for baseline in ("b1","b2","b3"):
                            match=grouped.get((baseline,seed,task,channel))
                            if match:
                                bases[baseline].append(match["anonymous_group_mse"])
                    for name,b in bases.items():
                        if len(b)==len(model):
                            effects.append({"method":method,"task":task,"channel":channel,
                                            "reference":name,"seed":seed,**paired_interval(model[-1],b[-1])})
                for name,b in bases.items():
                    if len(b)==len(model):
                        effects.append({"method":method,"task":task,"channel":channel,"reference":name,
                                        "seed":"mean","seed_count":len(model),**aggregate_group_effects(model,b)})
    for method in protocol["methods"]:
        terms=[(task,c) for task in LEVELS for c in CHANNELS]
        seed_scores={}
        for seed in protocol["seeds"]:
            cells=[grouped.get((method,seed,task,c)) for task,c in terms]
            if all(cell is not None for cell in cells):
                seed_scores[seed]=np.sum([cell["anonymous_group_mse"] for cell in cells],axis=0)
        if not seed_scores:
            continue
        for baseline in ("mean","ridge"):
            base=np.sum([refs[baseline][task][c]["anonymous_group_mse"] for task,c in terms],axis=0)
            for seed,values in seed_scores.items():
                effects.append({"method":method,"task":"joint_level","channel":"va",
                                "reference":baseline,"seed":seed,**paired_interval(values,base)})
            effects.append({"method":method,"task":"joint_level","channel":"va",
                            "reference":baseline,"seed":"mean","seed_count":len(seed_scores),
                            **aggregate_group_effects(list(seed_scores.values()),[base]*len(seed_scores))})
    csv_out(out/"learning_curves.csv",curves)
    csv_out(out/"selected_metrics.csv",selected)
    csv_out(out/"horizons.csv",horizons)
    csv_out(out/"paired_group_uncertainty.csv",effects)
    json_out(out/"checkpoint_manifest.json",checkpoints)
    json_out(out/"optimization.json",diagnostics)
    aggregate=[{"method":m,"runs":len(s),"joint_mse_mean":float(np.mean(s)),
                "joint_mse_seed_sd":float(np.std(s,ddof=1)) if len(s)>1 else None}
               for m,s in method_scores.items()]
    json_out(out/"aggregate.json",aggregate)
    csv_out(out/"aggregate.csv",aggregate)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    publish(args.private,args.out)


if __name__=="__main__":
    main()
