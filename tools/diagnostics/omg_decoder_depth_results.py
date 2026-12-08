"""Publish paired held-source evidence from the verified four-trial experiment."""
import argparse
from pathlib import Path
import numpy as np

from tools.diagnostics.final_multiseed_results import aggregate_group_effects
from tools.diagnostics.omg_expressive_information import csv_out, json_out, read_json, sha

CHANNELS=("valence","arousal")
LEVELS=("recognition","forecast")
FIELD="group_macro_mse"


def total(stats,key=FIELD):
    return sum(stats[t][c][key] for t in LEVELS for c in CHANNELS)


def effect(a,b):
    return aggregate_group_effects([a],[b])


def publish(run,out):
    if read_json(run/"completion.json")!={"completed_arms":4}:
        raise ValueError("Incomplete matrix")
    provenance=read_json(run/"provenance.json")
    out.mkdir(exist_ok=True)
    records,curves,horizons,pairs,refs=[],[],[],[],{}
    for fold in (1,2):
        folder=run/f"fold_{fold}"
        identities=read_json(folder/"identities.json")
        references=read_json(folder/"references.json")
        refs[str(fold)]=references
        held={}
        for depth in (4,1):
            arm=folder/f"depth_{depth}"
            chosen=read_json(arm/"selection.json")
            epochs=[read_json(arm/f"epoch_{j:02d}.json") for j in range(13)]
            if sha(arm/"best.pt")!=chosen["checkpoint_sha256"] or min(
                    epochs[1:],key=lambda row:row["criterion"])["epoch"]!=chosen["epoch"]:
                raise ValueError("Checkpoint or epoch criterion mismatch")
            if not chosen["optimizer_registration"]["complete"]:
                raise ValueError("Incomplete optimizer")
            best=epochs[chosen["epoch"]]["evaluation"]
            held[depth]=best["held"]
            record={"fold":fold,"depth":depth,"identities":identities,"selection":chosen,
                    "epoch_sha256":{str(x["epoch"]):sha(arm/f"epoch_{x['epoch']:02d}.json") for x in epochs},
                    "initial_fit":total(epochs[0]["evaluation"]["train"]),
                    "initial_held":total(epochs[0]["evaluation"]["held"]),
                    "final_fit":total(epochs[-1]["evaluation"]["train"]),
                    "final_held":total(epochs[-1]["evaluation"]["held"]),
                    "selected_fit":total(best["train"]),"selected_held":total(best["held"]),
                    "seconds":sum(row["seconds"] for row in epochs),"selected_metrics":best}
            records.append(record)
            for row in epochs:
                for split,metrics in row["evaluation"].items():
                    for task,channels in metrics.items():
                        for channel,stats in channels.items():
                            base={"fold":fold,"depth":depth,"epoch":row["epoch"],"split":split,
                                  "task":task,"channel":channel}
                            curves.append({**base,"lr":row["lr"],"seconds":row["seconds"],
                                           **{k:v for k,v in stats.items() if not isinstance(v,(list,dict))}})
                            if row["epoch"]==chosen["epoch"]:
                                horizons.extend({**base,"step":i,"seconds_ahead":i/2,**h}
                                                for i,h in enumerate(stats.get("horizon_metrics",[]),1))
        terms=[(t,c) for t in LEVELS for c in CHANNELS]
        def joint_group(stats):
            return np.sum([stats[t][c]["anonymous_group_mse"] for t,c in terms],axis=0)
        pairs.append({"fold":fold,"contrast":"one_minus_four","task":"joint_level","channel":"va",
                      **effect(joint_group(held[1]),joint_group(held[4]))})
        for task,channels in held[1].items():
            for ch,new in channels.items():
                ref=held[4][task][ch]
                pairs.append({"fold":fold,"contrast":"one_minus_four","task":task,"channel":ch,
                              **effect(new["anonymous_group_mse"],ref["anonymous_group_mse"])})
                for depth,stats in ((4,ref),(1,new)):
                    comparators={"mean":references["mean"][task][ch]["anonymous_group_mse"],
                                 "ridge":references["ridge"][task][ch]["anonymous_group_mse"]}
                    for label,key in (("own_hold","anonymous_group_hold_mse"),
                                      ("zero","anonymous_group_zero_mse")):
                        if key in stats:
                            comparators[label]=stats[key]
                    for label,metric in comparators.items():
                        pairs.append({"fold":fold,"contrast":f"depth_{depth}_minus_{label}","task":task,
                                      "channel":ch,**effect(stats["anonymous_group_mse"],metric)})
    json_out(out/"trial_manifest.json",{"provenance":provenance,"trials":records})
    json_out(out/"references.json",refs)
    csv_out(out/"curves.csv",curves)
    csv_out(out/"horizons.csv",horizons)
    csv_out(out/"paired_uncertainty.csv",pairs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    publish(args.private,args.out)


if __name__=="__main__":
    main()
