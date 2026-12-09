"""Publish paired subject-level effects and checkpoint provenance."""
import argparse
from pathlib import Path


from tools.diagnostics.final_multiseed_results import aggregate_group_effects
from tools.diagnostics.omg_expressive_information import csv_out, json_out, read_json, sha
from training.convergence_pilot import joint

CHANNELS=("valence","arousal")
TASKS=("recognition","forecast","anchored_displacement","first_future_displacement","adjacent_change")


def publish(run,out):
    if read_json(run/"completion.json")!={"arms":4}:
        raise ValueError("Incomplete guarded CASE comparison")
    provenance=read_json(run/"provenance.json")
    out.mkdir(exist_ok=False)
    json_out(out/"provenance.json",provenance)
    refs=read_json(run/"references.json")
    json_out(out/"references.json",refs)
    evaluations={}
    selected=[]
    curves=[]
    horizons=[]
    for seed in provenance["recipe"]["seeds"]:
        for arm in ("endpoint","waveform"):
            directory=run/f"{arm}_{seed}"
            choice=read_json(directory/"selection.json")
            data=[read_json(directory/f"epoch_{i:02d}.json") for i in range(4)]
            best=min(data[1:],key=lambda row:row["criterion"])
            if (best["epoch"]!=choice["epoch"] or sha(directory/"best.pt")!=choice["checkpoint_sha256"]
                    or not choice["optimizer_registration"]["complete"]):
                raise ValueError("Checkpoint or optimizer provenance changed")
            evaluations[arm,seed]=best["evaluation"]["held"]
            selected.append({"arm":arm,"seed":seed,**choice,"seconds":sum(row["seconds"] for row in data),
                "fit_initial":joint(data[0]["evaluation"]["train"],"mse"),
                "fit_final":joint(data[-1]["evaluation"]["train"],"mse"),
                "held_initial":data[0]["criterion"],"held_final":data[-1]["criterion"],
                "epoch_sha256":[sha(directory/f"epoch_{i:02d}.json") for i in range(4)],
                "metrics":best["evaluation"]})
            for row in data:
                for split,tasks in row["evaluation"].items():
                    for task,channels in tasks.items():
                        for channel,stats in channels.items():
                            base={"arm":arm,"seed":seed,"epoch":row["epoch"],"split":split,
                                  "task":task,"channel":channel}
                            curves.append({**base,"lr":row["lr"],
                                           **{k:v for k,v in stats.items() if not isinstance(v,(dict,list))}})
                            if row["epoch"]==choice["epoch"]:
                                horizons.extend({**base,"step":i,"seconds_ahead":i/2,**v}
                                                for i,v in enumerate(stats.get("horizon_metrics",[]),1))
    pairs=[]
    for task in TASKS:
        for ch in CHANNELS:
            def data(arm):
                return [evaluations[arm,seed][task][ch] for seed in provenance["recipe"]["seeds"]]
            a,b=data("waveform"),data("endpoint")
            def add(name,x,y):
                pairs.append({"task":task,"channel":ch,"contrast":name,**aggregate_group_effects(x,y)})
            add("waveform_minus_endpoint",[s["anonymous_group_mse"] for s in a],[s["anonymous_group_mse"] for s in b])
            for name,stats in (("waveform",a),("endpoint",b)):
                pred=[s["anonymous_group_mse"] for s in stats]
                add(f"{name}_minus_ridge",pred,[refs["ridge"][task][ch]["anonymous_group_mse"]]*len(stats))
                for label,key in (("own_hold","anonymous_group_hold_mse"),("zero","anonymous_group_zero_mse")):
                    if key in stats[0]:
                        add(f"{name}_minus_{label}",pred,[s[key] for s in stats])
    json_out(out/"checkpoints_and_selected_metrics.json",selected)
    csv_out(out/"curves.csv",curves)
    csv_out(out/"horizons.csv",horizons)
    csv_out(out/"paired_subject_intervals.csv",pairs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    publish(args.private,args.out)


if __name__=="__main__":
    main()
