"""Empirical figures on separate, executed evaluation contracts."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

R = Path("reports")
METHODS = ("b1","b2","b3","qsal")
COLORS = dict(zip(METHODS,("#0072B2","#D55E00","#009E73","#A54D96"),strict=True))
STYLES = dict(zip(METHODS,("-","--","-.",":"),strict=True))


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def jread(path):
    return json.loads(path.read_text())


def horizon(lib):
    path = R/"guarded_width_v1/historical_seed_summary.csv"
    base = R/"case_v2_causal_h0_h2_v1/baselines.json"
    baseline = jread(base)["inner"]["eda_persistence"]
    rows = read(path)
    fig,axes = plt.subplots(2,2,figsize=(7.1,5.1),sharex=True)
    for i,channel in enumerate(("valence","arousal")):
        for j,metric in enumerate(("rmse","ccc")):
            ax = axes[j,i]
            for method in METHODS:
                selected = [r for r in rows if r["channel"]==channel and r["method"]==method and float(r["seconds"])>0]
                x = [float(r["seconds"]) for r in selected]
                assert x==list(np.arange(1,21)/2)
                ax.plot(x,[float(r["mean_seed_"+metric]) for r in selected],STYLES[method],color=COLORS[method],label=method.upper())
            ax.plot(x,[r[metric] for r in baseline["forecast"][channel]["horizon_metrics"]],color="#222222",label="EDA hold")
            ax.set(title=channel.capitalize() if j==0 else None,ylabel=metric.upper(),xlabel="Forecast lead (s)" if j==1 else None)
    axes[0,0].legend(frameon=False,fontsize=8,ncol=2)
    lib.save(fig,"case-leads","Forecast quality across all 20 lead times","Guarded CASE H0 inner","GCA-06 / GCA-10","RQ3","main",
        [path,base],"Each lead uses the same 160 inner keys. Neural curves average metrics over three selected seeds. EDA hold repeats fit-only EDA ridge current predictions. CCC describes concordance and can remain near zero while RMSE changes.")


def recognition(lib):
    paths = [R/"guarded_width_v1/historical_seed_summary.csv",R/"final_multiseed_comparison_v1/omg/selected_metrics.csv"]
    for i,path in enumerate(paths):
        rows = read(path)
        case = i==0
        fig,axes = plt.subplots(1,2,figsize=(7.1,3.2))
        points = []
        for ax,metric in zip(axes,("rmse","ccc"),strict=True):
            for j,method in enumerate(METHODS):
                for offset,channel,marker in [(-.12,"valence","o"),(.12,"arousal","s")]:
                    records = [r for r in rows if r["method"]==method and r["channel"]==channel and
                        (float(r["seconds"])==0 if case else r["task"]=="recognition" and r["split"]!="train")]
                    if case:
                        v = records[0]
                        point,lo,hi = [float(v[stat+"_seed_"+metric]) for stat in ("mean","min","max")]
                    else:
                        values = [float(r[metric]) for r in records]
                        point,lo,hi = np.mean(values),min(values),max(values)
                    ax.errorbar(j+offset,point,yerr=[[point-lo],[hi-point]],color=COLORS[method],fmt=marker,capsize=3,
                                label=channel.title() if j==0 else None)
                    points.append(point)
            ax.set(xticks=range(4),xticklabels=[m.upper() for m in METHODS],ylabel=metric.upper())
        axes[0].legend(frameon=False)
        lib.save(fig,"case-recognition" if case else "omg-recognition",("CASE" if case else "OMG")+" recognition across seeds",
            "Guarded CASE H0 inner" if case else "Native OMG held source", "GCA-10" if case else "OM-03","RQ2","appendix",[path],
            "Point is the mean of selected-seed scores. Whiskers show the observed minimum and maximum across seeds. The cohort is shared across those seeds. VA metrics stay in the source protocol's normalized units.")


def convergence(lib):
    case = R/"case_v2_causal_convergence_v1/train_validation_curves.csv"
    omg = R/"final_multiseed_comparison_v1/omg/learning_curves.csv"
    width = R/"guarded_width_history_v2/curves.csv"
    for path,id,protocol,exp in [(case,"case-training","Guarded B2 full traversal","GCA-08"),
                                 (omg,"omg-training","Native OMG multiseed","OM-03"),
                                 (width,"width-training","Guarded width and H2","GCA-11 / GCA-12")]:
        rows = read(path)
        fig,axes = plt.subplots(1,2,figsize=(7.1,3.3))
        if path==case:
            for ax,task in zip(axes,("recognition","forecast"),strict=True):
                for seed in sorted(set(r["seed"] for r in rows)):
                    run = [r for r in rows if r["seed"]==seed and r["treatment"]=="full_traversal"]
                    for split,ls in (("fit","-"),("inner","--")):
                        ax.plot([int(r["cumulative_updates"]) for r in run],
                                [float(r[split+"_"+task]) for r in run],ls,marker=".",alpha=.8,color=("#0072B2","#D55E00","#009E73")[int(seed)-42],
                                label=f"{seed} {split}")
                ax.set(title=task.capitalize(),xlabel="Optimizer updates",ylabel="Summed VA MSE")
        elif path==omg:
            for ax,task in zip(axes,("recognition","forecast"),strict=True):
                subset = [r for r in rows if r["task"]==task and r["channel"]=="valence" and r["seed"]=="42"]
                for method in METHODS:
                    for partition in sorted({r["split"] for r in subset}):
                        run = [r for r in subset if r["split"]==partition and r["method"]==method]
                        ax.plot([int(r["epoch"]) for r in run],[float(r["rmse"]) for r in run],
                                "-" if partition=="train" else "--",marker=".",color=COLORS[method],
                                label=f"{method.upper()} {partition}")
                ax.set(title=task.capitalize(),xlabel="Epoch",ylabel="Valence RMSE")
        else:
            for ax,arms in zip(axes,(("width4","width6","width8"),("h00","ridge4","neural4")),strict=True):
                for arm,color in zip(arms,("#0072B2","#D55E00","#009E73"),strict=True):
                    run = [r for r in rows if r["arm"]==arm and r["seed"]=="42"]
                    for split,ls in (("train","-"),("inner","--")):
                        ax.plot([int(r["epoch"]) for r in run],[float(r[split+"_joint"]) for r in run],
                                ls,marker=".",color=color,label=f"{arm} {split}")
                ax.set(xlabel="Epoch",ylabel="Joint MSE")
        for ax in axes if path==width else axes[:1]:
            ax.legend(frameon=False,fontsize=8,ncol=2)
        lib.save(fig,id,protocol+" training trajectories",protocol,exp,"RQ2/RQ3","appendix",[path],
            "Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.")


def contrast(ax,rows,labels,key,interval):
    for i,r in enumerate(rows):
        value = r[key]
        lo,hi = interval(r)
        ax.plot([lo,hi],[i,i],color="#0072B2")
        ax.scatter(value,i,color="#0072B2",s=28,zorder=3)
    ax.axvline(0,color=".35",ls="--")
    ax.set(yticks=range(len(rows)),yticklabels=labels)
    ax.invert_yaxis()


def persistence(lib):
    path = R/"case_v2_causal_convergence_v1/paired_comparisons.json"
    rows = [r for r in jread(path) if r["policy"]=="selected" and r["split"]=="confirmation"
            and r["task"]=="forecast" and r["comparator"] in ("own_persistence","eda_persistence","eda_direct")]
    fig,ax = plt.subplots(figsize=(7.1,3.45))
    contrast(ax,rows,[r["comparator"].replace("_"," ")+" · "+r["channel"] for r in rows],"average",lambda r:r["ci95"])
    ax.set_xlabel("B2 minus comparator · normalized forecast MSE")
    lib.save(fig,"case-persistence","Does B2 improve on causal references?","Guarded CASE previously inspected confirmation","GCA-08","RQ3","main",[path],
        "Paired 95% participant-bootstrap intervals from the archived selected-checkpoint comparison. Positive values indicate higher error than the comparator. Five previously inspected confirmation participants condition the result.")
    p = R/"case_v2_causal_convergence_v1/participant_errors.csv"
    rows = [r for r in read(p) if r["policy"]=="selected" and r["split"]=="confirmation" and r["task"]=="forecast"]
    fig,ax = plt.subplots(figsize=(6.1,3.3))
    for j,c in enumerate(("valence","arousal")):
        people = sorted({int(r["participant"]) for r in rows})
        for i,person in enumerate(people):
            values = [float(r["mse"]) for r in rows if int(r["participant"])==person and r["channel"]==c]
            ax.scatter(np.full(len(values),i+j*.18),values,marker=("o","s")[j],alpha=.85,label=c.title() if i==0 else None)
    ax.set(xticks=range(len(people)),xticklabels=people,xlabel="Confirmation participant",ylabel="Forecast MSE")
    ax.legend(frameon=False)
    lib.save(fig,"case-generalization","Forecast error varies across held participants","Guarded CASE confirmation","GCA-08","RQ3","appendix",[p],
        "Each marker is one participant and seed. Seeds reuse the same five participants. Errors are normalized and pooled across the leads within participant.")


def replay(lib,hpc):
    root = hpc/"research/case_evaluation_v2.3Q4EXDM8/release"
    receipt = R/"guarded_case_video_v2/release_receipt.json"
    hashes = jread(receipt)["sha256"]
    examples = ("median_movement","strong_valence","strong_arousal","poor_mean_forecast")
    files = [root/(example+".npz") for example in examples]
    fig,axes = plt.subplots(2,4,figsize=(7.1,4.8),sharex=True,sharey="row")
    fig_delta,delta = plt.subplots(1,2,figsize=(7.1,3.4),sharex=True,sharey=True)
    for i,(name,path) in enumerate(zip(examples,files,strict=True)):
        if lib.input_hash(path)!=hashes[path.name]:
            raise ValueError(f"GCA-13 replay hash mismatch for {name}")
        with np.load(path,allow_pickle=False) as streamed:
            d = dict(streamed)
        anchor = int(np.flatnonzero(d["cutoffs_ms"]==jread(receipt)["clips"][i]["key"][2])[0])
        x = np.r_[0,d["lead_ms"]/1000]
        np.testing.assert_array_equal(d["target_ms"],d["cutoffs_ms"][:,None]+np.r_[0,d["lead_ms"]])
        for j,c in enumerate(("Valence","Arousal")):
            ax = axes[j,i]
            actual = d["truth"][anchor,:,j]
            ax.plot(x,actual,"k.-",ms=2,label="Observed")
            ax.axvline(0,color=".7")
            for m in METHODS:
                rec = d[m+"_rec"][anchor,j]
                y = np.r_[rec,d[m+"_future"][anchor,:,j]]
                ax.plot(x,y,STYLES[m],color=COLORS[m],label=m.upper())
                if m=="b2":
                    ax.axhline(rec,color=".4",ls=":",lw=1,label="B2 hold")
                change = d["truth"][:,-1,j]-d["truth"][:,0,j]
                predicted = d[m+"_future"][:,-1,j]-d[m+"_rec"][:,j]
                delta[j].scatter(change,predicted,color=COLORS[m],alpha=.55,s=13,label=m.upper() if i==0 else None)
            ax.set(title=name.replace("_"," ").title() if j==0 else None,
                   ylabel=c if i==0 else None,xlabel="Lead (s)" if j==1 else None,xticks=(0,5,10))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc="outside lower center",frameon=False,fontsize=8.5)
    lib.save(fig,"case-trajectories","Forecasts at typical, high-motion and failure cutoffs","Guarded CASE H0 replay","GCA-13","RQ3","main",
        [receipt,*files],"All four forecasts share the stored cutoff and target timestamps. The gray line is B2 predicted-current persistence. Columns were selected by movement or error from exposed inner keys. Normalized VA axes are shared within channel.")
    for j,ax in enumerate(delta):
        limits=[min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])]
        ax.plot(limits,limits,color=".4",ls="--",lw=1)
        ax.axhline(0,color=".5",ls=":",lw=1)
        ax.set(xlabel="Observed +10 s change",ylabel="Predicted +10 s change",title=("Valence","Arousal")[j])
    delta[0].legend(frameon=False,fontsize=8)
    lib.save(fig_delta,"case-displacement","Predicted and observed ten-second emotion changes","Guarded CASE H0 replay","GCA-13","RQ3","appendix",
        [receipt,*files],"Each marker is a cutoff in one of four illustrative neighborhoods. Predicted change subtracts the same model's current prediction. Horizontal zero represents predicted-current persistence. Overlapping cutoffs from two participants are descriptive.")


def ablations(lib):
    path = R/"guarded_width_history_v2/paired.json"
    rows = jread(path)
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.9))
    for ax,subset in zip(axes,(rows[:3],rows[3:]),strict=True):
        contrast(ax,subset,[r["arm"]+" / "+r["base"] for r in subset],"mean",lambda r:(r["lo"],r["hi"]))
        ax.set_xlabel("Paired joint MSE difference")
    axes[0].set_title("Quantum width")
    axes[1].set_title("Predicted-history conditions")
    lib.save(fig,"controlled-contrasts","Width and history contrasts on the held development cohort","Guarded CASE","GCA-11 / GCA-12","RQ1/RQ2/RQ3","main",[path],
        "Paired 95% participant-bootstrap intervals condition on the five inner participants and the observed paired seeds. Width compares H0 QSAL. History compares B2 with cadence-matched teachers at 1:4 and a ridge-only ratio sweep. Negative favors the first arm.")
    path=R/"guarded_width_history_v2/aggregate.csv"
    rows=read(path)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),sharey=True)
    for ax,ch in zip(axes,("V","A"),strict=True):
        subset=[r for r in rows if r["channel"]==ch and not r["arm"].startswith("width")]
        arms=list(dict.fromkeys(r["arm"] for r in subset))
        for seed,offset,marker in (("42",-.09,"o"),("43",.09,"s")):
            ax.scatter(np.arange(len(arms))+offset,[float(next(r["displacement_skill"] for r in subset if r["arm"]==arm and r["seed"]==seed)) for arm in arms],marker=marker,label=seed)
        ax.axhline(0,color=".4",ls="--")
        ax.set(xticks=range(len(arms)),xticklabels=arms,title=("Valence" if ch=="V" else "Arousal"))
        ax.tick_params(axis="x",rotation=35)
    axes[0].set_ylabel("Displacement skill vs zero change")
    axes[0].legend(frameon=False,title="Seed")
    lib.save(fig,"h2-movement","History conditioning and emotion-change skill","Guarded CASE B2 H2","GCA-12","RQ3","appendix",[path],
        "Skill is one minus displacement MSE divided by zero-change MSE. Negative values favor zero change. Both seeds evaluate the same exposed inner group.")


def runtime(lib):
    cap,ledger = R/"guarded_width_v1/capacity.json", R/"guarded_width_history_v2/ledger.json"
    stats,arms = jread(cap),jread(ledger)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.5))
    order=(*METHODS[:3],"4","6","8")
    modules=("extractors","tokenizer","fusion","temporal_model","recognition_head","forecasting_head")
    bottom=np.zeros(len(order))
    for m in modules:
        values=np.array([stats[n]["parameters"].get(m,0)/1e6 for n in order])
        axes[0].bar(range(len(order)),values,bottom=bottom,label=m.replace("_"," "))
        bottom+=values
    axes[0].set(xticks=range(len(order)),xticklabels=[x.upper() if not x.isnumeric() else x+"Q" for x in order],ylabel="Trainable parameters (millions)")
    axes[0].legend(frameon=False,fontsize=8,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.10))
    seen=set()
    for r in arms:
        if not r["arm"].startswith("width"):
            continue
        width=int(r["arm"][-1])
        hw="A100 MIG" if "MIG" in r["gpu"] else "Full A100"
        axes[1].scatter(r["epoch_seconds"],r["selected"],marker="o" if hw=="A100 MIG" else "s",color="#0072B2",
                        label=hw if hw not in seen else None)
        axes[1].annotate(str(width)+"Q",(r["epoch_seconds"],r["selected"]),xytext=(2,4),textcoords="offset points",fontsize=8)
        seen.add(hw)
    axes[1].margins(x=.12,y=.13)
    axes[1].set(xlabel="Three-epoch wall time (s)",ylabel="Selected inner joint MSE")
    axes[1].legend(frameon=False,fontsize=8)
    lib.save(fig,"runtime-capacity","Model capacity and measured width trade-offs","Guarded CASE","GCA-10 / GCA-11","RQ1","appendix",[cap,ledger],
        "Parameter blocks use executed module counts. Time includes training and scoring. Full and MIG A100 allocations have distinct symbols. Scatter points are individual completed width runs, without a hardware-normalized speedup estimate.")


def render(lib,hpc):
    horizon(lib)
    recognition(lib)
    convergence(lib)
    persistence(lib)
    replay(lib,hpc)
    ablations(lib)
    runtime(lib)
    omg_target_metrics(lib)
    width_details(lib)


def omg_target_metrics(lib):
    path=R/"omg_target_protocol_and_quantum_controls_v1/pooled.csv"
    rows=read(path)
    methods=("train_mean","source_cv_ridge","temporal_ridge_recognition_hold")
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.1))
    for j,c in enumerate(("valence","arousal")):
        for i,task in enumerate(("forecast","adjacent_change")):
            ax=axes[i,j]
            for k,protocol in enumerate(("N_native","P_midpoint_pchip")):
                indexes,values=[],[]
                for index,m in enumerate(methods):
                    rr=[r for r in rows if (r["protocol"],r["channel"],r["task"],r["method"])==(protocol,c,task,m)]
                    if rr:
                        indexes.append(index+k*.16)
                        values.append(float(rr[0]["rmse"]))
                ax.scatter(values,indexes,marker=("o","s")[k],label=("Native","PCHIP")[k])
            ax.set(yticks=np.arange(3)+.08,yticklabels=("Fit mean","Source CV ridge","Recognition hold"),xlabel="RMSE",
                   title=c.capitalize()+" · "+task.replace("_"," "))
    axes[0,0].legend(frameon=False)
    lib.save(fig,"omg-target-error","Forecast error depends on target construction",
        "Matched OMG native and reconstructed supervision","OM-10","RQ3","appendix",[path],
        "Points use the published held-key pooled RMSE. The two target constructions have different smoothness and label support. A lower score on reconstructed labels does not measure improved recovery of native within-utterance affect.")


def width_details(lib):
    path = R/"guarded_width_history_v2/aggregate.csv"
    rows = read(path)
    fig,axes = plt.subplots(2,2,figsize=(7.1,4.9),sharex=True)
    for i,task in enumerate(("rec","future")):
        for j,metric in enumerate(("rmse","ccc")):
            ax = axes[i,j]
            for k,ch in enumerate(("V","A")):
                for n,width in enumerate((4,6,8)):
                    vals = [float(r[task+"_"+metric]) for r in rows if r["channel"]==ch and r["arm"]==f"width{width}"]
                    offset = (-.11,.11)[k]
                    color = ("#0072B2","#D55E00")[k]
                    ax.scatter([n+offset]*len(vals),vals,alpha=.72,color=color,marker=("o","s")[k],
                               label=("Valence","Arousal")[k] if n==0 else None)
                    ax.scatter(n+offset,np.mean(vals),marker="_",s=85,color="black")
            ax.set(xticks=range(3),xticklabels=("4Q","6Q","8Q"),ylabel=metric.upper(),
                   title=("Recognition" if i==0 else "Forecast")+" · "+metric.upper())
    axes[0,0].legend(frameon=False,fontsize=8,ncol=2)
    lib.save(fig,"width-performance","Qubit width and recognition or forecast performance","Guarded CASE H0 QSAL","GCA-11","RQ1/RQ2/RQ3","appendix",
        [path],"Points show selected checkpoints from three paired seeds sharing the same exposed inner participants. Black marks give seed means. Forecast metrics pool the 20 leads.")
    cap,ledger = R/"guarded_width_v1/capacity.json", R/"guarded_width_history_v2/ledger.json"
    d = jread(cap)
    runs = [r for r in jread(ledger) if r["arm"].startswith("width")]
    fig,axes = plt.subplots(1,3,figsize=(7.1,3.2))
    names=("b1","b2","b3","4","6","8")
    for j,key in enumerate(("Conv1d","Linear")):
        values=np.array([d[n]["partial_macs"][key]/1e9 for n in names])
        bottom=None if j==0 else [d[n]["partial_macs"]["Conv1d"]/1e9 for n in names]
        axes[0].bar(range(6),values,bottom=bottom,label=key)
    axes[0].set(xticks=range(6),xticklabels=("B1","B2","B3","4Q","6Q","8Q"),ylabel="Partial GMAC / window")
    axes[0].legend(frameon=False,fontsize=8)
    seen=set()
    for r in runs:
        n=int(r["arm"][-1])
        hw="MIG" if "MIG" in r["gpu"] else "Full"
        axes[1].scatter(n,r["peak_bytes"]/1e9,color="#0072B2",marker="o" if hw=="MIG" else "s",
                        label=hw if hw not in seen else None)
        seen.add(hw)
    axes[1].set(xticks=(4,6,8),xlabel="Qubits",ylabel="Peak allocated GPU GB")
    axes[1].legend(frameon=False,fontsize=8)
    q=np.array([4,6,8])
    axes[2].plot(q,2**q,"o-",color="#009E73")
    axes[2].set(yscale="log",xticks=q,xlabel="Qubits",ylabel="Complex amplitudes / instance")
    lib.save(fig,"compute-accounting","Classical MAC subtotal, measured peak memory and quantum state size",
        "Guarded CASE compute evidence","GCA-10 / GCA-11","RQ1","appendix",[cap,ledger,"quantum/unified_pqc.py"],
        "MACs count only executed linear and Conv1d operations from a single 120-frame synthetic-input audit. GPU allocation is measured during real training and differs across hardware. Quantum state size is the analytic base count, excluding batching, intermediates and gradients.")
