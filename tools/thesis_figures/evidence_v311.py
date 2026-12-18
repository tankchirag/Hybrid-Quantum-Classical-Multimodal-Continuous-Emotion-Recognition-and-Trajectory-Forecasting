"""Recover targeted V3.11 numerical evidence from immutable records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from tools.thesis_figures.library import Library, digest
from tools.thesis_figures.results import METHODS, COLORS, STYLES

R=Path("reports")
BASE="7f1fd2b5d24404c5ae918cd3ed45ea89c12f8e93"


def write_csv(path,columns,rows):
    with path.open("x") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def prior(path):
    assert digest(path)=="51ab0c60ff6952ed2b223e45ac5f3a5f79210018e3adae917e3a6dac19e5e3cc"
    manifest=json.loads(path.with_suffix(".manifest.json").read_text())
    with ZipFile(path) as z:
        assert len(z.namelist())==514 and z.testzip() is None
        for n,m in manifest["members"].items():
            assert hashlib.sha256(z.read(n)).hexdigest()==m["sha256"]


def case(lib, hpc):
    receipt=R/"guarded_case_video_v2/release_receipt.json"
    d=json.loads(receipt.read_text())
    source=hpc/"research/case_evaluation_v2.3Q4EXDM8/release"
    lock=R/"guarded_width_v1/reused_h0.json"
    locks={r["method"]:r for r in json.loads(lock.read_text()) if r["seed"]==42}
    assert set(locks)==set(METHODS)
    for r in locks.values():
        assert digest(Path(r["path"]))==r["checkpoint_sha256"]
    rows=[]
    for category in ("median_movement","strong_arousal","poor_mean_forecast"):
        c=next(r for r in d["clips"] if r["category"]==category)
        path=source/(category+".npz")
        assert digest(path)==d["sha256"][path.name]
        with np.load(path,allow_pickle=False) as reader:
            values=dict(reader)
        x=values["lead_ms"]/1000
        cutoff=c["key"][2]
        i=np.flatnonzero(values["cutoffs_ms"]==cutoff).item()
        np.testing.assert_array_equal(values["target_ms"],values["cutoffs_ms"][:,None]+np.r_[0,values["lead_ms"]])
        truth=values["truth"][i]
        fig,axes=plt.subplots(2,2,figsize=(7.1,5.2),sharex=True)
        for j,channel in enumerate(("Valence","Arousal")):
            axes[j,0].plot(np.r_[0,x],truth[:,j],"k.-",ms=3,label="Observed")
            axes[j,0].axvline(0,color=".35",lw=.8)
            for m in METHODS:
                rec=float(values[m+"_rec"][i,j])
                forecast=values[m+"_future"][i,:,j]
                error=abs(forecast-truth[1:,j])
                hold=abs(rec-truth[1:,j])
                axes[j,0].scatter(0,rec,color=COLORS[m],marker="o",s=18,zorder=4)
                axes[j,0].plot(x,forecast,STYLES[m],color=COLORS[m],label=m.upper())
                axes[j,0].plot(x,np.full(len(x),rec),":",color=COLORS[m],alpha=.45,lw=.8)
                axes[j,1].plot(x,error,STYLES[m],color=COLORS[m])
                axes[j,1].plot(x,hold,":",color=COLORS[m],alpha=.45,lw=.8)
                all_errors=np.sqrt(np.mean((values[m+"_future"][:,:,j]-values["truth"][:,1:,j])**2))
                np.testing.assert_allclose(all_errors,c["methods"][m]["metrics"][channel.lower()]["forecast"]["rmse"],atol=2e-7,rtol=0)
                for k,lead in enumerate(x):
                    rows.append((category,*c["key"],m,channel,lead,rec,float(truth[0,j]),float(error[k]),float(hold[k])))
            axes[j,0].set(ylabel=channel+" (normalized)",xlim=(-.2,10.2))
            axes[j,1].set(ylabel=channel+" absolute error")
        axes[0,0].set_title("Recognition at 0 and forecasts")
        axes[0,1].set_title("Per-lead error")
        axes[1,0].set_xlabel("Seconds from cutoff")
        axes[1,1].set_xlabel("Seconds from cutoff")
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=5,loc="outside lower center",frameon=False)
        lib.save(fig,"same-case-"+category.replace("_","-"),category.replace("_"," ").title()+" · retrospective CASE replay",
                 "Guarded CASE H0","GCA-13","RQ2/RQ3","main" if category=="median_movement" else "appendix",
                 [receipt,lock,path],
                 f"Prespecified {category.replace('_',' ')} selection. Participant {c['key'][0]}, {c['key'][1]}, acquisition cutoff {cutoff/1000:.3f} s. Current markers are at t=0. Each dotted line holds its own model's recognition estimate; corresponding dotted errors show that persistence baseline. Future annotations are retrospective evaluation targets. No single-cutoff CCC is computed.")
    write_csv(lib.out/"SAME_CASE_ERRORS.csv",["selection","participant","stimulus","cutoff_ms","method","channel","lead_s","recognition","current_truth","absolute_forecast_error","absolute_own_hold_error"],rows)


def case_operators(private,hpc):
    from tools.diagnostics.case_raw_representation import allowed_raw, OFFSET, SCALE
    from datasets.preprocessing.case_interpolator import CaseInterpolator
    from datasets.preprocessing.case_harmonizer import CaseHarmonizer
    from datasets.preprocessing.subject_normalizer import SubjectNormalizer
    import pandas as pd
    from training.case_guarded_waveform import support

    root=hpc/"thesis_source_archive/case/original_complete"
    prep=hpc/"experiments/case_v2_causal_h0_h2_v1.AABz5zXs/prepared_v2"
    source=prep/"provenance.json"
    meta=json.loads(source.read_text())
    cutoff=2255500
    key=[8,"scary-2",cutoff]
    paths=[allowed_raw(root,8,n) for n in ("physiological","annotations")]
    assert all(digest(p)==meta["sources_sha256"][p.name] for p in paths)
    daq,va=map(np.loadtxt,paths)
    t=daq[:,0]*1000
    grid=CaseHarmonizer().build_target_grid(CaseInterpolator().create_daq_grid()[-1])
    calibrated=daq[:,1:]*SCALE+OFFSET
    data=pd.DataFrame(np.column_stack((t,calibrated)))
    low=CaseInterpolator.interpolate_dataframe(data,grid)
    names=SubjectNormalizer().columns
    low.columns=["time_ms",*names]
    scalar=SubjectNormalizer().normalize(low)
    mean=low[names].mean().to_numpy()
    std=low[names].std().to_numpy()+SubjectNormalizer().epsilon
    tick=cutoff+500*np.arange(-12,1)
    sample_grid=np.arange(cutoff-499,cutoff+1,dtype=float)
    legacy=CaseInterpolator.interpolate_dataframe(data,sample_grid).iloc[:,1:].to_numpy()
    wave=prep/"waveforms.npy"
    assert digest(wave)==meta["waveforms_sha256"]
    stored=np.load(wave,mmap_mode="r")[meta["keys"].index(key)]
    indices,valid=support(t,cutoff+500*np.arange(-119,1),cutoff-60000)
    assert valid.all()
    np.testing.assert_array_equal((daq[indices,1:]*SCALE+OFFSET).astype(np.float32),stored)
    center,scale=np.array(meta["scale"])
    fig,axes=plt.subplots(4,1,figsize=(7.1,6.6),layout="constrained")
    raw=(t>=cutoff-6000)&(t<=cutoff)
    axes[0].plot((t[raw]-cutoff)/1000,daq[raw,1],lw=.8)
    axes[0].set(ylabel="ECG (V)",title="Real acquisition · final six observed seconds")
    ids=np.searchsorted(grid,tick)
    axes[1].plot((tick-cutoff)/1000,scalar.iloc[ids,1],"o-",ms=3)
    axes[1].set(ylabel="Subject z-score",title="Legacy V1 scalar operator")
    axes[2].plot((sample_grid-cutoff)/1000,(legacy[:,0]-mean[0])/std[0],label="Legacy V2 operator")
    axes[2].plot((sample_grid-cutoff)/1000,(stored[-1,:,0]-center[0])/scale[0],"--",label="Guarded V2 frame")
    axes[2].set(ylabel="Normalized ECG",title="Same last 500 ms grid · different normalization")
    axes[2].legend(frameon=False)
    mask=(va[:,0]*1000>=cutoff-6000)&(va[:,0]*1000<=cutoff+10000)
    axes[3].plot(va[mask,0]-cutoff/1000,va[mask,1]/26225,label="Valence")
    axes[3].plot(va[mask,0]-cutoff/1000,va[mask,2]/26225,label="Arousal")
    with np.load(prep/"supervision.npz",allow_pickle=False) as d:
        y=np.vstack((d["now"][meta["keys"].index(key)],d["future"][meta["keys"].index(key)]))
    axes[3].plot(np.arange(21)/2,y[:,0],".",color="#0072B2",ms=4)
    axes[3].plot(np.arange(21)/2,y[:,1],".",color="#D55E00",ms=4)
    axes[3].legend(frameon=False,ncol=2)
    axes[3].axvline(0,color=".3",ls="--")
    axes[3].set(xlabel="Seconds from acquisition cutoff",ylabel="Normalized VA",title="Recorded joystick and guarded model ticks")
    private.save(fig,"case-preprocessing-private","Three CASE preprocessing representations","CASE operator reenactment","GCA-06 / CAS-08","RQ3","research",
          [source,wave,*paths,"datasets/preprocessing/case_interpolator.py","datasets/preprocessing/case_harmonizer.py","datasets/preprocessing/subject_normalizer.py"],
          "Authorized participant 8 acquisition-clock example. Legacy scalars and waveforms are reenactments of the linear-resampling and full-record normalization operators. Historical serialized video-relative keys are not independently aligned to this acquisition cutoff. Guarded waveform matched the stored 120 frames exactly.",kind="Restricted example from raw data")


def omg_grid(lib,hpc):
    from scipy.interpolate import PchipInterpolator
    root=hpc/"thesis_omg_phase2/datasets"
    metadata=root/"metadata/omg_canonical_metadata_with_transcripts.csv"
    cache=root/"omg_feature_cache_full_dev_v1/pilot_cache_manifest.csv"
    with metadata.open() as stream:
        source={r["sample_id"]:r for r in csv.DictReader(stream)
                if r["partition"] in ("train","validation")}
    with cache.open() as stream:
        cache_rows=list(csv.DictReader(stream))
    candidates=[]
    for record in cache_rows:
        rows=[source[i] for i in record["utterance_sample_ids"].split(";") if i in source]
        rows=sorted((r for r in rows if r["valence"] and r["arousal"] and
                     float(r["end_time"])>float(r["start_time"])),key=lambda r:float(r["start_time"]))
        runs=[]
        current=[]
        for r in rows:
            if current and not 0<=float(r["start_time"])-float(current[-1]["end_time"])<=.5:
                runs.append(current)
                current=[]
            current.append(r)
        runs.append(current)
        for run in runs:
            if len(run)>=3:
                candidates.append((len(run),record,run))
    _,record,run=max(candidates,key=lambda x:(x[0],x[1]["source_id"],x[1]["sequence_id"]))
    # Keep a compact five-utterance portion from the deterministic maximal run.
    run=run[:5]
    start=np.array([float(r["start_time"]) for r in run])
    end=np.array([float(r["end_time"]) for r in run])
    centers=(start+end)/2
    tick=float(record["time_start"])+.5*np.arange(int(record["time_steps"]))
    tick=tick[(tick>start[0])&(tick<=end[-1])]
    owner=(tick[:,None]>start)&(tick[:,None]<=end)
    assert (owner.sum(1)<=1).all()
    fig,axes=plt.subplots(2,1,figsize=(7.1,4.7),sharex=True)
    for j,(ax,name) in enumerate(zip(axes,("valence","arousal"),strict=True)):
        y=np.array([float(r[name]) for r in run])
        native=owner.sum(1)==1
        ax.scatter(tick[native]-start[0],y[owner[native].argmax(1)],color="#0072B2",s=13,label="Native 2 Hz target")
        for a,b,v in zip(start,end,y,strict=True):
            ax.hlines(v,a-start[0],b-start[0],color="black",lw=1.3)
        pgrid=tick[(tick>=centers[0])&(tick<=centers[-1])]
        ax.plot(pgrid-start[0],PchipInterpolator(centers,y)(pgrid),"o-",color="#D55E00",ms=2,label="PCHIP at grid ticks")
        ax.step(np.r_[end,end[-1]+.5]-start[0],np.r_[y,y[-1]],where="post",ls="--",color="#009E73",label="End-release hold")
        for a in start:
            ax.axvline(a-start[0],color=".75",lw=.6)
        ax.set_ylabel(name.capitalize())
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    axes[1].set_xlabel("Seconds from example onset")
    lib.save(fig,"omg-native-grid","One cached OMG sequence on its actual 2 Hz clock",
        "OMG native / reconstructed target operators","OM-02 / OM-06","RQ3","appendix",
        [metadata,cache,"datasets/preprocessing/omg/trajectory_reconstruction.py"],
        "Longest contiguous nonoverlapping cached utterance run with gaps at most 0.5 s, first five utterances displayed. Blue points use unique native utterance ownership at the cached tick end. Orange represents midpoint PCHIP without extrapolation, green end-release hold. Absolute source identity and timestamp are omitted from the figure. This is a label-operator illustration on the cached clock, not a claim that the selected segment is a retained common training window.")


def quantitative(lib):
    path=R/"guarded_width_v1/capacity.json"
    capacities=json.loads(path.read_text())
    entries=[]
    for m in ("b1","b2","b3","4","6","8"):
        row=capacities[m]
        p=row["parameters"]
        entries.append((m,sum(p.values()),p["extractors"],p.get("tokenizer",0),p["fusion"],p["temporal_model"],
                        p["recognition_head"],p["forecasting_head"],sum(row["partial_macs"].values()),row["single_cpu_forward_seconds"]))
    write_csv(lib.out/"CAPACITY_TABLE.csv",["method_or_width","trainable_total","extractors","tokenizer","fusion","temporal","recognition","forecast","partial_macs","single_cpu_forward_s"],entries)
    path=R/"omg_target_protocol_and_quantum_controls_v1/neural_cpu/inner_source_cpu_neural.json"
    d=json.loads(path.read_text())
    rows=[]
    for protocol,arms in d["results"].items():
        for arm in arms:
            best=arm.get("best", {"epoch":None,"metrics":arm.get("metrics",{})})
            for task,values in best["metrics"].items():
                if not isinstance(values,list) or len(values)!=2:
                    continue
                for c,p in zip(("V","A"),values,strict=True):
                    rows.append((protocol,arm["objective"],best["epoch"],task,c,p.get("source_macro_mse"),p.get("mse"),p.get("ccc")))
    write_csv(lib.out/"OMG_MATCHED_NEURAL.csv",["protocol","objective","selected_epoch","task","channel","source_macro_mse","pooled_mse","pooled_ccc"],rows)


def runtime(lib):
    path=Path("docs/B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md")
    # Recover the exact reported matched-condition table from its Markdown source.
    row=next(l for l in path.read_text().splitlines() if l.startswith("| Forward median |"))
    values=[float(item.replace("**","").replace(",","").strip().split()[0])
            for item in row.strip("|").split("|")[1:]]
    fig,ax=plt.subplots(figsize=(6.1,3.3))
    for j,m in enumerate(("B3","QSAL")):
        before,after=values[j*2:j*2+2]
        ax.plot([before,after],[j,j],"o-",color=COLORS[m.lower()])
        ax.annotate(f"{before/after:.3f}×",(before,j),xytext=(0,12),textcoords="offset points",ha="right")
    ax.set(yticks=(0,1),yticklabels=("B3","QSAL"),xscale="log",xlabel="Forward median (ms, log scale)",ylim=(-.4,1.4))
    ax.scatter([],[],marker="o",color=".4",label="Before and after batching")
    ax.legend(frameon=False,loc="lower right")
    lib.save(fig,"runtime-batching","Measured batching-only forward time","Synthetic T=2 matched runtime","FND-03","RQ1","appendix",
        [path],"Jobs 7934 and 7937 use the same A100 MIG device, batch 8, 4Q depth three and original simulator. Three measured forward calls after one warm-up. Ratios apply to the bounded synthetic profile, not full training epochs.")


def circumplex(lib):
    fig,ax=plt.subplots(figsize=(5.5,4.7))
    ax.set_aspect("equal")
    theta=np.arange(0,360,45)*np.pi/180
    names=("Pleasure","Excitement","Arousal","Distress","Displeasure","Depression","Sleepiness","Relaxation")
    ax.add_patch(plt.Circle((0,0),.78,fill=False,color="#bed2e0",lw=2))
    ax.axhline(0,color=".5",lw=.8)
    ax.axvline(0,color=".5",lw=.8)
    for angle,name in zip(theta,names,strict=True):
        x,y=np.cos(angle),np.sin(angle)
        ax.scatter(.78*x,.78*y,color="#0072B2",s=18)
        ax.text(1.0*x,1.0*y,name,ha="center",va="center",fontsize=9)
    ax.set(xlim=(-1.36,1.36),ylim=(-1.24,1.24),xticks=[],yticks=[],xlabel="Valence · unpleasant to pleasant",ylabel="Arousal · low to high")
    for spine in ax.spines.values():spine.set_visible(False)
    lib.save(fig,"va-concept","Dimensional affect representation","Conceptual","FND-01","RQ2/RQ3","main",
        [R/"thesis_visualization_v311/LITERATURE_AND_PRETRAINED_MODEL_PROVENANCE.md"],
        "Original schematic motivated by Russell (1980), doi:10.1037/h0077714. Positions illustrate the theoretical ordering and are not CASE or OMG observations. The thesis predicts continuous two-dimensional VA.",kind="Conceptual illustration")


def tag(lib):
    for row in lib.records:
        row["evidence_baseline"]=BASE
        row["reproduction"]="python -m tools.thesis_figures.evidence_v311 --hpc HPC_ROOT --prior V310_ZIP --out NEW --private PRIVATE_NEW"
    lib.catalog()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("hpc","prior","out","private"):
        parser.add_argument("--"+n,type=Path,required=True)
    args=parser.parse_args()
    prior(args.prior)
    for p in (args.out,args.private):p.mkdir(mode=0o700)
    mpl.rcParams.update({"font.size":9,"figure.constrained_layout.use":True,"svg.fonttype":"none","svg.hashsalt":"v311","pdf.fonttype":42})
    lib,private=Library(args.out),Library(args.private)
    case(lib,args.hpc)
    case_operators(private,args.hpc)
    quantitative(lib)
    omg_grid(lib,args.hpc)
    runtime(lib)
    circumplex(lib)
    tag(lib)
    tag(private)


if __name__=="__main__":
    main()
