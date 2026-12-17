"""Derive CASE and OMG dataset figures without exporting recordings or text."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from tools.diagnostics.case_raw_representation import allowed_raw, OFFSET, SCALE
from training.case_guarded_waveform import support

DATA = Path("reports/thesis_visualization_v39")


def case(lib, hpc, restricted=False):
    prepared = hpc/"experiments/case_v2_causal_h0_h2_v1.AABz5zXs/prepared_v2"
    manifest = prepared/"provenance.json"
    supervision = prepared/"supervision.npz"
    meta = json.loads(manifest.read_text())
    for name in ("supervision","waveforms") if restricted else ("supervision",):
        path = prepared/(name+(".npz" if name=="supervision" else ".npy"))
        if lib.input_hash(path)!=meta[name+"_sha256"]:
            raise ValueError(f"CASE digest mismatch for {name}")
    with np.load(supervision,allow_pickle=False) as data:
        now,future,groups = (data[n] for n in ("now","future","groups"))
    assert set(groups)==set(range(1,26)) and len(now)==len(meta["keys"])==800
    assert np.array_equal(groups,[k[0] for k in meta["keys"]])
    split = [("Fit",groups>=11),("Inner",(groups>=6)&(groups<=10)),("Confirmation",groups<=5)]
    fig,ax = plt.subplots(2,2,figsize=(7.1,5.1))
    for j in range(2):
        for label,mask in split:
            ax[0,j].hist(now[mask,j],bins=np.linspace(-1,1,25),density=True,histtype="step",label=f"{label} ({mask.sum()})")
        ax[0,j].set(xlabel=("Valence","Arousal")[j]+" at cutoff",ylabel="Density")
    ax[0,0].legend(fontsize=8,frameon=False)
    ax[1,0].hexbin(now[:,0],now[:,1],gridsize=22,mincnt=1,cmap="Blues")
    ax[1,0].set(xlabel="Valence",ylabel="Arousal",title="Joint current VA")
    for j,channel in enumerate(("Valence","Arousal")):
        ax[1,1].plot(np.arange(1,21)/2,np.median(abs(future[:,:,j]-now[:,None,j]),axis=0),label=channel)
    ax[1,1].set(xlabel="Lead (s)",ylabel="Median absolute change",title="Observed movement")
    ax[1,1].legend(frameon=False)
    lib.save(fig,"case-distribution","Guarded CASE label coverage and movement","CASE-V2-GUARD","GCA-06","RQ2/RQ3","main",
        [manifest,supervision],"The 800 eligible keys represent 25 exposed participants and eight repeated stimuli. Density and movement weight eligible windows. VA uses raw joystick units divided by 26,225.")
    fig,ax = plt.subplots(1,2,figsize=(7.1,3.2))
    names = np.array([k[1] for k in meta["keys"]])
    stimuli = sorted(set(names))
    ax[0].boxplot([now[names==name,0] for name in stimuli],tick_labels=stimuli,showfliers=False)
    ax[0].tick_params(axis="x",rotation=65)
    ax[0].set(ylabel="Current normalized valence",title="Stimulus variation")
    for j,name in enumerate(("V","A")):
        ax[1].plot(range(1,26),[now[groups==g,j].std() for g in range(1,26)],".-",label=name)
    ax[1].set(xlabel="Participant index",ylabel="Within-participant SD",title="Label dispersion")
    ax[1].legend(frameon=False)
    lib.save(fig,"case-strata","Label variability across stimuli and participants","CASE-V2-GUARD","GCA-06","RQ2","appendix",
        [manifest,supervision],"Boxplots pool eligible valence keys within familiar stimulus identities. Each point in the right panel summarizes 32 keys from one participant.")
    case_dynamics(lib,now,future,[manifest,supervision])
    if not restricted:
        return
    raw = hpc/"thesis_source_archive/case/original_complete"
    raw_paths = [allowed_raw(raw,8,name) for name in ("physiological","annotations")]
    assert all(lib.input_hash(p)==meta["sources_sha256"][p.name] for p in raw_paths)
    daq,va = map(np.loadtxt,raw_paths)
    cutoff = (8,"scary-2",2255500)
    anchor = meta["keys"].index(list(cutoff))
    t = daq[:,0]*1000
    ticks = cutoff[2]+500*np.arange(-119,1)
    ix,valid = support(t,ticks,ticks[0]-500)
    assert valid.all()
    arr = (daq[ix,1:]*SCALE+OFFSET).astype(np.float32)
    wave = np.load(prepared/"waveforms.npy", mmap_mode="r")
    np.testing.assert_array_equal(arr,wave[anchor])
    fig,axes = plt.subplots(5,1,figsize=(7.1,5.8),sharex=True)
    view = (t>=cutoff[2]-6000)&(t<=cutoff[2])
    for ax,j,name in zip(axes[:4],(0,2,1,3),("ECG","EDA/GSR","BVP","Respiration"),strict=True):
        ax.plot((t[view]-cutoff[2])/1000,daq[view,j+1],lw=.8)
        ax.set_ylabel(name,rotation=0,ha="right")
    mask = (va[:,0]*1000>=cutoff[2]-6000)&(va[:,0]*1000<=cutoff[2]+10000)
    axes[-1].plot(va[mask,0]-cutoff[2]/1000,va[mask,1:]/26225,lw=1)
    axes[-1].legend(("Valence","Arousal"),loc="upper left",frameon=False,ncol=2)
    for ax in axes:
        ax.axvline(0,color=".35",ls="--")
    axes[-1].set(xlabel="Seconds relative to recognition cutoff",ylabel="VA")
    lib.save(fig,"case-raw","From CASE physiology to forecast targets","CASE-V2-GUARD","GCA-06 / GCA-13","RQ2/RQ3","research",
        [manifest,*raw_paths],"Authorized example. Four raw DAQ channels use recorded numeric units. Joystick VA uses normalized units. The final six seconds of a 60-second input appear at left. The 2 Hz forecast grid spans +0.5 to +10 seconds. Nominal alignment is verified against the executed extraction, with physical clock synchronization unresolved.",kind="Restricted example from raw data")
    fig,axes = plt.subplots(1,2,figsize=(7.1,3.2))
    x = (t[ix[-1]]-cutoff[2])/1000
    axes[0].plot(x,arr[-1,:,0],lw=1)
    axes[0].set(xlabel="Seconds from cutoff",ylabel="Calibrated ECG",title="Final 500 ms frame")
    center,sd = np.asarray(meta["scale"])
    axes[1].plot(x,(arr[-1,:,0]-center[0])/sd[0],lw=1)
    axes[1].set(xlabel="Seconds from cutoff",ylabel="Fit-standardized ECG",title="Same 500 waveform samples")
    lib.save(fig,"case-support","A guarded sampling frame and its fit-only scaling","CASE-V2-GUARD","GCA-06","RQ2","research",
        [manifest,prepared/"waveforms.npy",raw_paths[0]],"Authorized ECG example. The replayed calibrated 120-frame prefix exactly matches stored waveforms. The last frame uses a trailing 1 kHz grid with maximum source age 10 ms and frozen fit-only scaling.",kind="Restricted example from raw data")


def omg(lib,hpc):
    root = hpc/"thesis_omg_phase2/datasets"
    meta = root/"metadata/omg_canonical_metadata_with_transcripts.csv"
    cache = root/"omg_feature_cache_full_dev_v1/pilot_cache_manifest.csv"
    with meta.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["partition"] in ("train","validation")
                and r["valence"] and r["arousal"] and float(r["duration_seconds"])>0]
    with cache.open() as stream:
        cached = list(csv.DictReader(stream))
    groups = {}
    for r in rows:
        groups.setdefault(r["source_id"],[]).append(r)
    va = np.array([[float(r[k]) for k in ("valence","arousal")] for r in rows])
    fig,ax = plt.subplots(2,2,figsize=(7.1,5.2))
    ax[0,0].hist([float(r["duration_seconds"]) for r in rows],bins=np.geomspace(.04,100,30),color="#0072B2")
    ax[0,0].set(xscale="log",xlabel="Utterance duration (s)",ylabel="Utterances")
    ax[0,1].hist(list(map(len,groups.values())),bins=24,color="#009E73")
    ax[0,1].set(xlabel="Utterances per original source",ylabel="Sources")
    ax[1,0].hexbin(*va.T,gridsize=24,cmap="Blues",mincnt=1)
    ax[1,0].set(xlabel="Native valence",ylabel="Native arousal")
    partitions = ("train","validation")
    for j,part in enumerate(partitions):
        subset = [r for r in cached if r["partition"]==part and r["feature_dims_json"]]
        counts = [len({r["source_id"] for r in subset if json.loads(r["feature_dims_json"]).get(mod)})
                  for mod in ("audio","video","text")]
        ax[1,1].bar(np.arange(3)+j*.34,counts,.34,label=part)
    ax[1,1].set(xticks=np.arange(3)+.17,xticklabels=("Audio","Video","Text"),ylabel="Cached source IDs")
    ax[1,1].legend(frameon=False)
    lib.save(fig,"omg-distribution","OMG annotation and cached-source coverage","OMG native","OM-01 / OM-02","RQ2","main",
        [meta,cache],"Native distributions use finite train and validation utterance records before missing-media filtering. Cache counts summarize manifest entries with a declared feature dimension, irrespective of individual frame masks.")
    # Deterministic longest nonoverlapping same-sequence run with positive durations.
    sequences = {}
    for r in rows:
        sequences.setdefault((r["source_id"],r["sequence_id"]),[]).append(r)
    runs = []
    for key in sorted(sequences):
        run = []
        for r in sorted(sequences[key],key=lambda x:float(x["start_time"])):
            if run and abs(float(r["start_time"])-float(run[-1]["end_time"]))>.05:
                runs.append(run)
                run = []
            run.append(r)
        runs.append(run)
    selected = max(runs,key=len)
    start,end = [np.array([float(r[k]) for r in selected]) for k in ("start_time","end_time")]
    midpoint = (start+end)/2
    grid = np.linspace(midpoint[0],midpoint[-1],300)
    fig,axes = plt.subplots(2,1,figsize=(7.1,4.0),sharex=True)
    for ax,k in zip(axes,("valence","arousal"),strict=True):
        y = np.array([float(r[k]) for r in selected])
        for a,b,v in zip(start,end,y,strict=True):
            ax.hlines(v,a-start[0],b-start[0],color="black",lw=2)
        ax.scatter(midpoint-start[0],y,color="black",s=12,label="Native utterance label")
        ax.plot(grid-start[0],PchipInterpolator(midpoint,y)(grid),color="#D55E00",label="Midpoint PCHIP")
        released = np.r_[end,end[-1]+.5]
        ax.step(released-start[0],np.r_[y,y[-1]],where="post",color="#0072B2",ls="--",label="End-release hold")
        ax.set_ylabel(k.capitalize())
    axes[0].legend(frameon=False,ncol=3,fontsize=8)
    axes[1].set_xlabel("Seconds from example onset")
    lib.save(fig,"omg-reconstruction","One utterance sequence under three target representations","OMG native and reconstructed","OM-10","RQ3","appendix",
        [meta, "docs/research/OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md"],
        "Longest contiguous same-sequence run with 50 ms tolerance, ties by sorted source and sequence. The native labels are utterance ratings. End-release hold exposes each annotation at its endpoint. Midpoint PCHIP is a retrospective reconstruction and uses adjacent anchors.")


def render(lib,hpc,restricted=False):
    case(lib,hpc,restricted)
    omg(lib,hpc)
    omg_dynamics(lib)


def omg_dynamics(lib):
    path = Path("reports/omg_target_protocol_and_quantum_controls_v1/target_comparison.json")
    data = json.loads(path.read_text())
    valid = data["coverage"]["validation"]["before_intersection"]
    dynamics = data["dynamics"]["validation"]
    fig,axes = plt.subplots(1,3,figsize=(7.1,3.2))
    horizons = valid["by_horizon"]
    axes[0].plot([r["seconds"] for r in horizons],
                 [r["different_va_from_cutoff"]/valid["windows"] for r in horizons],"o-",ms=3)
    axes[0].set(xlabel="Lead (s)",ylabel="Fraction changed",title="Native VA movement")
    fractions = valid["valid_history_fraction_video_audio_text"]
    axes[1].bar(("Video","Audio","Text"),fractions,color=["#0072B2","#009E73","#D55E00"])
    axes[1].set(ylabel="Valid history fraction",ylim=(0,1.05),title="Feature masks")
    for j,key in enumerate(("native","pchip")):
        d = dynamics[key]
        axes[2].plot(np.arange(2)+j*.09,d["mean_abs_velocity_per_second"],"o",label=key)
    axes[2].set(xticks=(.04,1.04),xticklabels=("Valence","Arousal"),ylabel="Mean absolute VA / s",title="Matched dynamics")
    axes[2].legend(frameon=False,fontsize=8)
    lib.save(fig,"omg-support","OMG coverage, target movement and feature support",
             "Native OMG and matched reconstruction","OM-10","RQ2/RQ3","appendix",[path],
             "Left and middle use native held windows before intersection. Feature mask fractions count valid history slots. Right uses the archived matched validation target diagnostics for native and reconstructed labels.")


def case_dynamics(lib, now, future, sources):
    """Cross-key autocorrelation proxy and change-frequency sensitivity."""
    offsets=np.arange(1,21)/2
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.35))
    for j,c in enumerate(("Valence","Arousal")):
        color=("#0072B2","#D55E00")[j]
        corr=[np.corrcoef(now[:,j],future[:,k,j])[0,1] for k in range(20)]
        axes[0].plot(offsets,corr,"o-",ms=2.5,color=color,label=c)
        for threshold,ls in ((.05,"-"),(.10,"--")):
            fraction=(abs(future[:,:,j]-now[:,None,j])>=threshold).mean(0)
            axes[1].plot(offsets,fraction,ls,color=color,label=f"{c} ≥ {threshold:.2f}")
    axes[0].set(xlabel="Lead (s)",ylabel="Current–future Pearson r",ylim=(0,1.02))
    axes[1].set(xlabel="Lead (s)",ylabel="Fraction of eligible windows")
    for ax in axes:
        ax.legend(frameon=False,fontsize=8)
    lib.save(fig,"case-dynamics","How persistent are CASE emotion labels?","Guarded CASE","GCA-06","RQ3","appendix",sources,
        "Correlation is computed across eligible windows at each lead. Stable between-participant differences contribute to this pooled statistic. The right panel reports the fraction of windows exceeding two declared analytic thresholds in normalized VA units.")
