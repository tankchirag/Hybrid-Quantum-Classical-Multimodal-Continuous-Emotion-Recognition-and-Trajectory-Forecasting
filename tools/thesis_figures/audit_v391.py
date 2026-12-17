"""Audit V3.9 evidence and render only the V3.9.1 additions."""
import argparse
from collections import defaultdict
import csv
import json
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from tools.thesis_figures.library import Library, digest
from tools.thesis_figures.results import COLORS, METHODS, read
from tools.thesis_figures.validate import verify

R = Path("reports")
V39 = R / "thesis_visualization_v39"
WIDTH = R / "guarded_width_history_v2"
H0 = R / "case_v2_causal_h0_h2_v1"


def verify_previous(archive):
    expected = "e22a1eb714410e6a18cef61460397d9e73d4696b844c3008ff0302a7ea3b3b03"
    assert digest(archive) == expected
    assert verify(V39) == (30, 89)
    with ZipFile(archive) as z:
        assert len(z.namelist()) == 484 and z.testzip() is None
    catalog = json.loads((V39 / "FIGURE_PROVENANCE.json").read_text())
    for record in catalog:
        for name, expected in record["inputs"].items():
            if digest(Path(name)) == expected:
                continue
            if Path(name).is_absolute():
                raise ValueError(f"V3.9 input digest changed: {name}")
            frozen = subprocess.check_output(["git","show",f"{record['source_revision']}:{name}"])
            if hashlib.sha256(frozen).hexdigest() != expected:
                raise ValueError(f"V3.9 input digest changed: {name}")
    return catalog


def training(lib):
    path = WIDTH / "curves.csv"
    ledger = WIDTH / "ledger.json"
    runs = defaultdict(list)
    for row in read(path):
        runs[row["arm"], int(row["seed"])].append(row)
    summaries = []
    for lock in json.loads(ledger.read_text()):
        arm, seed = lock["arm"], lock["seed"]
        rows = sorted(runs[arm, seed], key=lambda r: int(r["epoch"]))
        assert [int(r["epoch"]) for r in rows] == list(range(4))
        best = min(rows[1:], key=lambda r: float(r["inner_joint"]))
        assert int(best["epoch"]) == lock["epoch"] and lock["updates"] == 180
        assert float(best["inner_joint"]) == lock["selected"]
        assert float(rows[-1]["inner_joint"]) == lock["final"]
        assert float(rows[-1]["train_joint"]) == lock["train_final"]
        summaries.append([arm, seed, lock["epoch"], rows[0]["train_joint"], lock["train_final"],
                          rows[0]["inner_joint"], lock["selected"], lock["final"]])
    fields = ["Arm","Seed","Selected epoch","Fit epoch 0","Fit final","Inner epoch 0","Inner selected","Inner final"]
    with (lib.out/"TRAINING_SELECTION_AUDIT.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(summaries)
    heading = ["# Training and validation evidence", "",
               "GCA-11 and GCA-12 record epochs 0–3 with 60 updates per trained epoch. Selection minimizes inner joint MSE among trained epochs. Values below are exact source representations.", "",
               "| "+" | ".join(fields)+" |", "|"+"---|"*len(fields)]
    heading.extend("| "+" | ".join(map(str,row))+" |" for row in summaries)
    fit = sum(float(r[4]) < float(r[3]) for r in summaries)
    gain = sum(float(r[6]) < float(r[5]) for r in summaries)
    rebound = sum(float(r[7]) > float(r[6]) for r in summaries)
    heading += ["", f"Final fit MSE decreased in {fit}/{len(summaries)} runs. Selected inner MSE improved against initialization in {gain}/{len(summaries)}. Final inner MSE exceeded the selected minimum in {rebound}/{len(summaries)}. Three epochs characterize short-exposure behavior. Convergence and independent generalization remain unresolved.", "",
                "GCA-08 plots B2 only and separates recognition and forecast MSE. OM-03 plots seed-42 component RMSE for the four families. The new GCA-06 figure supplies all four guarded H0 families, three seeds and selected checkpoint markers. Within-panel comparisons use a single objective.", ""]
    (lib.out/"TRAINING_VALIDATION_EVIDENCE_SUMMARY.md").write_text("\n".join(heading))
    rows = read(H0/"training_curves.csv")
    locks = {(r["method"], int(r["seed"])):r for r in json.loads((H0/"checkpoint_manifest.json").read_text())
             if r["condition"]=="h0"}
    fig,axes = plt.subplots(2,2,figsize=(7.1,5.6),sharex=True)
    for ax,method in zip(axes.flat,METHODS,strict=True):
        for seed,marker in zip((42,43,44),("o","s","^"),strict=True):
            group=sorted((r for r in rows if r["method"]==method and r["condition"]=="h0" and int(r["seed"])==seed),
                         key=lambda r:int(r["epoch"]))
            assert [int(r["epoch"]) for r in group] == list(range(len(group)))
            epochs=[int(r["epoch"]) for r in group]
            inner=[float(r["inner_joint_mse"]) for r in group]
            fit_curve=[float(r["fit_joint_mse"]) for r in group]
            chosen=min(epochs[1:],key=inner.__getitem__)
            assert chosen==locks[method,seed]["epoch"]
            ax.plot(epochs,fit_curve,color=COLORS[method],alpha=.55)
            ax.plot(epochs,inner,"--",marker=marker,ms=3,color=COLORS[method],alpha=.65,label=str(seed))
            ax.scatter(chosen,inner[chosen],marker=marker,facecolors="white",edgecolors="black",s=35,zorder=4)
        ax.set(title=method.upper(),ylabel="Joint MSE",xlabel="Epoch")
    axes[0,0].legend(title="Inner seed",frameon=False,ncol=3,fontsize=8)
    lib.save(fig,"case-four-training","Guarded CASE training and checkpoint selection","Guarded CASE H0","GCA-06","RQ2/RQ3","appendix",
        [H0/"training_curves.csv",H0/"checkpoint_manifest.json"],
        "Solid lines show fit joint MSE. Dashed lines show inner joint MSE. Open markers identify the selected checkpoint for each seed. The same 160 inner windows contribute to all seeds.")


def tag_records(lib):
    for record in lib.records:
        record["evidence_baseline"] = "7f9c0897f8897fdb2b50b936b8c8a6d771a06714"
        record["reproduction"] = ("python -m tools.thesis_figures.audit_v391 --hpc HPC_ROOT "
                                  "--prior V39_ZIP --out NEW --private AUTHORIZED_NEW")


def case(lib,private,hpc):
    from tools.diagnostics.case_raw_representation import allowed_raw, OFFSET, SCALE
    from training.case_guarded_waveform import support

    prepared=hpc/"experiments/case_v2_causal_h0_h2_v1.AABz5zXs/prepared_v2"
    source=prepared/"provenance.json"
    meta=json.loads(source.read_text())
    wave_path=prepared/"waveforms.npy"
    assert digest(wave_path)==meta["waveforms_sha256"]
    wave=np.load(wave_path,mmap_mode="r")
    anchor=(8,"scary-2",2255500)
    index=meta["keys"].index(list(anchor))
    paths=[allowed_raw(hpc/"thesis_source_archive/case/original_complete",8,s) for s in ("physiological","annotations")]
    assert all(digest(p)==meta["sources_sha256"][p.name] for p in paths)
    daq,va=map(np.loadtxt,paths)
    cutoff=anchor[2]
    ticks=cutoff+500*np.arange(-119,1)
    t=daq[:,0]*1000
    ix,valid=support(t,ticks,ticks[0]-500)
    assert valid.all() and t[ix].max()<=cutoff
    np.testing.assert_array_equal((daq[ix,1:]*SCALE+OFFSET).astype(np.float32),wave[index])
    annotations=np.searchsorted(va[:,0]*1000,cutoff+500*np.arange(21),side="right")-1
    assert np.all((cutoff+500*np.arange(21)-va[annotations,0]*1000)<=250)
    targets=(va[annotations,1:]/26225).astype(np.float32)
    with np.load(prepared/"supervision.npz",allow_pickle=False) as stored:
        np.testing.assert_array_equal(targets,np.vstack([stored["now"][index],stored["future"][index]]))
    fig,axes=plt.subplots(7,1,figsize=(7.1,7.1),sharex=True)
    view=(t>=cutoff-6000)&(t<=cutoff)
    for ax,j,name in zip(axes[:5],(0,2,1,3,4),("ECG","EDA/GSR","BVP","Respiration","Skin temp."),strict=True):
        ax.plot((t[view]-cutoff)/1000,daq[view,j+1],lw=.75)
        ax.set_ylabel(name+"\n(V)")
    label=(va[:,0]*1000>=cutoff-6000)&(va[:,0]*1000<=cutoff+10000)
    for j,ax in enumerate(axes[-2:]):
        ax.plot(va[label,0]-cutoff/1000,va[label,j+1]/26225,color="#333333",lw=.8)
        ax.scatter(np.arange(21)/2,targets[:,j],marker=".",s=9,color="#0072B2")
        ax.set_ylabel(("Valence","Arousal")[j]+"\n(normalized)")
    for ax in axes:
        ax.axvline(0,color="#D55E00",ls="--",lw=.8)
    axes[-1].set_xlabel("Acquisition time relative to cutoff (s)")
    private.save(fig,"case-raw-units","Measured CASE physiology and joystick affect",
        "Guarded CASE","GCA-06 / GCA-13","RQ2/RQ3","research",[source,wave_path,*paths],
        "DAQ readings are sensor volts. Gray traces are raw joystick annotations in normalized units. Blue marks are the archived current and future targets. The dashed line marks the decision cutoff. Recording-clock alignment is distinct from independently verified stimulus playback.",kind="Restricted example from raw data")
    tag_records(private)
    private.catalog()

    names=("ECG","BVP","EDA","Resp.","Skin temp.","EMG zyg.","EMG corr.","EMG trap.")
    # Equal weight per archived window. No individual trajectory or waveform is exported.
    variation=np.std(wave[:,-1],axis=1)
    q=np.quantile(variation,[.25,.5,.75],axis=0)
    scale=np.array(meta["scale"])[1]
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8))
    axes[0].errorbar(q[1]/scale,range(8),xerr=(q[1]-q[0],q[2]-q[1])/scale,fmt="o",capsize=3)
    axes[0].set(yticks=range(8),yticklabels=names,xlabel="Within-frame SD / fit scale",title="Measured waveform variability")
    ax=axes[1]
    ax.set(xlim=(0,1),ylim=(0,1),title="Guarded sampling contract")
    ax.axis("off")
    for y,txt in ((.8,"Eight 1 kHz physiology streams"),(.57,"500 samples per trailing 500 ms frame"),
                  (.34,"2 Hz grid · 120 frames / 60 s history"),(.11,"Current VA and +0.5 to +10 s targets")):
        ax.text(.5,y,txt,ha="center",va="center",fontsize=9,bbox={"facecolor":"#edf4fa","edgecolor":"#8ca5bb","pad":5})
        if y>.12:
            ax.annotate("",(.5,y-.17),(.5,y-.07),arrowprops={"arrowstyle":"->"})
    lib.save(fig,"case-waveform-summary","CASE waveform support and temporal sampling","Guarded CASE","GCA-06","RQ2/RQ3","main",
        [wave_path,source],"Dots show median within-frame channel variability and whiskers show the interquartile range across 800 stored final frames. Variability is divided by the locked fit-only channel scale. The right panel is a schematic.",kind="Aggregated real measurements and schematic")
    with (lib.out/"CASE_WAVEFORM_SUMMARY.csv").open("x") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(("channel","q25_over_fit_scale","median_over_fit_scale","q75_over_fit_scale"))
        writer.writerows(zip(names,*(q/scale),strict=True))
    return {"case_key":anchor,"frames_equal":120,"targets_equal":21,"case_source_hashes":{p.name:digest(p) for p in paths}}


def replay(hpc):
    receipt=json.loads((R/"guarded_case_video_v2/release_receipt.json").read_text())
    root=hpc/"research/case_evaluation_v2.3Q4EXDM8/release"
    evidence=[]
    locks = [r for r in json.loads((R/"guarded_width_v1/reused_h0.json").read_text()) if r["seed"]==42]
    assert {r["method"] for r in locks} == set(METHODS)
    for row in locks:
        assert digest(Path(row["path"])) == row["checkpoint_sha256"]
    for clip in receipt["clips"]:
        path=root/(clip["category"]+".npz")
        assert digest(path)==receipt["sha256"][path.name]
        with np.load(path,allow_pickle=False) as d:
            clock=d["cutoffs_ms"]
            lead=d["lead_ms"]
            assert np.array_equal(lead,500*np.arange(1,21))
            np.testing.assert_array_equal(d["target_ms"],clock[:,None]+np.r_[0,lead])
            i=np.flatnonzero(clock==clip["key"][2]).item()
            for model in METHODS:
                rec=d[model+"_rec"]
                forecast=d[model+"_future"]
                assert rec.shape==(len(clock),2) and forecast.shape==(len(clock),20,2)
                for j,name in enumerate(("valence","arousal")):
                    measured=np.sqrt(np.mean((forecast[:,:,j]-d["truth"][:,1:,j])**2))
                    ref=clip["methods"][model]["metrics"][name]["forecast"]["rmse"]
                    np.testing.assert_allclose(measured,ref,rtol=0,atol=2e-7)
                evidence.append({"case":clip["key"],"rule":clip["category"],"method":model,
                                 "cutoff_ms":int(clock[i]),"rows":len(clock),"metrics":clip["methods"][model]["metrics"]})
    return evidence


def size_gallery(out, previous, additions):
    records=[(V39,r) for r in previous]+[(out,r) for r in additions]
    canvases=[]
    for offset in range(0,len(records),6):
        page=Image.new("RGB",(1500,1560),"#eef1f4")
        draw=ImageDraw.Draw(page)
        draw.text((22,14),"PROVISIONAL INSERTION PROOF   /   UP TO 160 mm width   /   100 dpi",fill="black")
        for i,(folder,r) in enumerate(records[offset:offset+6]):
            src=next(n for n in r["outputs"] if n.endswith(".png"))
            with Image.open(folder/src) as im:
                width=630
                im=im.convert("RGB")
                im.thumbnail((width,450))
                x=40+(i%2)*740
                y=52+(i//2)*500
                page.paste(im,(x,y))
                draw.text((x,y+455),r["id"],fill="black")
        canvases.append(page)
    canvases[0].save(out/"insertion_proof.pdf",save_all=True,append_images=canvases[1:],resolution=100)
    for i,canvas in enumerate(canvases):
        canvas.save(out/f"contact_{i+1}.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("hpc","prior","out","private"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    for path in (args.out,args.private):
        path.mkdir(mode=0o700)
    mpl.rcParams.update({"font.size":9,"figure.constrained_layout.use":True,
                         "svg.fonttype":"none","svg.hashsalt":"thesis-v391","pdf.fonttype":42})
    lib=Library(args.out)
    private=Library(args.private)
    prior=verify_previous(args.prior)
    training(lib)
    audit=case(lib,private,args.hpc)
    audit["replay"]=replay(args.hpc)
    (args.out/"NUMERIC_AUDIT.json").write_text(json.dumps(audit,indent=2)+"\n")
    tag_records(lib)
    lib.catalog()
    size_gallery(args.out,prior,lib.records)


if __name__=="__main__":
    main()
