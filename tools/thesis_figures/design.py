"""Source-verified architecture, circuit and comparison diagrams."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

from tools.thesis_figures.results import METHODS, COLORS, read, contrast

R = Path("reports")


def boxes(ax, positions, texts, edges):
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    for start,end in edges:
        x,y,w,h = positions[start]
        X,Y,W,H = positions[end]
        ax.annotate("",(X+W/2,Y+H),(x+w/2,y),arrowprops={"arrowstyle":"->","color":"#41566b","lw":1.1})
    for i,((x,y,w,h),msg) in enumerate(zip(positions,texts,strict=True)):
        box=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.009",facecolor=("#eef5fa" if i%2 else "#e4eef7"),edgecolor="#849eb7")
        ax.add_patch(box)
        ax.text(x+w/2,y+h/2,msg,ha="center",va="center",fontsize=9)


def architecture(lib):
    fig,ax=plt.subplots(figsize=(7.1,5.9))
    boxes(ax,[(.03,.82,.44,.12),(.53,.82,.44,.12),(.03,.61,.44,.14),(.53,.61,.44,.14),
        (.13,.42,.74,.12),(.13,.25,.74,.10),(.03,.055,.44,.11),(.53,.055,.44,.11)],
        ["CASE physiology · 8 channels\n500 calibrated samples per frame","OMG audio, video, text\nCached 768 / 512 / 384 features",
         "120 × 0.5 s frames\nWaveform projection per channel · 128","Native utterance support and masks\n10 × 0.5 s tokens in cited native protocol",
         "Modality embeddings [B, T, M, D] → fusion [B, T, 256] (CASE)\nB1 attention · B2 projected concatenation · B3 PQC · QSAL",
         "Temporal Transformer encoder–decoder · optional causal H2\nCASE joint current + trajectory MSE",
         "VA recognition [B, 2]\nCurrent endpoint / last native token",
         "VA forecasting [B, F, 2]\nF = 20 CASE, 10 cited native OMG"],
        [(0,2),(1,3),(2,4),(3,4),(4,5),(5,6),(5,7)])
    lib.save(fig,"architecture","Executed recognition and forecasting pathways","CASE-V2-GUARD / native OMG","GCA-06 / OM-03","RQ1/RQ2/RQ3","main",
        ["models/wrappers/case_waveform_interface.py","models/wrappers/qsal.py","configs/case_qsal.yaml",
         "models/temporal/transformer_ed.py","configs/experiments/omg_native_va_full_dev_candidate_v2.yaml",
         "docs/research/traceability/DATASET_AND_PROTOCOL_REGISTRY.md"],
        "Source-derived conceptual view. Shapes use batch B, observed steps T, modality count M, embedding dimension D and forecast length F. Branches are evaluated independently. CASE H0 consumes no VA history. The optional GCA-12 adapter uses delayed out-of-participant teacher predictions. The diagram shows the guarded CASE joint MSE objective. The native OMG runs use the configured task weights and input masks.",kind="Executed-code schematic")
    fig,axes = plt.subplots(2,2,figsize=(7.1,5.2))
    names=("B1 · Classical attention","B2 · Projected concatenation","B3 · Unified PQC","QSAL · Quantum self-attention")
    steps=[("Modality tokenization","Classical attention over sources","Fused temporal token"),
           ("Ordered modality tokens","Concatenate and project","Fused temporal token"),
           ("Classical projection and pooling","Angle encoding → PQC → Z readout","Project to temporal width"),
           ("Project each source to q angles","Q / K / V PQCs → Gaussian attention","Mean across sources → project")]
    for ax,name,seq in zip(axes.flat,names,steps,strict=True):
        ax.set_title(name)
        boxes(ax,[(.09,y,.82,.16) for y in (.70,.42,.14)],seq,[(0,1),(1,2)])
    lib.save(fig,"fusion","Four executed modality-fusion mechanisms","CASE and OMG families","GCA-06 / OM-03","RQ1","appendix",
        ["models/wrappers/baseline_b1.py","models/wrappers/baseline_b2.py","models/wrappers/baseline_b3.py","models/fusion/qsal_fusion.py"],
        "Source-derived data flow. B3 uses a pooled PQC path. QSAL retains separate Q, K and V circuit paths before classical Gaussian attention and source pooling.",kind="Executed-code schematic")


def circuits(lib):
    fig,axes=plt.subplots(3,1,figsize=(7.4,6.5))
    for ax,q in zip(axes,(4,6,8),strict=True):
        for wire in range(q):
            ax.hlines(wire,0,9,color=".62",lw=.8)
            for x,label in [(1,"RY(x)"),(2.5,"RY(x)"),(3.6,"RZ(φ)"),(4.7,"RY(θ)"),(8.7,"⟨Z⟩")]:
                ax.text(x,wire,label,ha="center",va="center",fontsize=8,bbox=dict(facecolor="white",edgecolor="#b6cadd",pad=1.2))
        for wire in range(q):
            x = 5.7+wire*2.35/q
            target=(wire+1)%q
            ax.plot([x,x],[wire,target],color="#0072B2",lw=1)
            ax.scatter(x,wire,s=9,color="#0072B2",zorder=4)
            ax.scatter(x,target,s=17,marker="+",color="#0072B2",zorder=4)
        ax.axvspan(2.03,8.2,color="#ddebfa",alpha=.32)
        ax.set(title=f"{q} wires    |    one highlighted block, repeated 3 times    |    {2**q} state amplitudes",
               xlim=(-.2,9.3),ylim=(q-.6,-.65),yticks=range(q),xticks=[])
        ax.spines["bottom"].set_visible(False)
    lib.save(fig,"circuit-width","Analytic re-uploading and ring entanglement","Production UnifiedPQC and guarded width worker","GCA-10 / GCA-11","RQ1","appendix",
        ["quantum/unified_pqc.py","training/guarded_width_history_v2.py","configs/case_qsal.yaml"],
        "Input RY is followed by three blocks containing input RY, trainable RZ and RY, and q sequential ring CNOT gates. Z expectations are measured at the end. QSAL uses independent Q, K and V circuits. The illustration shows logical operations without hardware transpilation.",kind="Executed-code schematic")


def selection(lib):
    matrix=R/"thesis_visualization_v39/CANDIDATE_DATASETS.md"
    names = [line.split("|")[1].strip() for line in matrix.read_text().splitlines() if line.startswith("| ")][1:]
    # Retrospective qualitative review, explicitly independent of historical decisions.
    coded = [
        [3,3,3,0],[3,3,1,0],[3,3,3,3],[3,2,1,3],[3,3,3,4],
        [3,2,3,4],[2,2,1,4],[2,4,3,4],[1,1,3,4],[3,3,1,4],
        [3,1,3,4],[3,1,3,4],[3,1,3,4],[3,3,1,4],[2,1,1,4],[3,2,3,3]]
    colors=["#bc8865","#debbb2","#edda8c","#a4cdb9","#d9dde2"]
    words=["Unavailable","Unsuitable","Partial","Suitable","Unknown"]
    fig,ax=plt.subplots(figsize=(7.1,6.8))
    ax.imshow(coded,aspect="auto",cmap=ListedColormap(colors),vmin=0,vmax=4)
    for i,row in enumerate(coded):
        for j,value in enumerate(row):
            ax.text(j,i,words[value],ha="center",va="center",fontsize=8)
    ax.set(yticks=range(len(names)),yticklabels=names,
           xticks=range(4),xticklabels=("VA recognition","VA trajectory","Physiology input","Thesis access"))
    lib.save(fig,"candidate-screen","Dataset fit for the thesis tasks","Retrospective literature screening","FND-01 / FND-02 / EPC-04","RQ2/RQ3","appendix",
        [matrix],"Categorical literature review for the thesis task. Access describes the documented thesis situation. Physiology reflects a modality criterion. The display has no historical screening weights or implied ranking.",kind="Documentary assessment")


def epic(lib):
    source=R/"case_epic_four_method_v1/organizer_metrics.csv"
    pairs=R/"case_epic_thesis_synthesis_v1/paired_organizer_rmse.json"
    rows=read(source)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),sharey=True)
    order=list(dict.fromkeys(r["method"] for r in rows))
    for ax,c in zip(axes,("valence","arousal"),strict=True):
        for i,m in enumerate(order):
            vals=[float(r["file_macro_rmse"]) for r in rows if r["channel"]==c and r["method"]==m]
            ax.scatter(vals,[i]*len(vals),color=COLORS.get(m,"#777777"),alpha=.62,s=20)
            ax.scatter(np.mean(vals),i,color="black",s=27,marker="D",zorder=4)
        ax.set(yticks=range(len(order)),yticklabels=[m.upper() if m in METHODS else m.replace("_"," ") for m in order],xlabel="Organizer file-macro RMSE",title=c.capitalize())
    axes[0].invert_yaxis()
    lib.save(fig,"epic-folds","Official EPiC Scenario 2 recognition across folds","EPiC Scenario 2","EPC-03 / EPC-06","RQ2","appendix",[source],
        "Colored dots show official held-fold file-macro scores. Black diamonds average the folds. Scope is organizer recognition. Published external submissions are shown in the separate archived synthesis chart.")
    rows=[r for r in json.loads(pairs.read_text()) if r["reference"]=="mean" and not r["excluded_fold0"]]
    fig,ax=plt.subplots(figsize=(6.6,4.0))
    contrast(ax,rows,[r["method"].upper()+" · "+r["channel"] for r in rows],"estimate",lambda r:r["ci95"])
    ax.set_xlabel("Organizer RMSE minus fit mean")
    lib.save(fig,"epic-paired","EPiC recognition compared with the fit mean","EPiC Scenario 2","EPC-06","RQ2","appendix",[pairs],
        "Archived paired participant-level 95% bootstrap intervals preserve the official folds. Positive differences indicate larger file-macro RMSE than the fit-mean reference.")


def render(lib):
    selection(lib)
    architecture(lib)
    circuits(lib)
    epic(lib)
    related_table(lib)


def related_table(lib):
    path=R/"case_recognition_forecasting_benchmark_v1/literature_matrix.json"
    d=json.loads(path.read_text())
    rows=[(r["citation"],r["role"]) for r in d["sources"]]
    rows.append(("Guarded thesis","Eight physiology streams · current VA and +0.5 to +10 s"))
    fig,ax=plt.subplots(figsize=(7.1,3.25))
    ax.axis("off")
    table=ax.table(cellText=rows,colLabels=("Publication or protocol","Comparison scope"),
                   colWidths=(.28,.72),cellLoc="left",colLoc="left",bbox=(0,.06,1,.90))
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row,_),cell in table.get_celld().items():
        cell.set_edgecolor("#c8d3df")
        cell.set_facecolor("#ccdfef" if row==0 else "#f2f6fa" if row%2 else "white")
    lib.save(fig,"related-protocols","Closest CASE literature and evaluation scope","Published CASE related work","CAS-05 / EPC-04","RQ2/RQ3","appendix",
        [path,"docs/research/CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md"],
        "Protocol comparison from the curated literature matrix. Recognition scores, classification accuracy and prospective forecast metrics use distinct endpoints and are presented in their original studies.",kind="Documentary assessment")
