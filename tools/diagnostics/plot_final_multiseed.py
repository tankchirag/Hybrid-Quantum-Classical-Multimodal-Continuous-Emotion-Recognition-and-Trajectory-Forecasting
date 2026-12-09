"""Generate thesis figures from the public, seed-specific metric tables."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS=("b1","b2","b3","qsal")
COLORS=("#246d91","#b44827","#308354","#864898")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def bands(ax, curves, label, color):
    x=sorted(curves)
    mean=[np.mean(curves[i]) for i in x]
    lo=[min(curves[i]) for i in x]
    hi=[max(curves[i]) for i in x]
    ax.plot(x,mean,label=label,color=color)
    ax.fill_between(x,lo,hi,color=color,alpha=.12)


def save(fig,path):
    svg=StringIO()
    fig.savefig(svg,format="svg",metadata={"Date":None})
    with path.open("x") as stream:
        stream.write("\n".join(line.rstrip() for line in svg.getvalue().splitlines())+"\n")
    plt.close(fig)


def plot(path):
    matplotlib.rcParams["svg.hashsalt"]="final-multiseed-v1"
    curves=rows(path/"learning_curves.csv")
    horizons=rows(path/"horizons.csv")
    selected=rows(path/"selected_metrics.csv")
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for j,task in enumerate(("recognition","forecast")):
        for i,split in enumerate(("train","held")):
            ax=axes[i,j]
            for m,color in zip(METHODS,COLORS,strict=True):
                by_epoch=defaultdict(list)
                for r in curves:
                    if (r["method"],r["task"],r["split"])==(m,task,split):
                        by_epoch[int(r["epoch"])].append(float(r["group_macro_mse"]))
                if by_epoch:
                    bands(ax,by_epoch,m.upper(),color)
            ax.set(title=f"{split.capitalize()} {task}",xlabel="Epoch",ylabel="Macro VA MSE")
    axes[0,0].legend(frameon=False)
    save(fig,path/"recognition_forecast_curves.svg")
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for j,c in enumerate(("valence","arousal")):
        ax=axes[0,j]
        for m,color in zip(METHODS,COLORS,strict=True):
            by_horizon=defaultdict(list)
            for r in horizons:
                if (r["method"],r["channel"],r["split"])==(m,c,"held"):
                    by_horizon[float(r["seconds"])].append(float(r["mse"]))
            if by_horizon:
                bands(ax,by_horizon,m.upper(),color)
        ax.set(title=f"{c.capitalize()} forecast by horizon",xlabel="Seconds after cutoff",ylabel="Pooled MSE")
        ax=axes[1,j]
        ax.axhline(0,color="black",linewidth=.7)
        for k,(m,color) in enumerate(zip(METHODS,COLORS,strict=True)):
            for offset,task,marker in ((-.13,"anchored_displacement","o"),(.13,"first_future_displacement","s")):
                values=[float(r["skill_vs_zero"]) for r in selected
                        if (r["method"],r["channel"],r["split"],r["task"])==(m,c,"held",task)
                        and r["skill_vs_zero"]]
                if values:
                    ax.scatter([k+offset]*len(values),values,marker=marker,color=color,
                               label=task.replace("_"," ") if k==0 else None)
        ax.set(title=f"{c.capitalize()} displacement",ylabel="Skill versus zero change",xticks=range(4),
               xticklabels=[m.upper() for m in METHODS],yscale="symlog")
    axes[0,0].legend(frameon=False)
    axes[1,0].legend(frameon=False,fontsize=8)
    save(fig,path/"horizon_displacement.svg")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    plot(parser.parse_args().report)


if __name__=="__main__":
    main()
