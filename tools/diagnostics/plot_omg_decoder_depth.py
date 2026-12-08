"""Aggregate fit and held loss curves and selected first-future skill."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.diagnostics.omg_expressive_information import read_json
from tools.diagnostics.plot_final_multiseed import save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    path=parser.parse_args().out
    matplotlib.rcParams["svg.hashsalt"]="omg-decoder-depth-v1"
    trials=read_json(path/"trial_manifest.json")["trials"]
    chosen={(r["fold"],r["depth"]):r["selection"]["epoch"] for r in trials}
    sums=defaultdict(float)
    with (path/"curves.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["task"] in ("recognition","forecast"):
                sums[int(r["fold"]),int(r["depth"]),r["split"],int(r["epoch"])]+=float(r["group_macro_mse"])
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    colors={4:"#31698a",1:"#b45f3a"}
    for i,fold in enumerate((1,2)):
        ax=axes[0,i]
        for depth,color in colors.items():
            for split,style in (("train","--"),("held","-")):
                curve=sorted((e,v) for (f,d,s,e),v in sums.items() if (f,d,s)==(fold,depth,split))
                x,y=zip(*curve)
                ax.plot(x,y,style,color=color,label=f"{depth} blocks · {split}")
            epoch=chosen[fold,depth]
            ax.scatter(epoch,sums[fold,depth,"held",epoch],color=color,zorder=3)
        ax.set(title=f"Fold {fold} joint VA MSE",xlabel="Epoch",ylabel="Source-macro MSE")
        ax=axes[1,i]
        ax.axhline(0,color="black",linewidth=.7)
        for depth,color in colors.items():
            r=next(r for r in trials if (r["fold"],r["depth"])==(fold,depth))
            stats=r["selected_metrics"]["held"]["first_future_displacement"]
            y=[stats[c]["skill_vs_zero"] for c in ("valence","arousal")]
            offset=.18 if depth==1 else -.18
            ax.bar([offset,1+offset],y,width=.34,color=color)
        ax.set(title=f"Fold {fold} forecast change",xticks=[0,1],xticklabels=["Valence","Arousal"],
               ylabel="First-future skill vs zero")
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,path/"decoder_depth_comparison.svg")


if __name__=="__main__":
    main()
