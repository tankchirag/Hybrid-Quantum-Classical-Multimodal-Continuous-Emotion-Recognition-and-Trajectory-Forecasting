"""Plot the guarded waveform comparison from lightweight result artifacts."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tools.diagnostics.omg_expressive_information import read_json
from tools.diagnostics.plot_final_multiseed import save

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    p=parser.parse_args().out
    matplotlib.rcParams["svg.hashsalt"]="guarded-case-waveform-v1"
    trials=read_json(p/"checkpoints_and_selected_metrics.json")
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout="constrained")
    for j,ch in enumerate(("valence","arousal")):
        ax=axes[j]
        ax.axhline(0,color="black",linewidth=.7)
        for k,r in enumerate(trials):
            s=r["metrics"]["held"]["first_future_displacement"][ch]
            ax.bar(k,s["skill_vs_zero"],color="#37698b" if r["arm"]=="endpoint" else "#b45c32")
        ax.set_xticks(range(len(trials)),[r["arm"]+"\n"+str(r["seed"]) for r in trials])
        ax.set_title(ch.capitalize())
        ax.set_ylabel("First-future skill versus zero change")
    save(fig,p/"displacement.svg")

if __name__=="__main__":
    main()
