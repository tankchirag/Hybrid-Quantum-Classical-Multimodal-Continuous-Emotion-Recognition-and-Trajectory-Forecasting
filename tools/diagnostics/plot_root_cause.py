"""Generate a small aggregate visualization without raw signals or predictions."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.diagnostics.omg_expressive_information import read_json
from tools.diagnostics.plot_final_multiseed import save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    path=parser.parse_args().report
    case=read_json(path/"case_centered.json")
    omg=read_json(path/"omg_probe.json")
    matplotlib.rcParams["svg.hashsalt"]="root-cause-v1"
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    colors=("#325e87","#bd642d")
    for j,ch in enumerate(("valence","arousal")):
        ax=axes[0,j]
        tags=("scalar","centered_scalar","wave_augmented","centered_wave_augmented","mean","stimulus_phase")
        labels=("Scalar","Centered scalar","Waveform + scalar","Centered waveform + scalar","Mean","Stimulus/phase")
        k=np.arange(len(tags))
        for i,fold in enumerate(("fold1","second_fold")):
            y=[case[fold]["metrics"][m]["forecast"][ch]["group_macro_mse"] for m in tags]
            ax.barh(k+(i-.5)*.33,y,height=.32,label=f"Fold {i+1}",color=colors[i])
        ax.set(yticks=k,yticklabels=labels,title=f"CASE {ch} forecast levels",xlabel="Subject-macro MSE")
        ax.invert_yaxis()
        ax=axes[1,j]
        tags=("ridge","predicted_history_trend","gru","balanced_gru")
        k=np.arange(len(tags))
        for i,f in enumerate(omg["folds"]):
            y=[f["metrics"][m]["first_future_displacement"][ch]["skill_vs_zero"] for m in tags]
            ax.barh(k+(i-.5)*.33,y,height=.32,color=colors[i])
        ax.axvline(0,color="black",linewidth=.7)
        ax.set(yticks=k,yticklabels=("Ridge","Predicted trend","GRU","Balanced GRU"),
               title=f"OMG {ch} forecast changes",xlabel="First-future skill versus zero change")
        ax.invert_yaxis()
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,path/"levels_and_changes.svg")


if __name__=="__main__":
    main()
