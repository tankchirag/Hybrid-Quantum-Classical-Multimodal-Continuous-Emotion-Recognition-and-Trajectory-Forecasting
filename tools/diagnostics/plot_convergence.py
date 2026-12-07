"""Plot the frozen seed-42 joint level curves from the published CSV."""
import argparse
import csv
from collections import defaultdict
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir",type=Path)
    path = parser.parse_args().report_dir
    totals = defaultdict(float)
    with (path/"learning_curves.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["treatment"]!="direct" or row["seed"]!="42" or row["task"] not in ("recognition","forecast"):
                continue
            field = "group_macro_mse" if row["domain"]=="omg" else "mse"
            totals[row["domain"],row["method"],row["split"],int(row["epoch"])] += float(row[field])
    fig,axes = plt.subplots(2,4,figsize=(11.5,5.6),layout="constrained",sharey="row")
    for row,(domain,description) in enumerate((("omg","OMG native"),("case","CASE-V1 retrospective"))):
        for col,method in enumerate(("b1","b2","b3","qsal")):
            ax = axes[row,col]
            for split,label,color in (("train","Fit","#0b6f9c"),("held","Held group","#b94629")):
                curve = sorted((ep,value) for (d,m,s,ep),value in totals.items() if (d,m,s)==(domain,method,split))
                if curve:
                    x,y = zip(*curve)
                    ax.plot(x,y,"o-",ms=3,color=color,label=label)
            ax.set_title(f"{description} · {method.upper()}",fontsize=10)
            ax.set_xlabel("Epoch")
            ax.grid(axis="y",alpha=.22)
            if col==0:
                ax.set_ylabel("Four-term joint MSE")
            if row==0 and col==0:
                ax.legend(frameon=False,fontsize=8)
    matplotlib.rcParams["svg.hashsalt"] = "thesis-convergence-v1"
    svg = StringIO()
    fig.savefig(svg,format="svg",metadata={"Date":None})
    with (path/"learning_curves.svg").open("x") as stream:
        stream.write("\n".join(line.rstrip() for line in svg.getvalue().splitlines())+"\n")


if __name__ == "__main__":
    main()
