"""Aggregate learning plots and paired source comparisons from frozen production pilots."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, read_json, csv_out


def boot(rows, candidate, reference, seed=42):
    def group(arm, task, channel):
        return {r["source_group"]:float(r["mse"]) for r in rows if
                (r["architecture"],r["arm"],r["method"],r["task"],r["channel"]) == (*arm,task,channel)}
    result = []
    rng = np.random.default_rng(seed)
    for task in ("recognition","forecast","current_displacement","first_future_displacement"):
        for channel in ("valence","arousal"):
            left,right = group(candidate,task,channel),group(reference,task,channel)
            if not left or not right:
                continue
            if left.keys() != right.keys():
                raise ValueError("Source sets are not matched")
            d = np.array([left[k]-right[k] for k in sorted(left)])
            boot = rng.choice(d,(10000,len(d)),replace=True).mean(1)
            result.append({"candidate":candidate,"reference":reference,"task":task,"channel":channel,
                           "source_macro_mse_delta":float(d.mean()),"source_count":len(d),
                           "sources_improved":int((d<0).sum()),
                           "descriptive_source_bootstrap_95":np.quantile(boot,[.025,.975]).tolist()})
    return result


def summarize(root):
    curves = read_json(root/"learning_curves.json")
    governed = defaultdict(list)
    for row in curves:
        governed[row["method"],row["arm"]].append(row)
    result = []
    for (model, arm),records in governed.items():
        best = min(records,key=lambda r:r["selected_objective"])
        result.append({
            "architecture":model,"arm":arm,"global_selected_epoch":best["epoch"],
            "counterfactual_unweighted_batch_ccc_epoch":min(records,key=lambda r:r["inner_ccc_loss_aggregation"]
                                                           ["batch_unweighted_legacy_ccc_loss"])["epoch"],
            "counterfactual_weighted_batch_ccc_epoch":min(records,key=lambda r:r["inner_ccc_loss_aggregation"]
                                                         ["batch_sample_weighted_legacy_ccc_loss"])["epoch"],
            "whole_split_ccc_formula_at_selected":best["inner_ccc_loss_aggregation"]["whole_split_legacy_formula"],
            "legacy_batch_ccc_at_selected":best["inner_ccc_loss_aggregation"]["batch_unweighted_legacy_ccc_loss"],
            "train_macro_supervised_mse":sum(r["source_macro_mse"] for r in best["train"]
                if r["task"] == "recognition" or (arm != "recognition" and r["task"] == "forecast")),
            "validation_macro_supervised_mse":best["selected_objective"],
        })
    csv_out(root/"selection_and_gap.csv",result)
    with (root/"anonymous_source_metrics.csv").open(newline="") as stream:
        groups = list(csv.DictReader(stream))
    ridge = ("reference","train_fitted","train_ridge")
    baseline = ("b2","direct","model")
    contrasts = []
    for model,arm in governed:
        candidate = (model,arm,"model")
        contrasts.extend(boot(groups,candidate,ridge))
        if model == "b2" and arm != "direct":
            contrasts.extend(boot(groups,candidate,baseline))
    json_out(root/"paired_source_contrasts.json",{
        "interval":"descriptive percentile bootstrap on inner sources, conditioned on fixed fitted models",
        "contrasts":contrasts,
    })

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"omg-remediation-v1"})
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for model in ("b1","b2","b3","qsal"):
        if (model,"direct") not in governed:
            continue
        records = governed[model,"direct"]
        epochs = [r["epoch"] for r in records]
        line, = axes[0].plot(epochs,[r["selected_objective"] for r in records],label=model.upper())
        axes[0].plot(epochs,[sum(s["source_macro_mse"] for s in r["train"]
                               if s["task"] in ("recognition","forecast")) for r in records],
                     linestyle="--",color=line.get_color())
    axes[0].set_title("Production direct-level arms")
    axes[0].set_ylabel("Sum of four source-macro VA MSEs")
    axes[0].legend(title="Solid: inner; dashed: fit",fontsize=8)
    for arm in ("legacy_ccc","direct","delta","residual","balanced","zero_mask"):
        if ("b2",arm) in governed:
            records=governed["b2",arm]
            axes[1].plot([r["epoch"] for r in records],[r["selected_objective"] for r in records],label=arm)
    axes[1].set_title("B2 matched inner-source comparisons")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks([1,2,3])
    fig.tight_layout()
    path=root/"production_learning_curves.svg"
    fig.savefig(path,metadata={"Date":None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    summarize(parser.parse_args().root)


if __name__ == "__main__":
    main()
