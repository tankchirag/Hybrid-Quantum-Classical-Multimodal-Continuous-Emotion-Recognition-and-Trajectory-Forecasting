"""Audit broad CASE-V2 checkpoints at fixed six- and nine-epoch exposure."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from training.case_full_coverage import write_csv


def read(path):
    return json.loads(path.read_text())


def fixed(root, output):
    output.mkdir()
    groups, rows, manifests, parity = defaultdict(list), [], [], []
    for seed in (42,43,44):
        exact = root/f"b2_{seed}"
        run = root/"fixed_exposure"/f"b2_{seed}"
        provenance = read(run/"run.json")
        old, selected, replication = (read(p) for p in (exact/"historical.json",exact/"broad.json",run/"broad.json"))
        for split in ("inner","confirmation"):
            for task in ("recognition","forecast"):
                for channel in ("valence","arousal"):
                    parity.append(abs(selected[split][task][channel]["group_macro_mse"]
                                      - replication[split][task][channel]["group_macro_mse"]))
        for epoch in (6,9):
            tag = f"fixed_{epoch:02d}"
            checkpoint = read(run/f"{tag}_checkpoint.json")
            with open(checkpoint["path"],"rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=checkpoint["checkpoint_sha256"]:
                    raise ValueError(f"Fixed checkpoint hash mismatch for {seed}, epoch {epoch}")
            manifests.append(dict(seed=seed,updates=60*epoch,**checkpoint,provenance=provenance))
            for split,result in read(run/f"{tag}.json").items():
                for task,channels in result.items():
                    if task=="stimulus_forecast_mse":
                        continue
                    for channel,metrics in channels.items():
                        rows.append(dict(seed=seed,epoch=epoch,split=split,task=task,channel=channel,
                                         group_macro_mse=metrics["group_macro_mse"],rmse=metrics["rmse"],
                                         ccc=metrics["ccc"],worst_group_mse=metrics["worst_group_mse"]))
                        other = old[split][task][channel]["anonymous_group_mse"]
                        groups[epoch,split,task,channel,"historical_selected"].append(
                            np.asarray(metrics["anonymous_group_mse"])-other)
                        reference = {"zero_change":"anonymous_group_zero_mse",
                                     "own_persistence":"anonymous_group_hold_mse"}
                        for name,key in reference.items():
                            if key in metrics:
                                groups[epoch,split,task,channel,name].append(
                                    np.asarray(metrics["anonymous_group_mse"])-metrics[key])
    write_csv(output/"fixed_exposure_metrics.csv",rows)
    summary = []
    for (epoch,split,task,channel,reference),values in sorted(groups.items()):
        avg = np.mean(values,axis=0)
        draws = np.random.default_rng(42).choice(avg,(10000,len(avg))).mean(1)
        summary.append(dict(epoch=epoch,split=split,task=task,channel=channel,reference=reference,
                            mean=float(avg.mean()),ci95=np.quantile(draws,(.025,.975)).tolist(),
                            participant_differences=avg.tolist()))
    for name,value in (("fixed_exposure_checkpoints.json",manifests),
                       ("fixed_exposure_comparison.json",dict(comparisons=summary,
                          repeated_selection_max_macro_mse_difference=max(parity)))):
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    fixed(args.root,args.out)
