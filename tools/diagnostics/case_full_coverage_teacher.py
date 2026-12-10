"""Fit short-context CASE ridge teachers on the broader H0 data."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, ridge
from training.case_full_coverage import IndexedWaveforms
from training.case_v2_causal_h0_h2 import waveform_features
from training.final_multiseed import detailed_metrics


def evaluate(prepared, destination):
    rows = json.loads((prepared/"index.json").read_text())
    provenance = json.loads((prepared/"provenance.json").read_text())
    waves = IndexedWaveforms(prepared,rows)
    with np.load(prepared/"labels.npz",allow_pickle=False) as data:
        now, future = data["now"], data["future"]
    groups = np.array([row[0] for row in rows])
    masks = {"fit":np.array([row[-1] for row in rows]),
             "inner":np.array([row[-2] for row in rows]),
             "confirmation":np.array([row[-2] for row in rows])}
    parts = {split:np.flatnonzero(np.isin(groups,ids)&masks[split])
             for split,ids in provenance["splits"].items()}
    ids = np.concatenate(tuple(parts.values()))
    endpoint = []
    previous = []
    for i in ids:
        features = waveform_features(waves[i][-20:],10)
        endpoint.append(features[-1])
        previous.append(features[-2])
    endpoint, previous = np.stack(endpoint), np.stack(previous)
    fit = np.arange(len(parts["fit"]))
    out = {}
    for label, cols in (("eda", [2,10,18,26]), ("all_channels",list(range(32)))):
        a,b = endpoint[:,cols],previous[:,cols]
        lo,hi = np.quantile(a[fit],(.01,.99),axis=0)
        a,b = a.clip(lo,hi),b.clip(lo,hi)
        out[label] = {}
        for split,start in (("inner",len(fit)),("confirmation",len(fit)+len(parts["inner"]))):
            ix = np.arange(start,start+len(parts[split]))
            pred = ridge(a[fit],now[ids[fit]],a[ix],groups[ids[fit]],alpha=100.)
            lag = ridge(a[fit],now[ids[fit]],b[ix],groups[ids[fit]],alpha=100.)
            future_shape = future[ids[ix]].shape
            result = detailed_metrics((pred,np.broadcast_to(pred[:,None],future_shape)),
                                      (now[ids[ix]],future[ids[ix]]),groups[ids[ix]])
            out[label][split] = {"recognition":result["recognition"],
                                "persistence":result["forecast"],
                                "prediction_adjacent_std":(pred-lag).std(0).tolist(),
                                "prediction_adjacent_mean_abs":np.abs(pred-lag).mean(0).tolist()}
    json_out(destination,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    evaluate(args.prepared,args.out)
