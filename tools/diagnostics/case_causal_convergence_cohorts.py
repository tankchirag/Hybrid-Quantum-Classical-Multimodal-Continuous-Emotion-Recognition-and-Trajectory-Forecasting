"""Audit guarded CASE fit/held coverage, support assets, and distribution shift."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, sha
from training.case_causal_convergence import dataset


def summarize(prepared, config, out):
    info = json.loads((prepared/"provenance.json").read_text())
    for name,digest in info["waveform_hashes"].items():
        if sha(prepared/name)!=digest:
            raise ValueError(f"Waveform SHA mismatch: {name}")
    rows,_,parts,_,view = dataset(prepared,config)
    out_data = {"waveform_hashes_verified":len(info["waveform_hashes"]),"splits":{}}
    lower, upper = None, None
    for split, indices in parts.items():
        by_clip = defaultdict(list)
        endpoints = []
        for i in indices:
            person,clip,tick,*_ = rows[i]
            by_clip[person,clip].append(tick)
            endpoints.append(view.waveforms[i][:,-1,:])
        endpoint = np.concatenate(endpoints)
        if split=="fit":
            lower,upper = np.quantile(endpoint.astype(np.float64),(.01,.99),axis=0)
        if lower is None:
            raise ValueError("Fit reference must precede held audits")
        stride = np.concatenate([np.diff(ticks) for ticks in by_clip.values()])
        overlap = np.maximum(0,60000-stride)/60000
        # The union counts time support, without interpreting overlap as
        # independent observations or treating target labels as model inputs.
        union = sum(60000+np.minimum(np.diff(ticks),60000).sum() for ticks in by_clip.values())
        now = view.data["now"][indices]
        future = view.data["future"][indices]
        out_data["splits"][split] = dict(windows=len(indices),participant_clip_count=len(by_clip),
            participants=sorted({key[0] for key in by_clip}),
            distinct_clips=sorted({key[1] for key in by_clip}),window_counts_per_participant={
            person:sum(len(ids) for key,ids in by_clip.items() if key[0]==person)
            for person in sorted({key[0] for key in by_clip})},
            gap_ms_quantiles=np.quantile(stride,[0,.25,.5,.75,1]).tolist(),
            adjacent_input_overlap_quantiles=np.quantile(overlap,[0,.25,.5,.75,1]).tolist(),
            total_window_seconds=len(indices)*60,union_recording_seconds=float(union/1000),
            endpoint_fraction_outside_fit_central_98pct=((endpoint<lower)|(endpoint>upper)).mean(0).tolist(),
            target_mean=now.mean(0).tolist(),target_sd=now.std(0).tolist(),
            terminal_abs_change_mean=np.abs(future[:,-1]-future[:,0]).mean(0).tolist())
    out_data["channels"]=info["channels"] if "channels" in info else [
        "ecg","bvp","gsr","rsp","skt","emg_zygo","emg_coru","emg_trap"]
    json_out(out,out_data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","config","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    summarize(args.prepared,json.loads(args.config.read_text()),args.out)
