"""Verify repeated development sample identity on both actual collators."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from datasets.loaders.collate import collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_information import json_out, sha
from tools.diagnostics.omg_protocol_coverage import native_owners
from training.convergence_pilot import batches, freeze_case_rows
from training.convergence_smoke import case_data, model_inputs, split_omg
from training.omg_production_remediation import make_loader, rows_for, va_targets


def fingerprint(batch):
    result = hashlib.sha256()
    for block,entries in model_inputs(batch).items():
        result.update(block.encode())
        for name,value in sorted(entries.items()):
            result.update(name.encode())
            result.update(repr((tuple(value.shape),str(value.dtype))).encode())
            result.update(value.contiguous().numpy().tobytes())
    for target in va_targets(batch):
        result.update(target.contiguous().numpy().tobytes())
    return result.hexdigest()


def check(open_batch):
    a,b = open_batch(),open_batch()
    first,second = fingerprint(a),fingerprint(b)
    if a["metadata"]!=b["metadata"] or first!=second:
        raise ValueError("Repeated read changed sample identity or content")
    return {"fingerprint_sha256":first,"identical_metadata":True,
            "batch_windows":len(a["metadata"]),
            "predictor_fields":list(model_inputs(a)),
            "modality_shapes":{m:list(t.shape) for m,t in a["modalities"].items()}}


def target_summary(dataset, rows, domain, owners=None):
    """Report observed label support and opportunity to forecast change."""
    rec,fore,cutoff_utterance = [],[],[]
    for raw in batches(dataset,rows,domain):
        now,future = va_targets(raw)
        rec.append(now.numpy())
        fore.append(future.numpy())
        if owners is not None:
            for meta in raw["metadata"]:
                key = (meta["source_id"],meta["sequence_id"],meta["start_index"],meta["cutoff_time"])
                support = owners[key]
                cutoff_utterance.append(bool((support[9:]==support[9]).all()))
    r,f = np.concatenate(rec),np.concatenate(fore)
    constant = (f==f[:,:1]).all((1,2))
    changes = np.diff(f,axis=1)
    return {"windows":len(rows),"constant_future_va_windows":int(constant.sum()),
            "cutoff_and_future_same_utterance_windows":sum(cutoff_utterance) if owners is not None else None,
            "recognition_mean_va":r.mean(0).tolist(),"recognition_sd_va":r.std(0).tolist(),
            "forecast_mean_va":f.mean((0,1)).tolist(),"forecast_sd_va":f.std((0,1)).tolist(),
            "adjacent_mean_absolute_change_va":np.abs(changes).mean((0,1)).tolist(),
            "anchor_zero_change_mse_va":((f-r[:,None])**2).mean((0,1)).tolist()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows","case-manifest","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--omg-root",type=Path,help="Also analyze aggregate target distributions on selected keys")
    args = parser.parse_args()
    torch.set_num_threads(1)
    ds = OMGNativeVAWindowDataset(args.windows,"train",verify_hashes=True,verify_other_development_payloads=False)
    fit,held = split_omg(ds)
    report = {"omg":{},"case":{}}
    owners,protocol = native_owners(args.omg_root,args.windows) if args.omg_root else (None,None)
    for split,groups in (("train",fit),("held",held)):
        rows = rows_for(ds,groups,128)
        report["omg"][split] = check(lambda:next(iter(make_loader(ds,rows[:8],8))))
        if owners is not None:
            report["omg"][split]["selected_target_summary"] = target_summary(ds,rows,"omg",owners)
    info,train,val = case_data(args.case_manifest)
    for split,dataset in (("train",train),("held",val)):
        rows,_,_ = freeze_case_rows(dataset,4)
        report["case"][split] = check(lambda:collate([dataset[i] for i in rows[:8]]))
        if args.omg_root:
            report["case"][split]["selected_target_summary"] = target_summary(dataset,rows,"case")
    report["omg_manifest_provenance"] = protocol
    report["case_fold_manifest_sha256"] = sha(args.case_manifest)
    report["case_split_manifest_sha256"] = {key:info[key] for key in ("train_manifest_sha256","validation_manifest_sha256")}
    json_out(args.out,report)


if __name__ == "__main__":
    main()
