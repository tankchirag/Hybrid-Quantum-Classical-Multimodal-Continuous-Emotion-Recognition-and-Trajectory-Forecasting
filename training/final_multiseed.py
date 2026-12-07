"""Frozen four-method primary comparison on development groups."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import torch

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.convergence_loader_integrity import fingerprint
from tools.diagnostics.omg_expressive_information import json_out, metric, sha
from training import convergence_pilot as pilot
from training.convergence_smoke import case_data, split_omg
from training.omg_production_remediation import rows_for


def detailed_metrics(pred, truth, groups):
    result = pilot.metrics(pred,truth,groups)
    for j,ch in enumerate(("valence","arousal")):
        rec,forecast = pred[0][:,j],pred[1][...,j]
        now,future = truth[0][:,j],truth[1][...,j]
        hold = np.broadcast_to(rec[:,None],forecast.shape)
        result["forecast"][ch]["horizon_metrics"] = [metric(a,b) for a,b in zip(forecast.T,future.T,strict=True)]
        result["forecast"][ch]["hold"] = metric(hold,future)
        result["forecast"][ch]["anonymous_group_hold_mse"] = [
            metric(hold[groups==g],future[groups==g])["mse"] for g in np.unique(groups)]
        for task,estimate,target in (
            ("anchored_displacement",forecast-rec[:,None],future-now[:,None]),
            ("first_future_displacement",forecast[:,1:]-forecast[:,:1],future[:,1:]-future[:,:1]),
            ("adjacent_change",np.diff(forecast,axis=1),np.diff(future,axis=1)),
        ):
            result[task][ch]["anonymous_group_zero_mse"] = [
                float(np.square(target[groups==g]).mean()) for g in np.unique(groups)]
        for task in result:
            stats = result[task][ch]
            stats["worst_group_mse"] = max(stats["anonymous_group_mse"])
    return result


class CachedCaseRecords:
    """Retain the existing decoded records in memory without modifying their files."""
    def __init__(self, dataset):
        self.files = dataset.files
        self.read = lru_cache(maxsize=len(self.files))(dataset.__getitem__)

    def __getitem__(self, index):
        return self.read(index)


def inputs(args):
    input_hashes = {}
    if args.domain == "omg":
        def load(cap):
            return OMGNativeVAWindowDataset(args.windows,"train",
                                           verify_other_development_payloads=False,decoded_cache_shards=cap)
        train = held = load(64)
        fit,inner = split_omg(train)
        fit_rows,held_rows = [rows_for(train,g,128) for g in (fit,inner)]
        keys = {i:(sid,sequence,int(offset)) for i,(_,offset,sid,sequence) in enumerate(train.items)}
        groups = {i:key[0] for i,key in keys.items()}
        reference = load(1)
        cache_check = []
        for rows in (fit_rows,held_rows):
            start = time.monotonic()
            for a,b in zip(pilot.batches(reference,rows,"omg"),pilot.batches(train,rows,"omg"),strict=True):
                if a["metadata"]!=b["metadata"] or fingerprint(a)!=fingerprint(b):
                    raise ValueError("Decoded cache changed sample inputs or targets")
            cache_check.append({"windows":len(rows),"seconds":time.monotonic()-start})
        input_hashes["cache_equivalence"] = cache_check
        input_hashes["window_manifest"] = sha(args.windows/"window_manifest.csv")
        return (train,held,fit_rows,held_rows,np.array([groups[i] for i in fit_rows]),
                np.array([groups[i] for i in held_rows]),keys,keys,None,input_hashes)
    info,train,held = case_data(args.case_manifest)
    partitions = []
    for name,ds,dims in (("train",train,28560),("held",held,7140)):
        ds.base_dataset = CachedCaseRecords(ds.base_dataset)
        rows,groups,keys = pilot.freeze_case_rows(ds,len(ds))
        if len(rows)!=dims:
            raise ValueError("CASE Fold 1 full-window coverage changed")
        input_hashes[name] = {file.name:sha(file) for file in ds.base_dataset.files}
        partitions.append((rows,np.array([groups[i] for i in rows]),keys))
    (fit_rows,fit_groups,fit_keys),(held_rows,held_groups,held_keys)=partitions
    input_hashes["fold_manifest"]=sha(args.case_manifest)
    return train,held,fit_rows,held_rows,fit_groups,held_groups,fit_keys,held_keys,info,input_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("case","omg"),required=True)
    for key in ("windows","case-manifest","out","config"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())
    domain = args.domain
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA allocation required")
    train,held,fit,val,fg,vg,fk,vk,info,hashes = inputs(args)
    if set(fg)&set(vg):
        raise ValueError("Fit and held groups overlap")
    identities = {name:pilot.identity(rows,keys,groups)
                  for name,rows,keys,groups in (("train",fit,fk,fg),("held",val,vk,vg))}
    if domain=="omg":
        historic = json.loads(Path("reports/convergence_remediation_v1/splits.json").read_text())["omg_manifest"]
        if any(identities[k]!=historic[k] for k in identities):
            raise ValueError("Frozen OMG window identities changed")
    hashes["sources"] = {str(p):sha(p) for p in (Path(__file__),Path(pilot.__file__),
        Path("datasets/loaders/omg_native_va_window_dataset.py"),Path("training/convergence_smoke.py"),
        *Path("models/wrappers").glob("*.py"),*Path("configs").glob("omg_*_gpu_dev_v1.yaml"),
        *Path("configs").glob("case_*.yaml"))}
    json_out(args.out/"inputs.json",{"domain":domain,"identities":identities,"hashes":hashes,
        "protocol":protocol,"protocol_sha256":sha(args.config),"cuda":torch.version.cuda,
        "gpu":torch.cuda.get_device_name(0),"torch":str(torch.__version__)})
    ref = pilot.references(domain,train,held,fit,val,fg,vg,metric_fn=detailed_metrics)
    json_out(args.out/"references.json",ref)
    for seed in protocol["seeds"]:
        for method in protocol["methods"]:
            out=args.out/f"{domain}_{method}_direct_{seed}"
            pilot.fit(domain,method,"direct",train,held,fit,val,fg,vg,protocol[domain]["epochs"],
                      out,info,seed,time.monotonic()+protocol[domain]["arm_seconds"],metric_fn=detailed_metrics)
            with (args.out/"progress.jsonl").open("a") as stream:
                stream.write(json.dumps({out.name:"completed"})+"\n")
    json_out(args.out/"complete.json",{"runs":12})


if __name__=="__main__":
    main()
