"""Check the frozen comparison artifacts and selected checkpoint provenance."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch

from datasets.loaders.collate import collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha
from training.convergence_smoke import case_data, model_optimizer
from training.omg_production_remediation import make_loader

METHODS=("b1","b2","b3","qsal")


def verify(public, private):
    results={}
    for domain,folder,epoch_count in (("omg","omg_compute",12),("case","case",3)):
        report=public/domain
        info=read_json(report/"inputs.json")
        selected=read_json(report/"checkpoint_manifest.json")
        expected={(m,s) for m in METHODS for s in (42,43,44)}
        if {(p["method"],p["seed"]) for p in selected}!=expected or len(selected)!=12:
            raise ValueError(f"{domain}: incomplete matrix")
        with (report/"selected_metrics.csv").open(newline="") as stream:
            metrics=list(csv.DictReader(stream))
        if not metrics:
            raise ValueError(f"{domain}: missing selected metrics")
        for arm in selected:
            root=private/folder/arm["private_run_identity"]
            if sha(root/"best.pt")!=arm["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed for {arm['private_run_identity']}")
            epochs=[read_json(root/f"epoch_{e:02d}.json") for e in range(epoch_count+1)]
            if min(epochs[1:],key=lambda row:row["criterion"])["epoch"]!=arm["epoch"]:
                raise ValueError(f"Selected epoch changed for {arm['private_run_identity']}")
        results[domain]={"identities":info["identities"],"executed_protocol":info["protocol"],
                         "checkpoint_sha256_verified":12,
                         "selected_metrics_rows":len(metrics),"selected":selected,
                         "publication_sha256":{p.name:sha(p) for p in sorted(report.iterdir()) if p.is_file()}}
    return results


def counts(args):
    ds=OMGNativeVAWindowDataset(args.windows,"train",verify_other_development_payloads=False)
    omg_batch=next(iter(make_loader(ds,[0],1)))
    info,case_train,_=case_data(args.case_manifest)
    example=collate([case_train[0]])
    summary={}
    for domain,batch,data in (("omg",omg_batch,None),("case",example,info)):
        summary[domain]={}
        for method in METHODS:
            model,_,_=model_optimizer(domain,method,batch,torch.device("cpu"),data)
            parts=defaultdict(int)
            for name,p in model.named_parameters():
                if p.requires_grad:
                    parts[name.split(".")[0]]+=p.numel()
            summary[domain][method]=dict(parts)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("public","private","windows","case-manifest","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    results=verify(args.public,args.private)
    results["trainable_parameters_by_component"]=counts(args)
    json_out(args.out,results)


if __name__=="__main__":
    main()
