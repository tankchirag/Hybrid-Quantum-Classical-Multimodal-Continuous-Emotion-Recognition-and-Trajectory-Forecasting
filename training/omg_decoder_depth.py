"""Matched production B2 experiment changing only the number of decoder blocks."""
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import json_out, ridge, read_json, sha
from tools.diagnostics.omg_signal_probe import MODS, pool, transition_errors
from training import convergence_pilot as pilot
from training.convergence_smoke import model_optimizer
from training.final_multiseed import detailed_metrics
from training.omg_optimizer_safety import assert_optimizer_complete
from training.omg_production_remediation import rows_for


def build(depth, domain, method, batch, device, info):
    if (domain,method)!=("omg","b2") or depth not in (1,4):
        raise ValueError("Expected matched native OMG B2 decoder arms")
    model,opt,clip=model_optimizer(domain,method,batch,device,info)
    decoder=model.temporal_model.decoder
    if len(decoder.layers)!=4 or decoder.num_layers!=4:
        raise ValueError("The published B2 decoder configuration changed")
    if depth==1:
        decoder.layers=decoder.layers[:depth]
        decoder.num_layers=depth
        # The unchanged optimizer configuration is applied to the surviving parameters.
        if opt.state:
            raise ValueError("Pruning must precede all optimizer updates")
        retained={id(p) for p in model.parameters() if p.requires_grad}
        for group in opt.param_groups:
            group["params"]=[p for p in group["params"] if id(p) in retained]
    assert_optimizer_complete(model,opt)
    return model,opt,clip


def score(pred,truth,groups):
    result=detailed_metrics(pred,truth,groups)
    for channel,strata in transition_errors(pred,truth).items():
        result["forecast"][channel]["direction_strata"]=strata
    return result


def persistence(ds,train,held,groups,held_groups):
    def features(rows):
        halves=[[],[]]
        labels=[]
        for i in rows:
            sample=ds[i]
            raw=sample["inputs"]
            for j,s in enumerate((slice(None,5),slice(5,None))):
                halves[j].append(np.concatenate([
                    pool(raw[m][None,s].numpy(),raw[m+"_mask"][None,s].numpy())[0] for m in MODS]))
            labels.append(sample["targets"])
        now=np.stack([label["recognition"][-1] for label in labels])
        future=np.stack([label["forecast"] for label in labels])
        return np.stack(halves[0]),np.stack(halves[1]),now,future
    _,last,target,_=features(train)
    prior,current,now,future=features(held)
    values=ridge(last,target,np.concatenate((current,prior)),groups,alpha=1000.)
    rec,early=np.split(values,2)
    hold=np.broadcast_to(rec[:,None],future.shape)
    trend=np.clip(hold+(rec-early)[:,None]*np.arange(1,11)[None,:,None]/5,-1,1)
    return {k:score((rec,p),(now,future),held_groups) for k,p in (
        ("causal_predicted_persistence",hold),("causal_predicted_trend",trend))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("windows","out","config"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    protocol=read_json(args.config)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("Dedicated worker CUDA allocation required")
    ds=OMGNativeVAWindowDataset(args.windows,"train",verify_other_development_payloads=False,
                                decoded_cache_shards=64)
    group=np.array([item[2] for item in ds.items])
    keys={i:(sid,sequence,int(offset)) for i,(_,offset,sid,sequence) in enumerate(ds.items)}
    provenance={"protocol":protocol,"recipe_sha256":sha(args.config),"gpu":torch.cuda.get_device_name(0),
                "torch":str(torch.__version__),"cuda":torch.version.cuda,
                "window_manifest_sha256":sha(args.windows/"window_manifest.csv"),
                "sources_sha256":{file:sha(Path(file)) for file in (
                    __file__,pilot.__file__,"models/wrappers/baseline_b2.py",
                    "configs/omg_b2_gpu_dev_v1.yaml","training/convergence_smoke.py")}}
    json_out(args.out/"provenance.json",provenance)
    for fold in protocol["inner_folds"]:
        mask=group_folds(group,seed=42)[fold-1]
        fit,held=[rows_for(ds,set(group[m]),128) for m in (~mask,mask)]
        fg,hg=group[fit],group[held]
        if set(fg)&set(hg):
            raise ValueError("Source overlap")
        output=args.out/f"fold_{fold}"
        output.mkdir()
        identities={"fit":pilot.identity(fit,keys,fg),"held":pilot.identity(held,keys,hg)}
        if fold==1:
            frozen=read_json(Path("reports/final_multiseed_comparison_v1/omg/inputs.json"))["identities"]
            if identities!={"fit":frozen["train"],"held":frozen["held"]}:
                raise ValueError("Primary fold differs from published comparison")
        json_out(output/"identities.json",identities)
        refs=pilot.references("omg",ds,ds,fit,held,fg,hg,metric_fn=score)
        refs.update(persistence(ds,fit,held,fg,hg))
        json_out(output/"references.json",refs)
        for depth in protocol["decoder_depths"]:
            pilot.fit("omg","b2","direct",ds,ds,fit,held,fg,hg,protocol["epochs"],
                      output/f"depth_{depth}",seed=protocol["seed"],
                      deadline=time.monotonic()+protocol["arm_seconds"],
                      metric_fn=score,model_optimizer_fn=partial(build,depth))
    json_out(args.out/"completion.json",{"completed_arms":4})


if __name__=="__main__":
    main()
