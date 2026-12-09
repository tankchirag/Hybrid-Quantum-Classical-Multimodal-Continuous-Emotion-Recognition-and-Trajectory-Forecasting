"""Small fixed-budget causal probes on the original OMG development training sources."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import json_out, ridge, sha, metric
from tools.diagnostics.omg_protocol_coverage import native_owners
from tools.diagnostics.final_multiseed_results import aggregate_group_effects
from training.final_multiseed import detailed_metrics

MODS=("video","audio","text")


class SmallGRU(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.sequence=nn.GRU(width,24,batch_first=True)
        self.readout=nn.Linear(24,22)

    def forward(self,x):
        return self.readout(self.sequence(x)[0][:,-1]).reshape(len(x),11,2)


def fit_gru(tokens,targets,groups,training,balanced):
    rng=np.random.default_rng(42)
    torch.manual_seed(42)
    train=tokens[training]
    center,sd=train.mean((0,1)),train.std((0,1))
    inputs=torch.from_numpy(((tokens-center)/np.maximum(sd,.001)).astype(np.float32))
    y=torch.from_numpy(targets.astype(np.float32))
    model=SmallGRU(inputs.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    _,inverse,count=np.unique(groups[training],return_inverse=True,return_counts=True)
    weight=1./count[inverse] if balanced else np.ones(len(inverse))
    weight=torch.from_numpy((weight/weight.mean()).astype(np.float32))
    ids=np.flatnonzero(training)
    losses=[]
    for _ in range(12):
        steps=[]
        for i in np.array_split(rng.permutation(len(ids)),int(np.ceil(len(ids)/32))):
            batch=ids[i]
            error=(model(inputs[batch])-y[batch]).square().mean((1,2))
            loss=(error*weight[i]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            steps.append(float(loss.detach()))
        losses.append(float(np.mean(steps)))
    with torch.inference_mode():
        pred=model(inputs[~training]).numpy()
    return (pred[:,0],pred[:,1:]),losses,sum(p.numel() for p in model.parameters())


def pool(x,mask):
    return np.column_stack([x.sum(1)/mask.sum(1,keepdims=True).clip(min=1),mask.mean(1)])


def transition_errors(pred,target,boundary=None):
    displacement=target[1][:,-1]-target[0]
    future_error=(pred[1]-target[1])**2
    change_error=((pred[1]-pred[1][:,:1])-(target[1]-target[1][:,:1]))**2
    rows={}
    for j,c in enumerate(("valence","arousal")):
        groups={"rising":displacement[:,j]>.025,"falling":displacement[:,j]<-.025,
                "stable":abs(displacement[:,j])<=.025}
        if boundary is not None:
            groups.update(boundary=boundary,no_boundary=~boundary)
        rows[c]={name:{"n":int(mask.sum()),"forecast_mse":float(future_error[mask,:,j].mean()),
                       "first_future_mse":float(change_error[mask,1:,j].mean())}
                 for name,mask in groups.items() if mask.any()}
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","windows","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    ds=OMGNativeVAWindowDataset(args.windows,"train",verify_other_development_payloads=False,
                                decoded_cache_shards=64)
    owners,prov=native_owners(args.dataset,args.windows)
    samples=list(ds)
    groups=np.array([s["metadata"]["source_id"] for s in samples])
    owner=np.stack([owners[tuple(s["metadata"][k] for k in ("source_id","sequence_id","start_index","cutoff_time"))]
                    for s in samples])
    now=np.stack([s["targets"]["recognition"][-1] for s in samples])
    future=np.stack([s["targets"]["forecast"] for s in samples])
    features={m:np.stack([s["inputs"][m] for s in samples]) for m in MODS}
    masks={m:np.stack([s["inputs"][m+"_mask"] for s in samples]) for m in MODS}
    rng=np.random.default_rng(42)
    token_blocks=[]
    mean_blocks,last_blocks,first_blocks={},[],[]
    for m in MODS:
        x,mask=features[m],masks[m]
        matrix=(rng.standard_normal((x.shape[-1],16))/np.sqrt(x.shape[-1])).astype(np.float32)
        token_blocks.extend([x@matrix,mask[...,None]])
        mean_blocks[m]=pool(x,mask)
        first_blocks.append(pool(x[:,:5],mask[:,:5]))
        last_blocks.append(pool(x[:,5:],mask[:,5:]))
    first,last=np.column_stack(first_blocks),np.column_stack(last_blocks)
    x=np.column_stack([mean_blocks[m] for m in MODS])
    tokens=np.concatenate(token_blocks,-1)
    results=[]
    for held in group_folds(groups,seed=42)[:2]:
        fit=~held
        target=now[held],future[held]
        def probe(a,z,y):
            return ridge(a[fit],y[fit],z[held],groups[fit],alpha=1000.)
        rec=probe(last,last,now)
        past=probe(last,first,now)
        h=np.arange(1,11)[None,:,None]*.5
        pred={"mean":(np.broadcast_to(now[fit].mean(0),target[0].shape),
                      np.broadcast_to(future[fit].mean((0,1)),target[1].shape)),
              "ridge":(probe(x,x,now),probe(x,x,future)),
              "predicted_current_persistence":(rec,np.broadcast_to(rec[:,None],target[1].shape)),
              "predicted_history_trend":(rec,np.clip(rec[:,None]+(rec-past)[:,None]*h/2.5,-1,1))}
        for m in MODS:
            z=mean_blocks[m]
            pred[m+"_ridge"]=(probe(z,z,now),probe(z,z,future))
        traces={}
        for balanced in (False,True):
            tag="balanced_gru" if balanced else "gru"
            pred[tag],loss,params=fit_gru(tokens,np.concatenate([now[:,None],future],1),groups,fit,balanced)
            traces[tag]={"objective":loss,"parameters":params}
        boundary=(owner[held,10:]!=owner[held,9:10]).any(1)
        scores={name:detailed_metrics(p,target,groups[held]) for name,p in pred.items()}
        paired={}
        for task in ("recognition","forecast","first_future_displacement"):
            paired[task]={ch:aggregate_group_effects(
                [scores["balanced_gru"][task][ch]["anonymous_group_mse"]],
                [scores["gru"][task][ch]["anonymous_group_mse"]]) for ch in ("valence","arousal")}
        results.append({"fit_windows":int(fit.sum()),"held_windows":int(held.sum()),
                        "fit_groups":len(set(groups[fit])),"held_groups":len(set(groups[held])),
                        "boundary_windows":int(boundary.sum()),
                        "constant_future":int((target[1]==target[1][:,:1]).all((1,2)).sum()),
                        "fit_held_target_mean":[now[fit].mean(0).tolist(),now[held].mean(0).tolist()],
                        "fit_held_target_sd":[now[fit].std(0).tolist(),now[held].std(0).tolist()],
                        "metrics":scores,"paired_balanced_minus_unbalanced":paired,"training":traces,
                        "strata":{k:transition_errors(p,target,boundary) for k,p in pred.items()}})
    audit={m:{"coverage":float(masks[m].mean()),"dim":int(features[m].shape[-1]),
              "mean_valid_feature_sd":float(features[m][masks[m]].std(0).mean())} for m in MODS}
    checkpoint=Path("/hpc/faststorage/chandrayan/thesis_source_archive/pretrained_weights/affecnet7_epoch6_acc0.6569.pth")
    json_out(args.out,{"scope":"original train only, two frozen inner development folds, seed 42",
                       "window_provenance":prov,"checkpoint_archive_sha256":sha(checkpoint) if checkpoint.is_file() else None,
                       "feature_audit":audit,"folds":results})


if __name__=="__main__":
    main()
