"""Capacity-matched CASE waveform intervention on the guarded nominal schedule."""
import argparse
import csv
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from datasets.adapters.case_training_adapter import CaseTrainingAdapter
from models.wrappers.case_waveform_interface import CHANNELS, make_waveform_model
from tools.diagnostics.case_raw_representation import DEVELOPMENT, MAIN, OFFSET, SCALE, allowed_raw, history, sequence_boundaries
from tools.diagnostics.omg_expressive_information import json_out, read_json, ridge, sha
from tools.diagnostics.omg_signal_probe import transition_errors
from training import convergence_pilot as pilot
from training.base_training_script import to_namespace
from training.final_multiseed import detailed_metrics
from training.train_case_four_method_cv import build_configuration


def support(times,ticks,lo):
    grid=ticks[:,None]-np.arange(499,-1,-1)
    ix=np.searchsorted(times,grid,side="right")-1
    safe=ix.clip(min=0)
    valid=((ix>=0)&(times[safe]>ticks[:,None]-500)&(times[safe]>=lo)
           &(times[safe]<=grid)&(grid-times[safe]<=10)).all(1)
    return safe,valid


def gather(root,guard,count):
    order=root/"metadata/seqs_order.txt"
    duration=root/"metadata/videos_duration.txt"
    with order.open() as stream:
        first=stream.readline().split("\t",25)[:25]
        if [x.strip().strip('"') for x in first]!=[f"seq_sub{i}" for i in DEVELOPMENT]:
            raise ValueError("Unexpected CASE schedule column ordering")
    seq=np.loadtxt(order,delimiter="\t",quotechar='"',skiprows=1,usecols=range(25),dtype=str)
    with duration.open(newline="") as stream:
        durations={r["video_name"]:float(r["video_duration"]) for r in csv.DictReader(stream,delimiter="\t")}
    result=[]
    hashes={p.name:sha(p) for p in (order,duration)}
    for sub in DEVELOPMENT:
        paths=[allowed_raw(root,sub,s) for s in ("physiological","annotations")]
        daq,js=[np.loadtxt(p,ndmin=2) for p in paths]
        for x,cols in ((daq,9),(js,3)):
            if x.shape[1]!=cols or not np.isfinite(x).all() or np.any(np.diff(x[:,0])<=0):
                raise ValueError(f"Invalid CASE stream {sub}")
            x[:,0]*=1000
        order_sub=list(seq[:,sub-1])
        a=list(sequence_boundaries(order_sub,durations,1))
        b=list(sequence_boundaries(order_sub,durations,50))
        for (video,start,end),(label_video,ls,le) in zip(a,b,strict=True):
            if video!=label_video:
                raise ValueError("Inconsistent schedule")
            if video not in MAIN:
                continue
            lo,hi=max(start,ls)+guard,min(end,le)-guard
            ticks=np.arange(np.ceil((lo+500)/500)*500,hi+1,500)
            idx,valid=support(daq[:,0],ticks,lo)
            ji=np.searchsorted(js[:,0],ticks,side="right")-1
            jv=(ji>=0)&(js[ji,0]>=lo)&(ticks-js[ji,0]<=250)
            labels=(js[ji,1:]/26225).astype(np.float32)
            candidates=[i for i in range(124,len(ticks)-20,10)
                        if valid[i-124:i+1].all() and jv[i:i+21].all()]
            if len(candidates)<count:
                raise ValueError(f"Insufficient shared windows for {sub}/{video}")
            for j in np.linspace(0,len(candidates)-1,count,dtype=int):
                i=candidates[j]
                frames=(daq[idx[i-124:i+1],1:]*SCALE+OFFSET).astype(np.float32)
                result.append(((sub,video,int(ticks[i])),frames,labels[i],labels[i+1:i+21]))
        hashes.update({p.name:sha(p) for p in paths})
        print("prepared",sub,flush=True)
    return result,hashes


class View:
    def __init__(self,rows,scale,waveform):
        self.rows=rows
        self.center,self.sd=scale
        self.waveform=waveform
        self.adapter=CaseTrainingAdapter()

    def __getitem__(self,i):
        key,data,now,future=self.rows[i]
        wave=(data[-120:]-self.center)/self.sd
        if not self.waveform:
            wave=np.broadcast_to(wave[:,-1:],wave.shape)
        item=self.adapter({"X":np.zeros((120,8),dtype=np.float32),
                           "label_history":np.broadcast_to(now,(120,2)),
                           "y":future,"target_names":("valence","arousal"),"metadata":{"key":key}})
        item["modalities"]={m:torch.from_numpy(np.ascontiguousarray(wave[:,:,j],dtype=np.float32)) for j,m in enumerate(CHANNELS)}
        return item


def scaler(rows, training):
    # Both arms use the same train-only endpoint moments.
    x=np.concatenate([rows[i][1][-120:,-1] for i in training]).astype(np.float64)
    return x.mean(0),np.maximum(x.std(0),1e-6)


def build(seed,domain,method,batch,device,info):
    cfg=build_configuration(method,{"fold_root":"raw_in_memory"},
                            SimpleNamespace(batch_size=8,epochs=3,clip=.5,lr=.0001,
                                            weight_decay=.0001,seed=seed,fold=1))
    model=make_waveform_model(method,to_namespace(cfg)).to(device)
    if len(model.temporal_model.decoder.layers)!=4:
        raise ValueError("Reference decoder must have four blocks")
    return model,torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001),.5


def score(pred,truth,groups):
    value=detailed_metrics(pred,truth,groups)
    for c,stats in transition_errors(pred,truth).items():
        value["forecast"][c]["direction_strata"]=stats
    return value


def baselines(rows,fit,held,groups):
    x=np.stack([history(r[1][-120:,-1]) for r in rows])
    earlier=np.stack([history(r[1][:120,-1]) for r in rows])
    now=np.stack([r[2] for r in rows])
    future=np.stack([r[3] for r in rows])
    target=now[held],future[held]
    def regress(z,y):
        return ridge(x[fit],y[fit],z,groups[fit],alpha=100.)
    rec=regress(x[held],now)
    prev=regress(earlier[held],now)
    hold=np.broadcast_to(rec[:,None],target[1].shape)
    trend=np.clip(hold+(rec-prev)[:,None]*np.arange(1,21)[None,:,None]/5,-1,1)
    return {name:score(pred,target,groups[held]) for name,pred in {
        "mean":(np.broadcast_to(now[fit].mean(0),target[0].shape),
                np.broadcast_to(future[fit].mean((0,1)),target[1].shape)),
        "ridge":(rec,regress(x[held],future)),
        "causal_predicted_persistence":(rec,hold),"causal_predicted_trend":(rec,trend)}.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","out","config"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    protocol=read_json(args.config)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("GPU worker allocation required")
    rows,hashes=gather(args.raw.resolve(strict=True),protocol["guard_ms"],protocol["windows_per_video"])
    keys={i:r[0] for i,r in enumerate(rows)}
    groups=np.array([r[0][0] for r in rows])
    fit=np.flatnonzero(groups>=6)
    held=np.flatnonzero(groups<=5)
    scale=scaler(rows,fit)
    json_out(args.out/"provenance.json",{"recipe":protocol,"recipe_sha256":sha(args.config),
        "sources_sha256":hashes,"implementation_sha256":sha(Path(__file__)),
        "runner_sha256":sha(Path(pilot.__file__)),"gpu":torch.cuda.get_device_name(0),
        "torch":str(torch.__version__),"scale":[p.tolist() for p in scale],
        "fit":pilot.identity(fit,keys,groups[fit]),"held":pilot.identity(held,keys,groups[held])})
    json_out(args.out/"references.json",baselines(rows,fit,held,groups))
    for seed in protocol["seeds"]:
        for name in ("endpoint","waveform"):
            view=View(rows,scale,name=="waveform")
            pilot.fit("case","b2","direct",view,view,fit,held,groups[fit],groups[held],3,
                      args.out/f"{name}_{seed}",seed=seed,deadline=time.monotonic()+240,
                      metric_fn=score,model_optimizer_fn=partial(build,seed))
    json_out(args.out/"completion.json",{"arms":4})


if __name__=="__main__":
    main()
