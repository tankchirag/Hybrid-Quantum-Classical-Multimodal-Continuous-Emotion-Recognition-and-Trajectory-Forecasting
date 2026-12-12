"""Official CASE fold data, timestamp-locked scoring, and bounded B2 pilot."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from models.wrappers.case_waveform_interface import CHANNELS
from tools.diagnostics.omg_expressive_information import ridge
from training.case_epic_recognition import recognition, select_inner_checkpoint
from training.case_guarded_waveform import build
from training.final_multiseed import metric
from training.train_case_four_method_cv import check_registration


NAME = re.compile(r"scenario_2/fold_([0-4])/(train|test)/(physiology|annotations)/sub_(\d+)_vid_(\d+)\.csv")
CONTEXT = 2000
VA = ("valence","arousal")


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    with path.open("x") as handle:
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write("\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def exact_timestamps(times, expectations):
    if times.shape!=expectations.shape or not np.array_equal(times,expectations):
        raise ValueError("Prediction timestamps do not match truth")


def pool_errors(pred,y,people):
    scores = {}
    for i,channel in enumerate(VA):
        errors = [(p,metric(pred[people==p,i],y[people==p,i])) for p in np.unique(people)]
        scores[channel] = dict(pooled=metric(pred[:,i],y[:,i]),
            participant_macro_rmse=float(np.mean([m["rmse"] for _,m in errors])),
            participant_macro_mse=float(np.mean([m["mse"] for _,m in errors])),
            people={int(p):m for p,m in errors})
    return scores


def mean_fold_rmse(folds):
    if set(folds)!=set(range(5)):
        raise ValueError("Scenario mean requires all five folds")
    return {c:float(np.mean([fold[c]["pooled"]["rmse"] for fold in folds.values()])) for c in VA}


def inspect_clip(package, files):
    def load(kind, columns):
        with package.open(files[kind]) as stream:
            df=pd.read_csv(stream)
        if tuple(df.columns)!=columns:
            raise ValueError(f"Unexpected released columns: {kind}")
        return df.to_numpy(dtype=np.float64)
    wave=load("physiology",("time",*CHANNELS))
    anno=load("annotations",("time",*VA))
    t=wave[:,0]
    target=anno[:,0]
    if np.any(np.diff(t)!=1) or np.any(np.diff(target)!=50) or not np.isfinite(anno).all():
        raise ValueError("Unexpected release clock or annotation gap")
    if np.any((anno[:,1:]<.5)|(anno[:,1:]>9.5)):
        raise ValueError("Unexpected native VA range")
    if np.any(target!=np.round(target)):
        raise ValueError("Noninteger release timestamp")
    x=wave[:,1:].astype(np.float32)
    idx=target.astype(np.int64)-int(t[0])
    finite=np.isfinite(x).all(axis=1)
    bad=np.r_[0,np.cumsum(~finite)]
    supported=(idx>=CONTEXT-1)&(idx<len(x))
    i=idx[supported]
    supported[supported]=bad[i+1]==bad[i+1-CONTEXT]
    return x,anno,idx,supported,int((~finite).sum())


def prepare(archive, mapping, fold_metadata, out, *, pilot_fold=0, inner_people=(1,7,16,24)):
    if pilot_fold not in range(5) or len(set(inner_people))!=4:
        raise ValueError("Expected one official fold and four inner participants")
    original={int(v):int(k) for k,v in read(mapping)["scenario_2"]["subjects"].items()}
    public=read(fold_metadata)["folds"]
    out.mkdir()
    with ZipFile(archive) as package:
        members=defaultdict(dict)
        for info in package.infolist():
            matched=NAME.fullmatch(info.filename)
            if matched:
                fold,split,kind,person,clip=matched.groups()
                key=(int(fold),split,original[int(person)],int(clip))
                if kind in members[key]:
                    raise ValueError(f"Duplicate stream: {key}")
                members[key][kind]=info
        groups, clips, cached, pilot = {},[],{},[]
        for key,files in sorted(members.items()):
            fold,split,person,clip=key
            if set(files)!={"physiology","annotations"}:
                raise ValueError(f"Missing stream: {key}")
            groups.setdefault((fold,split),set()).add(person)
            identity=tuple((files[t].CRC,files[t].file_size) for t in ("physiology","annotations"))
            materialize=fold==pilot_fold
            if identity not in cached or materialize:
                x,y,index,valid,missing=inspect_clip(package,files)
                cached[identity]=(len(x),len(y),int(valid.sum()),missing,float(y[:,0].min()),float(y[:,0].max()))
            samples,targets,eligible,missing,start,end=cached[identity]
            if split=="test" and (targets!=601 or eligible!=601 or start!=10000 or end!=40000 or samples!=50001):
                raise ValueError(f"Missing official test support at {key}: {cached[identity]}")
            clips.append(dict(fold=fold,split=split,participant=person,clip=clip,samples=samples,
                targets=targets,valid=eligible,rejected=targets-eligible,missing_sensor_rows=missing,
                start_ms=start,end_ms=end,stream_crc=[v[0] for v in identity]))
            if materialize:
                role="test" if split=="test" else "inner" if person in inner_people else "fit"
                positions=np.flatnonzero(valid)
                if role!="test":
                    positions=positions[::100]
                name=f"{role}_{person}_{clip}"
                np.save(out/(name+".npy"),x,allow_pickle=False)
                np.savez(out/(name+".npz"),time=y[positions,0],target=y[positions,1:],
                         index=index[positions])
                pilot.append(dict(name=name,role=role,participant=person,clip=clip,windows=len(positions),
                                  waveform_sha256=sha(out/(name+".npy")),key_sha256=sha(out/(name+".npz"))))
        for fold in range(5):
            for split in ("train","test"):
                people=groups[fold,split]
                assert sorted(people)==public[str(fold)][split]["participants"]
                expected={(person,video) for person in people for video in read(mapping)["scenario_2"]["videos"].values()}
                assert {(p,v) for f,s,p,v in members if f==fold and s==split}==expected
    if not set(inner_people) <= groups[pilot_fold,"train"]:
        raise ValueError("Inner participants must belong to official training")
    save(out/"manifest.json",dict(release_sha256=sha(archive),id_map_sha256=sha(mapping),
        materialized_fold=pilot_fold,inner_people=list(inner_people),
        decoded_unique_stream_pairs=len(cached),folds=public,clips=clips,pilot=pilot,
        clock_ms={"physiology":1,"annotations":50},context_ms=CONTEXT))


class WaveDataset:
    def __init__(self, prep, manifest, role):
        self.items=[]
        self.wave={}
        for record in manifest["pilot"]:
            if record["role"]!=role:
                continue
            name=record["name"]
            self.wave[name]=np.load(prep/(name+".npy"),mmap_mode="r")
            with np.load(prep/(name+".npz"),allow_pickle=False) as data:
                self.items.extend((name,record["participant"],int(t),int(i),y)
                    for t,i,y in zip(data["time"],data["index"],data["target"],strict=True))
    def __len__(self):
        return len(self.items)
    def batch(self, ids):
        windows, y, people, times, names=[],[],[],[],[]
        for j in ids:
            name,p,t,i,target=self.items[j]
            windows.append(self.wave[name][i+1-CONTEXT:i+1].reshape(4,500,8))
            y.append(target)
            people.append(p)
            times.append(t)
            names.append(name)
        return np.stack(windows),np.stack(y),np.array(people),np.array(times),names


def batches(dataset, size, order=None):
    if order is None:
        order=np.arange(len(dataset))
    for start in range(0,len(order),size):
        yield dataset.batch(order[start:start+size])


def features(wave):
    return np.concatenate((wave.mean((1,2)),wave.std((1,2)),wave[:,-1,-1],
                           wave.mean(2)[:,-1]-wave.mean(2)[:,0]),axis=1)


def model_batch(model,wave,center,scale,device):
    wave=torch.as_tensor(wave,device=device)
    norm=(wave-center)/scale
    return recognition(model,{name:norm[...,i].contiguous() for i,name in enumerate(CHANNELS)})


def run_train(prep,out,config):
    manifest=read(prep/"manifest.json")
    fit=WaveDataset(prep,manifest,"fit")
    inner=WaveDataset(prep,manifest,"inner")
    assert set(x[1] for x in fit.items).isdisjoint(x[1] for x in inner.items)
    device=torch.device("cuda")
    torch.manual_seed(config["seed"])
    if manifest.get("materialized_fold",0)!=config.get("fold",0):
        raise ValueError("Prepared and training folds differ")
    model,opt,_=build(config["seed"],"case",config.get("method","b2"),None,device,None)
    check_registration(model,opt)
    fit_values=np.concatenate([wave[:,:,-1] for wave,*_ in batches(fit,64)]).astype(np.float64)
    center=fit_values.mean((0,1))
    scale=np.maximum(fit_values.std((0,1)),1e-6)
    mean=torch.as_tensor(center,dtype=torch.float32,device=device)
    sd=torch.as_tensor(scale,dtype=torch.float32,device=device)
    curves,selection={},{}
    started=time.monotonic()
    for epoch in range(1,config["epochs"]+1):
        train_losses=[]
        model.train()
        order=np.random.default_rng(config["seed"]+epoch).permutation(len(fit))
        for wave,y,*_ in batches(fit,config["batch_size"],order):
            opt.zero_grad(set_to_none=True)
            out_y=model_batch(model,wave,mean,sd,device)
            loss=(out_y-torch.as_tensor((y-5)/4.5,dtype=torch.float32,device=device)).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation=[(model_batch(model,x,mean,sd,device).cpu().numpy()*4.5+5,y,p)
                        for x,y,p,*_ in batches(inner,config["batch_size"])]
        scores=pool_errors(*(np.concatenate(v) for v in zip(*validation,strict=True)))
        selection[epoch]=sum(scores[c]["participant_macro_mse"] for c in VA)
        curves[epoch]=dict(train_loss=float(np.mean(train_losses)),inner=scores,selection=selection[epoch],
                           steps=len(train_losses))
        row=out/f"epoch_{epoch}.pt"
        torch.save(model.state_dict(),row)
        print(epoch,curves[epoch]["train_loss"],selection[epoch],flush=True)
    epoch=select_inner_checkpoint(selection)
    check_registration(model,opt)
    save(out/"lock.json",dict(epoch=epoch,selected_sha256=sha(out/f"epoch_{epoch}.pt"),
        config=config,preparation_manifest_sha256=sha(prep/"manifest.json"),center=center.tolist(),scale=scale.tolist(),
        fit_windows=len(fit),inner_windows=len(inner),curves=curves,
        parameter_count=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name(0),
        seconds=time.monotonic()-started))


def evaluate(prep,trained,out,config):
    manifest=read(prep/"manifest.json")
    locked=read(trained/"lock.json")
    if locked["config"]!=config or locked["preparation_manifest_sha256"]!=sha(prep/"manifest.json"):
        raise ValueError("Invalid locked checkpoint provenance")
    weights=trained/f"epoch_{locked['epoch']}.pt"
    if sha(weights)!=locked["selected_sha256"]:
        raise ValueError("Checkpoint SHA differs")
    device=torch.device("cuda")
    model,_,_=build(config["seed"],"case",config.get("method","b2"),None,device,None)
    model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    model.eval()
    center=torch.tensor(locked["center"],dtype=torch.float32,device=device)
    scale=torch.tensor(locked["scale"],dtype=torch.float32,device=device)
    fit=WaveDataset(prep,manifest,"fit")
    test=WaveDataset(prep,manifest,"test")
    if len(test)!=48*config["test_points_per_clip"] or not set(x[1] for x in fit.items).isdisjoint(x[1] for x in test.items):
        raise ValueError("Official fold coverage or participant isolation failed")
    fit_rows=[(features(w),y,p) for w,y,p,*_ in batches(fit,64)]
    train_x,train_y,train_people=map(np.concatenate,zip(*fit_rows,strict=True))
    predicted,y,people,test_x,keys=[],[],[],[],[]
    with torch.inference_mode():
        for w,t,p,times,names in batches(test,config["batch_size"]):
            predicted.append(model_batch(model,w,center,scale,device).cpu().numpy()*4.5+5)
            y.append(t)
            people.append(p)
            test_x.append(features(w))
            keys.extend(zip(names,map(int,times),strict=True))
    official_keys=[(x[0],x[2]) for x in test.items]
    if keys!=official_keys or len(set(keys))!=len(keys):
        raise ValueError("Missing or repeated official keys")
    exact_timestamps(np.array([t for _,t in keys]),np.array([t for _,t in official_keys]))
    target=np.concatenate(y)
    p=np.concatenate(people)
    x=np.concatenate(test_x)
    eda=np.arange(2,32,8)
    estimates={config.get("method","b2"):np.concatenate(predicted),"mean":np.broadcast_to(train_y.mean(0),target.shape),
               "eda_ridge":ridge(train_x[:,eda],train_y,x[:,eda],train_people,alpha=100),
               "all_ridge":ridge(train_x,train_y,x,train_people,alpha=100)}
    np.savez(out/"predictions_private.npz",truth=target,participants=p,keys=np.asarray(keys),**estimates)
    save(out/"metrics.json",{name:pool_errors(pred,target,p) for name,pred in estimates.items()})
    save(out/"receipt.json",dict(official_keys=len(keys),selected_sha256=locked["selected_sha256"],
        key_hash=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),fold=config.get("fold",0),seed=config["seed"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","train","evaluate"))
    for name in ("prepared","archive","mapping","metadata","out","config","trained"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--fold",type=int,default=0)
    parser.add_argument("--inner-people",type=int,nargs=4,default=(1,7,16,24))
    parser.add_argument("--method",choices=("b1","b2","b3","qsal"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=="prepare":
        prepare(args.archive,args.mapping,args.metadata,args.out,pilot_fold=args.fold,inner_people=args.inner_people)
    else:
        args.out.mkdir()
        config=read(args.config)
        if args.method:
            config.update(method=args.method,fold=args.fold,inner_original_case_ids=args.inner_people)
        if args.stage=="train":
            run_train(args.prepared,args.out,config)
        else:
            evaluate(args.prepared,args.trained,args.out,config)


if __name__=="__main__":
    main()
