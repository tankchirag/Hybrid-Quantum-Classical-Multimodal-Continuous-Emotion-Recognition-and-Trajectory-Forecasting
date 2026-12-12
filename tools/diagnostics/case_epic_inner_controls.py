"""Score matched training-side ridge and time-shifted physiology controls."""
import argparse
from pathlib import Path

import numpy as np
import torch

from training.case_epic_official import (
    WaveDataset, batches, build, features, model_batch, pool_errors, read, ridge, save, sha,
)


def score(minibatches):
    return {c: v["pooled"] for c,v in pool_errors(*minibatches).items()}


def controls(run, out):
    prepared = run / "development"
    manifest = read(prepared/"manifest.json")
    if manifest["materialized_fold"] != 1 or any(row["role"] not in ("fit","inner") for row in manifest["pilot"]):
        raise ValueError("Expected fold-one training-side data only")
    fit = WaveDataset(prepared, manifest, "fit")
    inner = WaveDataset(prepared, manifest, "inner")
    names = np.array([x[0] for x in inner.items])
    shift = np.arange(len(inner))
    for name in np.unique(names):
        ix = np.flatnonzero(names==name)
        if len(ix)<20:
            raise ValueError("Clip too short for the specified 10-anchor shift")
        shift[ix] = np.roll(ix, 10)
    output = {}
    train_x,train_y,train_people = map(np.concatenate,zip(*[(features(w),y,p)
                                             for w,y,p,*_ in batches(fit,64)],strict=True))
    valid_x,valid_y,valid_people = map(np.concatenate,zip(*[(features(w),y,p)
                                             for w,y,p,*_ in batches(inner,64)],strict=True))
    eda = np.arange(2,32,8)
    baseline = {"mean":np.broadcast_to(train_y.mean(0),valid_y.shape),
                "all_ridge":ridge(train_x,train_y,valid_x,train_people),
                "eda_ridge":ridge(train_x[:,eda],train_y,valid_x[:,eda],train_people)}
    output["baselines"] = {name:score((pred,valid_y,valid_people)) for name,pred in baseline.items()}
    for method in ("b1","b2","b3","qsal"):
        directory = run / f"dev_{method}_dense_42"
        source = read(directory/"result.json")
        checkpoint = directory/"selected.pt"
        if sha(checkpoint) != source["checkpoint_sha256"] or sha(prepared/"manifest.json") != source["prep_manifest_sha256"]:
            raise ValueError("Checkpoint or development manifest changed")
        device = torch.device("cuda")
        model,_,_ = build(42,"case",method,None,device,None)
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        model.eval()
        center = torch.tensor(source["center"],dtype=torch.float32,device=device)
        scale = torch.tensor(source["scale"],dtype=torch.float32,device=device)
        with torch.inference_mode():
            aligned = np.concatenate([model_batch(model,w,center,scale,device).cpu().numpy()*4.5+5
                                      for w,*_ in batches(inner,24)])
        historical_dir = run / f"train_f1_{method}"
        historical = read(historical_dir / "lock.json")
        historical_weight = historical_dir / f"epoch_{historical['epoch']}.pt"
        if sha(historical_weight) != historical["selected_sha256"]:
            raise ValueError("Historical selected weights changed")
        model.load_state_dict(torch.load(historical_weight,map_location=device,weights_only=True))
        old_center = torch.tensor(historical["center"],dtype=torch.float32,device=device)
        old_scale = torch.tensor(historical["scale"],dtype=torch.float32,device=device)
        with torch.inference_mode():
            original = np.concatenate([model_batch(model,w,old_center,old_scale,device).cpu().numpy()*4.5+5
                                       for w,*_ in batches(inner,24)])
        output[method] = dict(historical_selected_epoch=historical["epoch"],
                              historical_on_dense_inner=score((original,valid_y,valid_people)),
                              aligned=score((aligned,valid_y,valid_people)),
                              shifted=score((aligned[shift],valid_y,valid_people)),
                              prediction_rms_shift=float(np.mean((aligned-aligned[shift])**2)**.5))
    save(out,output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    controls(args.run,args.out)
