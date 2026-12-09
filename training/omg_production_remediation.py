"""Bounded train-source-only training with the production OMG wrappers."""
import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import yaml

from datasets.adapters.omg_training_batch import omg_training_collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from evaluation.evaluate_omg_checkpoints import MODELS, ns
from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import MODS, CHANNELS, csv_out, json_out, ridge, score, sha, Split
from tools.diagnostics.omg_protocol_coverage import native_owners
from training.losses import ccc_loss
from training.omg_optimizer_safety import initialize_model_parameters, assert_optimizer_complete

ARMS = ("legacy_ccc", "direct", "delta", "residual", "recognition", "balanced", "zero_mask")


def predictor_inputs(batch):
    return {key: batch[key] for key in ("modalities", "modality_masks")}


def va_pair(outputs):
    return tuple(torch.stack([outputs[task]["continuous"][c] for c in CHANNELS], dim=-1)
                 for task in ("recognition", "forecasting"))


def va_targets(batch):
    return tuple(torch.stack([batch[task]["continuous"][c] for c in CHANNELS], dim=-1)
                 for task in ("recognition_targets", "forecast_targets"))


class AnchoredForecast(nn.Module):
    """Reuse the production decoder and readout as a zero-initialized residual head."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        for c in CHANNELS:
            last = base.forecasting_head.continuous_heads[c][-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, inputs):
        rec, change = va_pair(self.base(inputs))
        return rec, rec[:, None]+change


def forward(model, batch):
    result = model(predictor_inputs(batch))
    return result if isinstance(result, tuple) else va_pair(result)


def objective(pred, target, arm, weight=None, delta_weight=1.):
    r, f = pred
    y, z = target
    if arm == "legacy_ccc":
        return sum(ccc_loss(p[..., j], t[..., j]) + .2*(p[..., j]-t[..., j]).square().mean()
                   for p, t in zip(pred, target, strict=True) for j in range(len(CHANNELS)))
    def reduce(errors):
        values = errors.reshape(len(r), -1).mean(1)
        return values.mean() if weight is None else (values*weight).mean()
    recognition = reduce((r-y).square())
    if arm == "recognition":
        return recognition
    level = reduce((f-z).square())
    if arm in {"delta","residual"}:
        # Keep supervision anchored to predictions at inference; observed VA is loss-side only.
        change_error = (f-r[:, None])-(z-y[:, None])
        return recognition+level+delta_weight*reduce(change_error.square())
    return recognition+level


def make_loader(ds, rows, size, seed=None):
    rng = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(Subset(ds, list(rows)), batch_size=size, shuffle=seed is not None,
                      generator=rng, collate_fn=omg_training_collate, num_workers=0)


def materialize(method, cfg, batch, arm, device="cpu"):
    model = MODELS[method](ns(cfg)).to(device)
    if model.history_enabled:
        raise ValueError("Privileged VA history is forbidden")
    initialize_model_parameters(model, predictor_inputs(batch))
    if arm == "residual":
        model = AnchoredForecast(model)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    coverage = assert_optimizer_complete(model, optimizer)
    return model, optimizer, coverage


def config_for(config_root, method, arm, recipe):
    file = config_root / f"omg_{method}_gpu_dev_v1.yaml"
    cfg = yaml.safe_load(file.read_text())
    if (cfg["history"]["enabled"] or cfg["history_encoder"]["enabled"]
            or cfg["dataset"]["test_split"] is not None
            or cfg["model"]["feature_input_mode"] != "pretrained_cached"):
        raise ValueError("Expected cached H0 production configuration")
    cfg["optimizer"]["lr"] = recipe["lr"]
    if arm == "zero_mask":
        cfg["model"]["missing_observation_encoding"] = "zero"
    return cfg, sha(file)


def copy_batch(batch, device):
    return {**batch,
            **{name: {k: v.to(device) for k,v in batch[name].items()} for name in ("modalities","modality_masks")},
            **{task: {**batch[task], "continuous": {k:v.to(device) for k,v in batch[task]["continuous"].items()}}
               for task in ("recognition_targets","forecast_targets")}}


def rows_for(ds, groups, cap):
    chosen = []
    for group in sorted(groups):
        idx = [i for i, (_, _, sid, _) in enumerate(ds.items) if sid == group]
        chosen.extend(idx[j] for j in np.linspace(0,len(idx)-1,min(cap,len(idx)),dtype=int))
    return chosen


def evaluate(model, loader, owners, device):
    model.eval()
    keys, rec, fut, now, future, masks, support = [], [], [], [], [], [], []
    batch_ccc = []
    with torch.inference_mode():
        for data in loader:
            batch = copy_batch(data, device)
            p, t = forward(model,batch), va_targets(batch)
            if not all(torch.isfinite(x).all() for x in p):
                raise ValueError("Nonfinite predictions")
            batch_ccc.append([len(p[0]), float(objective(p,t,"legacy_ccc").cpu())])
            for seq in data["metadata"]:
                key = (seq["source_id"],seq["sequence_id"],seq["start_index"],seq["cutoff_time"])
                keys.append(key)
                support.append(owners[key])
            rec.append(p[0].cpu().numpy()); fut.append(p[1].cpu().numpy())
            now.append(t[0].cpu().numpy()); future.append(t[1].cpu().numpy())
            masks.append(np.stack([data["modality_masks"][m].numpy() for m in MODS],1))
    data = Split(keys,np.array([k[0] for k in keys]),np.concatenate(now),np.concatenate(future),
                 np.stack(support),{}, {},np.concatenate(masks))
    pred = np.concatenate(rec), np.concatenate(fut)
    return data,pred,float(np.mean([b[1] for b in batch_ccc])),float(np.average(
        [b[1] for b in batch_ccc],weights=[b[0] for b in batch_ccc]))


def select_global(pooled, arm):
    tasks = {"recognition"} if arm == "recognition" else {"recognition", "forecast"}
    return float(sum(row["source_macro_mse"] for row in pooled if row["task"] in tasks))


def overfit(method, cfg, batch, recipe):
    torch.manual_seed(recipe["seed"])
    model,opt,coverage = materialize(method,cfg,batch,"direct")
    original = {name:p.detach().clone() for name,p in model.named_parameters()}
    circuit = [name for name in original if name.endswith((".theta",".phi"))]
    model.eval()
    with torch.no_grad():
        prediction = forward(model,batch)
        initial = float(objective(prediction,va_targets(batch),"direct"))
        changed = dict(batch)
        changed["modalities"] = {m:torch.where(batch["modality_masks"][m][...,None],batch["modalities"][m],
                                                torch.full_like(batch["modalities"][m],11.))
                                 for m in MODS}
        for a,b in zip(prediction,forward(model,changed),strict=True):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
    grads = {}
    model.train()
    for _ in range(recipe["overfit_steps"]):
        opt.zero_grad(set_to_none=True)
        objective(forward(model,batch),va_targets(batch),"direct").backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite production gradient")
        for name,p in model.named_parameters():
            if p.grad is not None:
                grads[name] = max(grads.get(name,0.),float(p.grad.norm()))
        opt.step()
        assert_optimizer_complete(model,opt)
    model.eval()
    with torch.no_grad():
        final = float(objective(forward(model,batch),va_targets(batch),"direct"))
    diffs = {name:float((p.detach()-original[name]).abs().max()) for name,p in model.named_parameters()}
    if not np.isfinite(final) or final >= initial or any(diffs[k] <= 0 or grads.get(k,0) <= 0 for k in circuit):
        raise ValueError(f"{method}: production overfit or quantum update check failed")
    return {
        "parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer":coverage,"initial_mse_sum":initial,"final_mse_sum":final,
        "max_observed_gradient_by_component":{prefix:max([v for k,v in grads.items() if k.startswith(prefix+".")],default=0.)
            for prefix in ("extractors","fusion","temporal_model","recognition_head","forecasting_head")},
        "updated_tensor_count":sum(v>0 for v in diffs.values()),
        "circuit_gradient_and_update":{name:{"max_gradient_norm":grads[name],"max_parameter_update":diffs[name]}
                                        for name in circuit},
        "missing_finite_values_invariance":True, "history_targets_passed_to_predictor":False,
        "backbone_contract":"offline cached embeddings; no pretrained backbone in optimizer", "updates":recipe["overfit_steps"],
    }


def summarize_epoch(model, loader, owners, device):
    data,pred,batch_unweighted,batch_weighted = evaluate(model,loader,owners,device)
    summaries, horizons, groups, strata = score(data,{"model":pred})
    global_ccc_objective = sum(1-(r["ccc"] or 0.)+.2*r["mse"] for r in summaries
                               if r["task"] in ("recognition","forecast"))
    return data,pred,summaries,horizons,groups,strata,{
        "batch_unweighted_legacy_ccc_loss":batch_unweighted,
        "batch_sample_weighted_legacy_ccc_loss":batch_weighted,
        "whole_split_legacy_formula":global_ccc_objective,
    }


def run_arm(method, arm, cfg, recipe, ds, fit, inner, owners, device, save_dir=None, *, on_selected=None):
    torch.manual_seed(recipe["seed"])
    loader = make_loader(ds,fit,recipe["batch_size"],recipe["seed"])
    initial = copy_batch(next(iter(loader)),device)
    model,opt,coverage = materialize(method,cfg,initial,arm,device)
    counts = {}
    for i in fit:
        sid = ds.items[i][2]
        counts[sid] = counts.get(sid,0)+1
    norm = len(fit)/len(counts)
    curves, details = [], []
    best = None
    for epoch in range(1,recipe["epochs"]+1):
        model.train()
        step_norm = []
        weighted_loss = 0.
        samples = 0
        for raw in make_loader(ds,fit,recipe["batch_size"],recipe["seed"]+epoch):
            batch = copy_batch(raw,device)
            opt.zero_grad(set_to_none=True)
            weight = torch.tensor([norm/counts[m["source_id"]] for m in raw["metadata"]],device=device) if arm == "balanced" else None
            loss = objective(forward(model,batch),va_targets(batch),arm,weight,recipe["delta_weight"])
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(grad):
                raise ValueError("Nonfinite training gradient")
            opt.step()
            step_norm.append(float(grad))
            weighted_loss += float(loss.detach())*len(raw["metadata"])
            samples += len(raw["metadata"])
        assert_optimizer_complete(model,opt)
        _,_,tr,_,_,_,tr_loss = summarize_epoch(model,make_loader(ds,fit,recipe["batch_size"]),owners,device)
        val,pred,va,h,g,s,va_loss = summarize_epoch(model,make_loader(ds,inner,recipe["batch_size"]),owners,device)
        value = select_global(va,arm)
        curves.append({
            "method":method,"arm":arm,"epoch":epoch,"selected_objective":value,
            "train_step_objective_mean_weighted_by_batch_size":weighted_loss/samples,
            "gradient_norm_mean":float(np.mean(step_norm)),"gradient_norm_max":max(step_norm),
            "train_validation_mse_gap":{f"{v['task']}_{v['channel']}":v["mse"]-t["mse"] for t,v in zip(tr,va,strict=True)},
            "train":tr,"inner_validation":va,"train_ccc_loss_aggregation":tr_loss,"inner_ccc_loss_aggregation":va_loss,
        })
        if best is None or value < best[0]:
            best = (value,epoch)
            details = [va,h,g,s]
            if on_selected is not None:
                on_selected(epoch,model,val,pred)
            if save_dir is not None:
                torch.save({"model":model.state_dict(),"method":method,"arm":arm,"epoch":epoch,
                            "criterion":value}, save_dir/"best.pt")
    if arm == "recognition":
        # The forecast head is unsupervised in this treatment. Preserve validation diagnostics
        # only for outputs under supervision when comparing performance.
        details = [[r for r in table if r["task"] == "recognition"] for table in details]
    return {"method":method,"arm":arm,"selected_epoch":best[1],"criterion":best[0],
            "criterion_definition":"sum of global source-macro VA MSE over supervised tasks",
            "interpretable_forecast":arm!="recognition","optimizer":coverage,
            "elapsed_device":device}, curves, details


def ridge_refs(ds,fit,inner,owners,device):
    def collect(indices):
        keys,r,f,masks,blocks,ow = [],[],[],[],[],[]
        for batch in make_loader(ds,indices,8):
            now,fut = va_targets(batch)
            r.append(now.numpy()); f.append(fut.numpy())
            obs = np.stack([batch["modality_masks"][m].numpy() for m in MODS],1)
            masks.append(obs)
            blocks.append(np.concatenate([batch["modalities"][m].numpy().sum(1)/obs[:,j].sum(1,keepdims=True)
                                          for j,m in enumerate(MODS)],1))
            for meta in batch["metadata"]:
                key = (meta["source_id"],meta["sequence_id"],meta["start_index"],meta["cutoff_time"])
                keys.append(key); ow.append(owners[key])
        return Split(keys,np.array([k[0] for k in keys]),np.concatenate(r),np.concatenate(f),
                     np.stack(ow),{"all":np.concatenate(blocks)}, {},np.concatenate(masks))
    train,val = collect(fit),collect(inner)
    x,z = train.features["all"],val.features["all"]
    rec = ridge(x,train.rec,z,train.source,alpha=1000.)
    future = ridge(x,train.future,z,train.source,alpha=1000.)
    mean = (np.broadcast_to(train.rec.mean(0),val.rec.shape),
            np.broadcast_to(train.future.mean((0,1)),val.future.shape))
    pred = {"train_mean":mean,"train_ridge":(rec,future),
            "ridge_recognition_hold":(rec,np.broadcast_to(rec[:,None],val.future.shape))}
    return score(val,pred)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.device == "cuda" and (not args.save_checkpoints or not torch.cuda.is_available()):
        raise RuntimeError("CUDA requires an approved allocation and a new private checkpoint directory")
    if args.device == "cpu" and args.save_checkpoints:
        raise ValueError("CPU development runs do not emit model weights")
    recipe = yaml.safe_load(args.recipe.read_text())
    torch.set_num_threads(1)
    ds = OMGNativeVAWindowDataset(
        args.window_dir,"train",verify_hashes=True,verify_other_development_payloads=False,
        decoded_cache_shards=recipe.get("decoded_cache_shards",1),
    )
    groups = np.array([item[2] for item in ds.items])
    inner_mask = group_folds(groups, seed=recipe.get("split_seed",recipe["seed"]))[0]
    fit_groups, inner_groups = set(groups[~inner_mask]),set(groups[inner_mask])
    fit = rows_for(ds,fit_groups,recipe["max_windows_per_source"])
    inner = rows_for(ds,inner_groups,recipe["max_windows_per_source"])
    owners, provenance = native_owners(args.dataset_root,args.window_dir)
    args.out.mkdir(parents=True,exist_ok=False)
    summary,audits,curves = [],{},[]
    outputs = [[],[],[],[]]
    refs = ridge_refs(ds,fit,inner,owners,args.device)
    for dest,table in zip(outputs,refs,strict=True):
        dest.extend({"architecture":"reference","arm":"train_fitted",**r} for r in table)
    methods = args.methods or list(MODELS)
    for method in methods:
        arms = args.arms or recipe["arms"][method]
        for arm in arms:
            cfg, cfg_sha = config_for(args.config_root,method,arm,recipe)
            if method not in audits:
                batch = copy_batch(next(iter(make_loader(ds,fit[:8],8))),args.device)
                audits[method] = overfit(method,cfg,batch,recipe)
            started = time.monotonic()
            arm_dir = args.out/f"{method}_{arm}"
            if args.save_checkpoints:
                arm_dir.mkdir()
            result, records, best = run_arm(method,arm,cfg,recipe,ds,fit,inner,owners,args.device,
                                             arm_dir if args.save_checkpoints else None)
            summary.append({**result,"source_config_sha256":cfg_sha,"elapsed_seconds":time.monotonic()-started})
            curves.extend(records)
            for dest,table in zip(outputs,best,strict=True):
                dest.extend({"architecture":method,"arm":arm,**r} for r in table)
            print(method,arm,result["criterion"],flush=True)
    json_out(args.out/"production_optimizer_audit.json",audits)
    json_out(args.out/"learning_curves.json",curves)
    json_out(args.out/"experiment_provenance.json",{
        "git_revision":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "runner_sha256":sha(Path(__file__)), "protocol":provenance,"recipe":recipe,"recipe_sha256":sha(args.recipe),
        "training_sources":len(fit_groups),"inner_validation_sources":len(inner_groups),
        "training_windows":len(fit),"inner_validation_windows":len(inner),
        "deterministic":"manual seeds, deterministic data order, one CPU thread",
        "outer_validation_used":False,"arms":summary,
    })
    for name,table in zip(("selected_metrics","horizons","anonymous_source_metrics","transition_strata"),outputs,strict=True):
        csv_out(args.out/f"{name}.csv",table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config-root","dataset-root","window-dir","recipe","out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--methods",choices=MODELS,nargs="+")
    parser.add_argument("--arms",choices=ARMS,nargs="+")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--save-checkpoints",action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
