"""Private, source-exclusive sustained fits of the existing production models."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from datasets.loaders.collate import collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_information import json_out, ridge, metric, sha
from training.convergence_smoke import case_data, model_inputs, model_optimizer, split_omg, to_device
from training.omg_optimizer_safety import assert_optimizer_complete
from training.omg_production_remediation import AnchoredForecast, make_loader, objective, rows_for, va_pair, va_targets

METHODS = ("b1", "b2", "b3", "qsal")
DEVICE = torch.device("cuda")


def freeze_case_rows(dataset, cap):
    files = dataset.base_dataset.files
    by_file = defaultdict(list)
    for i, (file_i, _) in enumerate(dataset.window_index):
        by_file[file_i].append(i)
    rows, group, keys = [], {}, {}
    for file_i, indices in sorted(by_file.items()):
        name = files[file_i].stem
        for i in np.linspace(0,len(indices)-1,min(cap,len(indices)),dtype=int):
            row = indices[i]
            rows.append(row)
            group[row] = int(name.split("_")[1])
            keys[row] = (name,dataset.window_index[row][1])
    return rows,group,keys


def batches(dataset, rows, domain, seed=None):
    if domain == "omg":
        return make_loader(dataset,rows,8,seed)
    indexes = np.random.default_rng(seed).permutation(rows) if seed is not None else rows
    return (collate([dataset[int(idx)] for idx in indexes[i:i+8]]) for i in range(0,len(indexes),8))


def metrics(pred, truth, groups):
    rec,future = pred
    now,target = truth
    tasks = {"recognition":(rec,now),"forecast":(future,target),
             "anchored_displacement":(future-rec[:,None],target-now[:,None]),
             "first_future_displacement":(future[:,1:]-future[:,:1],target[:,1:]-target[:,:1]),
             "adjacent_change":(np.diff(future,axis=1),np.diff(target,axis=1))}
    values = {}
    for task,(p,y) in tasks.items():
        values[task] = {}
        for j,c in enumerate(("valence","arousal")):
            estimate,actual = p[...,j],y[...,j]
            result = metric(estimate,actual)
            group_ids = np.unique(groups)
            gm = [float(np.mean((estimate[groups==g]-actual[groups==g])**2)) for g in group_ids]
            result["group_macro_mse"] = float(np.mean(gm))
            result["anonymous_group_mse"] = gm
            if task == "forecast":
                result["prediction_slope_mean_abs"] = float(np.abs(np.diff(estimate,axis=1)).mean())
                result["horizon_mse"] = np.mean((estimate-actual)**2,axis=0).tolist()
                result["mse_minus_recognition_hold"] = result["mse"]-float(np.mean((rec[:,None,j]-actual)**2))
            if task not in ("recognition","forecast"):
                zero = float(np.mean(actual**2))
                result.update(zero_mse=zero, skill_vs_zero=1-result["mse"]/zero if zero>1e-15 else None)
            values[task][c] = result
    return values


def collect(dataset, rows, domain, model=None):
    now,future,rec,pred,features = [],[],[],[],[]
    if model is not None:
        model.eval()
    with torch.inference_mode():
        for raw in batches(dataset,rows,domain):
            a,b = va_targets(raw)
            now.append(a.numpy())
            future.append(b.numpy())
            if model is None:
                pooled = []
                for key in sorted(raw["modalities"]):
                    x = raw["modalities"][key]
                    masks = raw.get("modality_masks",{})
                    if key in masks:
                        mask = masks[key]
                        x = (x*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
                    else:
                        x = x.mean(1)
                    pooled.append(x.numpy())
                features.append(np.column_stack(pooled))
            else:
                p,f = predict(model,to_device(raw,DEVICE))
                rec.append(p.cpu().numpy())
                pred.append(f.cpu().numpy())
    return ((np.concatenate(rec),np.concatenate(pred)) if model is not None else np.concatenate(features),
            (np.concatenate(now),np.concatenate(future)))


def predict(model,batch):
    result = model(model_inputs(batch))
    pred = result if isinstance(result,tuple) else va_pair(result)
    if any(p.shape != t.shape for p,t in zip(pred,va_targets(batch),strict=True)):
        raise ValueError("Prediction/target misalignment")
    return pred


def activation_hooks(model):
    summaries,hooks = {},[]
    for name,layer in model.named_modules():
        if name == "fusion" or name.endswith((".pqc",".q_pqc",".k_pqc",".v_pqc")):
            def observe(module,args,out,name=name):
                output = out[0] if isinstance(out,tuple) else out
                if torch.is_tensor(output):
                    tensor = output.detach().float()
                    summaries[name] = {"output_std":float(tensor.std(unbiased=False)),
                                       "output_mean":float(tensor.mean())}
                    if torch.is_tensor(args[0]):
                        summaries[name]["input_std"] = float(args[0].detach().float().std(unbiased=False))
            hooks.append(layer.register_forward_hook(observe))
    return hooks,summaries


def component_stats(params, before, gradients):
    groups = defaultdict(list)
    for name,p in params.items():
        path = name.removeprefix("base.")
        parts = path.split(".")
        component = ".".join(parts[:2]) if parts[0]=="fusion" else parts[0]
        groups[component].append((p,before[name],gradients[name]))
    result = {}
    for group,entries in groups.items():
        count = sum(p.numel() for p,_,_ in entries)
        weights,updates,gradient,zeros,missing,nonfinite = 0.,0.,0.,0,0,0
        for p,start,g in entries:
            weights += float(start.square().sum())
            updates += float((p.detach()-start).square().sum())
            if g is None:
                missing += p.numel()
            else:
                gradient += float(g.square().sum())
                zeros += int(torch.count_nonzero(g==0))
                nonfinite += int(torch.count_nonzero(~torch.isfinite(g)))
        denom = count-missing
        result[group] = {"gradient_l2_preclip":gradient**.5,
                         "update_to_weight":(updates/weights)**.5 if weights else None,
                         "zero_gradient_fraction":zeros/denom if denom else None,
                         "missing_gradient_fraction":missing/count,
                         "nonfinite_gradient_fraction":nonfinite/denom if denom else None}
    return result


def joint(stats, field):
    return sum(stats[t][c][field] for t in ("recognition","forecast") for c in ("valence","arousal"))


def fit(domain,method,arm,train,val,fit_rows,inner_rows,fit_groups,val_groups,epochs,out,info=None,
        seed=42,deadline=None,*,metric_fn=metrics,model_optimizer_fn=model_optimizer,
        training_batch_fn=None,auxiliary_loss_fn=None,archive_epoch_weights=False,fit_rows_for_epoch=None,
        validation_field=None):
    out.mkdir()
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    initial = to_device(next(iter(batches(train,fit_rows[:8],domain))),DEVICE)
    model,opt,clip = model_optimizer_fn(domain,method,initial,DEVICE,info)
    if arm == "residual":
        model = AnchoredForecast(model)
    params = {name:p for name,p in model.named_parameters() if p.requires_grad}
    coverage = assert_optimizer_complete(model,opt)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5) if domain=="case" else None
    best, checkpoint = None,out/"best.pt"
    for epoch in range(epochs+1):
        started = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        steps, diagnostics, activations = [],{},{}
        if epoch:
            model.train()
            epoch_rows = fit_rows if fit_rows_for_epoch is None else fit_rows_for_epoch(epoch)
            for step,raw in enumerate(batches(train,epoch_rows,domain,seed+epoch)):
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("Per-arm compute budget consumed; completed epochs preserved")
                batch = to_device(raw,DEVICE)
                if training_batch_fn is not None:
                    batch = training_batch_fn(batch)
                opt.zero_grad(set_to_none=True)
                if step == 0:
                    hooks,activations = activation_hooks(model)
                pred,target = predict(model,batch),va_targets(batch)
                if step == 0:
                    for hook in hooks:
                        hook.remove()
                if arm == "forecast_only":
                    loss = (pred[1]-target[1]).square().mean()
                elif arm == "half_forecast":
                    loss = (pred[0]-target[0]).square().mean()+.5*(pred[1]-target[1]).square().mean()
                else:
                    loss = objective(pred,target,arm)
                if auxiliary_loss_fn is not None:
                    loss = loss + auxiliary_loss_fn(pred,target)
                if domain=="case":
                    loss = 2*loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                cosine = None
                if step==0 and method=="b2" and arm=="direct":
                    shared = tuple(p for name,p in params.items() if name.startswith("fusion."))
                    if shared:
                        a,b = [torch.autograd.grad((p-t).square().mean(),shared,retain_graph=True,
                                                   allow_unused=True)
                               for p,t in zip(pred,target,strict=True)]
                        common = [(x.flatten(),y.flatten()) for x,y in zip(a,b,strict=True)
                                  if x is not None and y is not None]
                        if common:
                            left,right = [torch.cat(side) for side in zip(*common,strict=True)]
                            if left.norm()>0 and right.norm()>0:
                                cosine = float(torch.nn.functional.cosine_similarity(left,right,dim=0))
                loss.backward()
                if step == 0:
                    before = {name:p.detach().clone() for name,p in params.items()}
                    grads = {name:p.grad.detach().clone() if p.grad is not None else None for name,p in params.items()}
                grad = torch.nn.utils.clip_grad_norm_(params.values(),clip,error_if_nonfinite=True)
                opt.step()
                if step == 0:
                    diagnostics = component_stats(params,before,grads)
                steps.append({"objective":float(loss.detach()),"gradient_l2_preclip":float(grad),
                              "recognition_mse":float((pred[0].detach()-target[0]).square().mean()),
                              "forecast_mse":float((pred[1].detach()-target[1]).square().mean()),
                              "shared_fusion_task_gradient_cosine":cosine})
        assert_optimizer_complete(model,opt)
        evaluations = {}
        for name,ds,rows,groups in (("train",train,fit_rows,fit_groups),("held",val,inner_rows,val_groups)):
            pred,truth = collect(ds,rows,domain,model)
            if not all(np.isfinite(p).all() for p in pred):
                raise FloatingPointError("Nonfinite split predictions")
            evaluations[name] = metric_fn(pred,truth,groups)
        field = validation_field or ("mse" if domain=="case" else "group_macro_mse")
        if arm=="recognition":
            criterion = sum(evaluations["held"]["recognition"][c][field] for c in ("valence","arousal"))
        elif arm=="forecast_only":
            criterion = sum(evaluations["held"]["forecast"][c][field] for c in ("valence","arousal"))
        else:
            criterion = joint(evaluations["held"],field)
        if epoch and scheduler:
            scheduler.step(criterion)
        if epoch and (best is None or criterion < best["criterion"]):
            best = {"epoch":epoch,"criterion":criterion}
            temporary = out/"replacement.pt"
            torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),**best},temporary)
            temporary.replace(checkpoint)
        if epoch and (archive_epoch_weights is True or
                      (archive_epoch_weights and epoch in archive_epoch_weights)):
            torch.save(model.state_dict(), out/f"model_{epoch:02d}.pt")
        torch.cuda.synchronize()
        row = {"epoch":epoch,"seconds":time.monotonic()-started,"lr":lr,"next_lr":opt.param_groups[0]["lr"],
               "criterion":criterion, "gradient_clip":clip,"steps":steps,"components_first_update":diagnostics,
               "activations_first_update":activations,"evaluation":evaluations}
        json_out(out/f"epoch_{epoch:02d}.json",row)
        print(domain,method,arm,epoch,round(joint(evaluations["train"],field),5),round(criterion,5),flush=True)
    json_out(out/"selection.json",{**best,"criterion_field":field,"checkpoint_sha256":sha(checkpoint),
                                   "parameter_count":sum(p.numel() for p in params.values()),
                                   "optimizer_registration":coverage,"gpu_peak_bytes":torch.cuda.max_memory_allocated()})


def references(domain,train,val,fit_rows,inner_rows,fit_groups,val_groups,*,metric_fn=metrics):
    x,(r,f) = collect(train,fit_rows,domain)
    z,(now,future) = collect(val,inner_rows,domain)
    mean = np.broadcast_to(r.mean(0),now.shape),np.broadcast_to(f.mean((0,1)),future.shape)
    alpha = 1000. if domain=="omg" else 10.
    rr = ridge(x,r,z,fit_groups,alpha=alpha)
    rf = ridge(x,f,z,fit_groups,alpha=alpha)
    matched = {"mean":mean,"ridge":(rr,rf),
               "ridge_hold":(rr,np.broadcast_to(rr[:,None],future.shape)),
               "privileged_evaluation_oracle":(now,np.broadcast_to(now[:,None],future.shape))}
    return {name:metric_fn(pred,(now,future),val_groups) for name,pred in matched.items()}


def identity(rows, keys, groups):
    frozen = [keys[i] for i in rows]
    if len(set(frozen)) != len(rows):
        raise ValueError("Duplicate window identities")
    return {"windows":len(rows),"independent_groups":len(np.unique(groups)),
            "ordered_window_sha256":hashlib.sha256(json.dumps(frozen).encode()).hexdigest()}


def setup(args,domain):
    if domain=="omg":
        train = val = OMGNativeVAWindowDataset(args.windows,"train",verify_hashes=True,
                                               verify_other_development_payloads=False)
        fit,inner = split_omg(train)
        fit_rows,inner_rows = [rows_for(train,g,128) for g in (fit,inner)]
        keys = {i:(sid,sequence,int(offset)) for i,(_,offset,sid,sequence) in enumerate(train.items)}
        fit_keys = val_keys = keys
        fit_groups = np.array([train.items[i][2] for i in fit_rows])
        val_groups = np.array([train.items[i][2] for i in inner_rows])
        info = None
    else:
        info,train,val = case_data(args.case_manifest)
        fit_rows,fit_group,fit_keys = freeze_case_rows(train,4)
        inner_rows,val_group,val_keys = freeze_case_rows(val,4)
        fit_groups = np.array([fit_group[i] for i in fit_rows])
        val_groups = np.array([val_group[i] for i in inner_rows])
    if set(fit_groups)&set(val_groups):
        raise ValueError("Training and validation group overlap")
    manifest = {"train":identity(fit_rows,fit_keys,fit_groups),
                "held":identity(inner_rows,val_keys,val_groups),
                "group_exclusive":True,"split_seed":42,"historical_retrospective":domain=="case",
                "fit_window_cap":128 if domain=="omg" else 4,
                "cap_unit":"source" if domain=="omg" else "subject-video",
                "history_forecast_steps":[10,10] if domain=="omg" else [120,20],
                "input_contract":"H0, physiology or cached media histories only"}
    json_out(args.out/f"{domain}_manifest.json",manifest)
    json_out(args.out/f"{domain}_references.json",references(
        domain,train,val,fit_rows,inner_rows,fit_groups,val_groups))
    return train,val,fit_rows,inner_rows,fit_groups,val_groups,info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows","case-manifest","out","smoke"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA allocation required")
    eligibility = {tuple(line.split(",")[:2]):line.split(",")[2]=="0"
                   for line in (args.smoke/"status.csv").read_text().splitlines()}
    if not all(eligibility.get(("omg",m)) for m in METHODS):
        raise RuntimeError("Four-arm OMG smoke requirement not met")
    status = {}
    for domain in ("omg","case"):
        if not all(eligibility.get((domain,m)) for m in METHODS):
            status[domain] = "skipped because one or more matching smoke checks failed"
            continue
        train,val,fit_rows,inner_rows,fit_groups,val_groups,info = setup(args,domain)
        for method in METHODS:
            plan = [("direct",42,12)] if domain=="omg" else [("direct",42,3)]
            if domain=="omg":
                plan = [("small",42,16),*plan]
            if domain=="omg" and method=="b2":
                plan += [("direct",43,12),("residual",42,12),("delta",42,12),
                         ("recognition",42,12),("forecast_only",42,12),("half_forecast",42,12)]
            for arm,seed,epochs in plan:
                name = f"{domain}_{method}_{arm}_{seed}"
                try:
                    if arm == "small":
                        indices = np.linspace(0,len(fit_rows)-1,32,dtype=int)
                        selected = [fit_rows[i] for i in indices]
                        fit(domain,method,"direct",train,train,selected,selected,
                            fit_groups[indices],fit_groups[indices],epochs,args.out/name,
                            info,seed,time.monotonic()+180)
                    else:
                        fit(domain,method,arm,train,val,fit_rows,inner_rows,fit_groups,val_groups,
                            epochs,args.out/name,info,seed,time.monotonic()+720)
                    status[name] = "completed"
                except (TimeoutError,FloatingPointError,RuntimeError,ValueError) as error:
                    import traceback
                    status[name] = f"{type(error).__name__}: {error}"
                    (args.out/f"{name}_error.log").write_text(traceback.format_exc())
                    torch.cuda.empty_cache()
                with (args.out/"progress.jsonl").open("a") as stream:
                    stream.write(json.dumps({name:status[name]})+"\n")
    json_out(args.out/"status.json",status)


if __name__ == "__main__":
    main()
