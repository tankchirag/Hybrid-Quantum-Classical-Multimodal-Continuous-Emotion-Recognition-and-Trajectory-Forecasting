"""Allocation-bound CUDA smoke using the existing production models and development split."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from datasets.loaders.collate import collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from datasets.wrappers.case_training_dataset import CaseTrainingDataset
from evaluation.evaluate_omg_checkpoints import MODELS
from quantum.unified_pqc import UnifiedPQC
from tools.diagnostics.final_domain_training_readiness import checked_case_folds
from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import json_out, sha
from training.base_training_script import to_namespace
from training.omg_optimizer_safety import assert_optimizer_complete, initialize_model_parameters
from training.omg_production_remediation import config_for, make_loader, va_pair, va_targets
from training.train_case_four_method_cv import build_configuration, check_model_no_history, make_model, validate_batch


def case_data(manifest):
    info = checked_case_folds(manifest)[0]
    return info, CaseTrainingDataset(info["fold_root"], "train"), CaseTrainingDataset(info["fold_root"], "val")


def model_inputs(batch):
    return {key: batch[key] for key in ("modalities", "modality_masks") if key in batch}


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def split_omg(ds):
    groups = np.array([item[2] for item in ds.items])
    inner = group_folds(groups, seed=42)[0]
    return set(groups[~inner]), set(groups[inner])


def model_optimizer(domain, method, batch, device, case_info=None):
    if domain == "omg":
        cfg, _ = config_for(Path("configs"), method, "direct", {"lr": .0003})
        model = MODELS[method](to_namespace(cfg))
        clip = 1.
    else:
        settings = SimpleNamespace(batch_size=8, epochs=3, clip=.5, lr=.0001,
                                   weight_decay=.0001, seed=42, fold=1)
        cfg = build_configuration(method, case_info, settings)
        model = make_model(method, to_namespace(cfg))
        clip = .5
    check_model_no_history(model)
    model = model.to(device)
    initialize_model_parameters(model, model_inputs(batch))
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    assert_optimizer_complete(model, opt)
    return model, opt, clip


def transfer_samples(model):
    """Synchronized forward copy microbenchmark using shapes observed by actual PQCs."""
    results = {}
    hooks = []
    for name, layer in model.named_modules():
        if isinstance(layer, UnifiedPQC):
            def bench(module, args, label=name):
                if label in results:
                    return
                x = args[0].detach()
                samples = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    a, b, c = x.cpu(), module.theta.detach().cpu(), module.phi.detach().cpu()
                    out = a.to(device=x.device, dtype=x.dtype)
                    torch.cuda.synchronize()
                    samples.append(time.perf_counter() - started)
                results[label] = {"shape":list(x.shape), "direction_pair_median_seconds":float(np.median(samples)),
                                  "bytes":sum(t.numel()*t.element_size() for t in (a,b,c,out))}
            hooks.append(layer.register_forward_pre_hook(bench))
    return hooks, results


def smoke(domain, method, train, val, out, case_info=None):
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    model,opt,clip = model_optimizer(domain, method, to_device(train[0],device), device, case_info)
    hooks, copies = transfer_samples(model)
    steps = []
    for raw in train:
        batch = to_device(raw, device)
        model.train()
        torch.cuda.synchronize()
        started = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        outputs = model(model_inputs(batch))
        if domain == "case":
            validate_batch(batch,outputs,torch)
        pred,target = va_pair(outputs),va_targets(batch)
        if any(p.shape != t.shape for p,t in zip(pred,target,strict=True)):
            raise ValueError("Prediction/target shape mismatch")
        loss = sum((p-t).square().mean() for p,t in zip(pred,target,strict=True))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
        if not any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in model.fusion.parameters()):
            raise RuntimeError("No nonzero fusion gradient")
        opt.step()
        assert_optimizer_complete(model,opt)
        torch.cuda.synchronize()
        steps.append({"loss":float(loss.detach()),"gradient_norm":float(norm),"seconds":time.perf_counter()-started})
        for hook in hooks:
            hook.remove()
        hooks.clear()
    check = out/"roundtrip.pt"
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict()},check)
    val = to_device(val,device)
    model.eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        pred = va_pair(model(model_inputs(val)))
        metrics = [float((p-t).square().mean()) for p,t in zip(pred,va_targets(val),strict=True)]
    torch.cuda.synchronize()
    validation_seconds = time.perf_counter()-start
    restored, restored_opt, _ = model_optimizer(domain,method,val,device,case_info)
    state = torch.load(check,map_location=device,weights_only=True)
    restored.load_state_dict(state["model"])
    restored_opt.load_state_dict(state["optimizer"])
    assert_optimizer_complete(restored,restored_opt)
    restored.eval()
    with torch.inference_mode():
        for actual, expected in zip(va_pair(restored(model_inputs(val))), pred, strict=True):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    if not np.isfinite(metrics).all():
        raise FloatingPointError("Nonfinite held-group metrics")
    properties = torch.cuda.get_device_properties(0)
    return {"domain":domain,"method":method,"steps":steps,"validation_mse_recognition_forecast":metrics,
            "validation_seconds":validation_seconds,"gpu":properties.name,"total_gpu_bytes":properties.total_memory,
            "peak_allocated_bytes_including_roundtrip":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes_including_roundtrip":torch.cuda.max_memory_reserved(),
            "cuda":torch.version.cuda,"torch":str(torch.__version__),"checkpoint_sha256":sha(check),
            "copy_benchmark_scope":"synchronized forward-copy pairs, excluding simulator execution and backward",
            "forward_copy_microbenchmarks":copies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("omg","case"),required=True)
    parser.add_argument("--method",choices=MODELS,required=True)
    for name in ("windows","case-manifest","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA allocation required")
    if args.domain == "case":
        info,train,val = case_data(args.case_manifest)
        batches = [collate([train[index]]) for index in (0,len(train)//2,len(train)-1)]
        held = collate([val[0]])
    else:
        info = None
        ds = OMGNativeVAWindowDataset(args.windows,"train",verify_hashes=True,verify_other_development_payloads=False)
        fit,inner = split_omg(ds)
        fit_rows = [i for i,item in enumerate(ds.items) if item[2] in fit]
        inner_rows = [i for i,item in enumerate(ds.items) if item[2] in inner]
        indices = np.linspace(0,len(fit_rows)-1,24,dtype=int)
        batches = list(make_loader(ds,[fit_rows[i] for i in indices],8))
        held = next(iter(make_loader(ds,inner_rows[:8],8)))
    result = smoke(args.domain,args.method,batches,held,args.out,info)
    result["runner_sha256"] = sha(Path(__file__))
    json_out(args.out/"smoke.json",result)


if __name__ == "__main__":
    main()
