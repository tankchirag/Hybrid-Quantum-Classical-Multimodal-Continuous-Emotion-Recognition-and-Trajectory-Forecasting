"""Read-only, bounded actual-path verification for the final domain matrix."""
import argparse
import csv
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from datasets.adapters.case_training_adapter import CaseTrainingAdapter
from datasets.loaders.collate import collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from evaluation.evaluate_omg_checkpoints import MODELS
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha
from tools.diagnostics.omg_production_contract_check import contracts
from training.base_training_script import to_namespace
from training.omg_optimizer_safety import assert_optimizer_complete
from training.omg_production_remediation import config_for, make_loader
from training.train_case_b2_grouped_cv import verify_fold
from training.train_case_four_method_cv import build_configuration, check_model_no_history, make_model, validate_batch

CASE_CHANNELS = ("ecg","bvp","gsr","rsp","skt","emg_zygo","emg_coru","emg_trap")


def checked_case_folds(manifest):
    for fold in range(1,6):
        for split in ("train","validation"):
            path = manifest.parent / f"fold_{fold:02d}" / "manifests" / f"{split}_manifest.csv"
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    s,v = int(row["subject_id"]),int(row["video_id"])
                    if not 1 <= s <= 25 or not 1 <= v <= 8 or row["file_name"] != f"sub_{s:02d}_vid_{v:02d}.npz":
                        raise ValueError("Nondevelopment or inconsistent CASE manifest record")
    return [verify_fold(manifest,i) for i in range(1,6)]


def case_sample(info):
    path = Path(info["fold_root"]) / "samples" / "sub_06_vid_01.npz"
    if 6 not in info["training_subject_ids"] or path.resolve().name != path.name:
        raise ValueError("CASE training probe is not isolated to its validated fold")
    with np.load(path,allow_pickle=False) as data:
        if tuple(data[k].item() for k in ("subject_id","video_id")) != (6,1):
            raise ValueError("CASE sample identity mismatch")
        x,h,y = (data[key][0] for key in ("X","label_history","y"))
    if (x.shape,h.shape,y.shape) != ((120,8),(120,2),(20,2)):
        raise ValueError("CASE data does not implement the scalar 120/20 contract")
    item = CaseTrainingAdapter()({"X":x,"label_history":h,"y":y,"target_names":["valence","arousal"]})
    return collate([item])


def bytes_budget(model):
    weights = sum(p.numel()*p.element_size() for p in model.parameters())
    trainables = sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    return {
        "trainable_scalars":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "weights_MiB":weights/2**20,"fp32_adamw_parameter_gradient_moments_lower_bound_MiB":(weights+3*trainables)/2**20,
        "excludes_activations_and_simulator_workspace":True,
    }


def case_gate(manifest):
    folds = checked_case_folds(manifest)
    info = folds[0]
    batch = case_sample(info)
    if set(batch["modalities"]) != set(CASE_CHANNELS) or any(t.shape != (1, 120, 1) for t in batch["modalities"].values()):
        raise ValueError("Invalid CASE model input modality or time shape")
    args = SimpleNamespace(batch_size=8,epochs=3,clip=.5,lr=.0001,weight_decay=.0001,seed=42,fold=1)
    results = {}
    for method in MODELS:
        torch.manual_seed(42)
        cfg = build_configuration(method,info,args)
        model = make_model(method,to_namespace(cfg)).eval()
        check_model_no_history(model)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr)
        assert_optimizer_complete(model,opt)
        start = time.monotonic()
        result = model({"modalities":batch["modalities"]})
        validate_batch(batch,result,torch)
        score = sum(result[t]["continuous"][c].square().mean()
                    for t in ("recognition","forecasting") for c in ("valence","arousal"))
        score.backward()
        elapsed = time.monotonic()-start
        assert_optimizer_complete(model,opt)
        grads = [float(p.grad.norm()) for p in model.fusion.parameters() if p.grad is not None]
        if not grads or not np.isfinite(grads).all() or max(grads) <= 0:
            raise ValueError("CASE fusion did not propagate a finite nonzero gradient")
        results[method] = {"forward_and_backward_cpu_seconds":elapsed,
                           "largest_fusion_tensor_gradient_norm":max(grads),**bytes_budget(model)}
    return {"architecture_results":results,"sample_count":1,"history":120,"forecast":20,
            "seconds_per_step":.5,"representation":"offline historical CASE-V1 scalar, eight physiological channels",
            "domain":"subject-disjoint retrospective CASE","sealed_subject_access":False,
            "folds":[{k:v for k,v in f.items() if k != "fold_root"} for f in folds],
            "waveform_note":"CASE-V2 waveform wrapper is verified for B2 only. The four-method matrix uses scalar V1."}


def omg_gate(windows,config_root,legacy_results):
    audit = read_json(legacy_results/"production_optimizer_audit.json")
    previous = read_json(legacy_results/"experiment_provenance.json")
    ds = OMGNativeVAWindowDataset(windows,"train",verify_other_development_payloads=False)
    batch = next(iter(make_loader(ds,[0,1],2)))
    mask_contracts = {}
    for method in MODELS:
        cfg,cfg_sha = config_for(config_root,method,"direct",{"lr":.0003})
        if any(a["source_config_sha256"] != cfg_sha for a in previous["arms"] if a["method"] == method):
            raise ValueError("Historical audit config identity changed")
        if not audit[method]["optimizer"]["complete"] or audit[method]["updated_tensor_count"] <= 0:
            raise ValueError(f"{method}: previous optimizer evidence incomplete")
        torch.manual_seed(42)
        t = time.monotonic()
        evidence = contracts(method,cfg,batch,"direct")
        elapsed = time.monotonic()-t
        model = MODELS[method](to_namespace(cfg))
        # B2 exposes the frozen post-warmup count in the audit; use it for the memory floor.
        params = audit[method]["parameters"]
        mask_contracts[method] = {
            **evidence,"trainable_scalars":params,
            "trainable_fp32_adamw_floor_MiB":16*params/2**20,
            "cpu_two_example_roundtrip_seconds":elapsed,
            "previous_overfit_armed_elapsed_seconds":next(a["elapsed_seconds"] for a in previous["arms"]
                                                         if a["method"] == method and a["arm"] == "direct"),
            "circuit_gradient_and_update":audit[method]["circuit_gradient_and_update"],
            "wrapper_source":str(Path("models/wrappers") / ("qsal.py" if method == "qsal" else f"baseline_{method}.py")),
        }
        if model.history_enabled:
            raise ValueError("Unexpected history pathway")
        del model
    return {"architecture_results":mask_contracts,"history":10,"forecast":10,"seconds_per_step":.5,
            "representation":"frozen cached video/audio/text","outer_payloads_read":False,
            "inherited_audit_sha256":sha(legacy_results/"production_optimizer_audit.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows","config-root","legacy-results","case-fold-manifest","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {"CASE_historical":case_gate(args.case_fold_manifest),
              "OMG_native":omg_gate(args.windows,args.config_root,args.legacy_results),
              "CASE_prospective":{"training_ready":False,"blocker":"original DAQ and acquisition timing unavailable"},
              "full_training_executed":False}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    json_out(args.out,result)


if __name__ == "__main__":
    main()
