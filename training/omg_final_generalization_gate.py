"""Prespecified production-width B2 objective check on training-source folds only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import yaml

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import CHANNELS, csv_out, hold, json_out, score, sha
from tools.diagnostics.omg_protocol_coverage import native_owners
from training.omg_production_remediation import config_for, ridge_refs, rows_for, run_arm

ARMS = ("direct", "legacy_ccc", "recognition")
TASKS = ("recognition", "forecast", "current_displacement", "first_future_displacement")


def model_digest(model):
    """Checksum selected parameters and persistent buffers, without saving weights."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        v = value.detach().cpu().contiguous().numpy()
        digest.update((name + str(v.dtype) + str(v.shape)).encode())
        digest.update(v.tobytes())
    return digest.hexdigest()


def paired_effect(rows, a, b, channel, task):
    def keyed(arm):
        selected = [(r["source_group"], r["mse"]) for r in rows if
                    (r["treatment"], r["channel"], r["task"]) == (arm, channel, task)]
        result = dict(selected)
        if len(result) != len(selected):
            raise ValueError("Source occurs in multiple held folds")
        return result
    left, right = keyed(a), keyed(b)
    if not left or left.keys() != right.keys():
        raise ValueError("Comparators must share a nonempty held-source set")
    diff = np.array([left[k]-right[k] for k in sorted(left)])
    rng = np.random.default_rng(2026)
    boot = rng.choice(diff, (10000, len(diff)), replace=True).mean(1)
    return {
        "candidate":a, "reference":b, "channel":channel, "task":task, "sources":len(diff),
        "source_macro_mse_delta":float(diff.mean()),"improved_sources":int((diff<0).sum()),
        "bootstrap_percentile_95_conditional_on_fits":np.quantile(boot,[.025,.975]).tolist(),
    }


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    recipe = yaml.safe_load(args.recipe.read_text())
    if recipe["folds"] != 3 or recipe["arms"]["b2"] != list(ARMS):
        raise ValueError("Expected the frozen three-fold comparison")
    cwd = Path(__file__).resolve().parents[1]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ds = OMGNativeVAWindowDataset(args.window_dir,"train",verify_hashes=True,
                                  verify_other_development_payloads=False)
    groups = np.array([item[2] for item in ds.items])
    owners, input_manifest = native_owners(args.dataset_root,args.window_dir)
    fold_rows, learning, checkpoint_records, details = [],[],[],[]
    pooled_all,sources_all,horizons_all,strata_all = [],[],[],[]
    aliases = {source:f"S{i:02d}" for i,source in enumerate(np.unique(groups),1)}
    # score() uses Vxx aliases ordered within each validation subset. Publish one
    # stable anonymous alias per source across the disjoint out-of-fold predictions.
    for i, inner_mask in enumerate(group_folds(groups, seed=recipe["split_seed"]),1):
        fit_groups, inner_groups = set(groups[~inner_mask]),set(groups[inner_mask])
        fit = rows_for(ds,fit_groups,recipe["max_windows_per_source"])
        inner = rows_for(ds,inner_groups,recipe["max_windows_per_source"])
        label_map = {f"V{k:02d}":aliases[s] for k,s in enumerate(sorted(inner_groups),1)}
        refs = ridge_refs(ds,fit,inner,owners,"cpu")
        heads = ("train_mean","train_ridge","ridge_recognition_hold")
        def collect(treatment, tables):
            for dest,table in zip((pooled_all,horizons_all,sources_all,strata_all),tables,strict=True):
                for row in table:
                    record = {**row,"fold":i,"treatment":treatment or row["method"]}
                    if "source_group" in row:
                        record["source_group"] = label_map[row["source_group"]]
                    dest.append(record)
        collect(None,refs)
        def identity(indices):
            return hashlib.sha256(json.dumps([ds.items[k][1:] for k in indices]).encode()).hexdigest()
        fold_rows.append({
            "fold":i,"fit_sources":len(fit_groups),"inner_sources":len(inner_groups),
            "fit_windows":len(fit),"inner_windows":len(inner),
            "fit_key_sha256":identity(fit),"inner_key_sha256":identity(inner),
        })
        for arm in ARMS:
            cfg, cfg_sha = config_for(args.config_root,"b2",arm,recipe)
            selected = {}
            def chosen(epoch, model, observed, pred):
                rec, _ = pred
                selected.update(epoch=epoch,weights_sha256=model_digest(model),
                                hold_results=score(observed,{f"{arm}_recognition_hold":(rec,hold(rec))}))
            started = time.monotonic()
            summary, curves, tables = run_arm("b2",arm,cfg,recipe,ds,fit,inner,owners,"cpu",
                                              on_selected=chosen)
            if selected["epoch"] != summary["selected_epoch"]:
                raise RuntimeError("Checkpoint metadata diverged from global selection")
            collect(arm,tables)
            collect(f"{arm}_recognition_hold", selected.pop("hold_results"))
            learning.extend({"fold": i, **row} for row in curves)
            checkpoint_records.append({"fold":i,**summary,**selected,"source_config_sha256":cfg_sha,
                                       "elapsed_seconds":time.monotonic()-started,"weights_saved":False})
            print("FOLD",i,arm,summary["criterion"],flush=True)
    paired = []
    for a,b in (("legacy_ccc","direct"),("legacy_ccc","train_ridge"),("direct","train_ridge"),
                ("recognition","direct"),("recognition","legacy_ccc")) + tuple(
                    (arm,f"{arm}_recognition_hold") for arm in ("legacy_ccc","direct")):
        tasks = TASKS if a != "recognition" else ("recognition",)
        for task in tasks:
            for channel in CHANNELS:
                paired.append(paired_effect(sources_all,a,b,channel,task))
    summary = []
    for i in range(1,4):
        for treatment in (*ARMS,*heads):
            selected = [r for r in pooled_all if r["fold"] == i and r["treatment"] == treatment]
            sums = {t:sum(r["source_macro_mse"] for r in selected if r["task"] == t)
                    for t in ("recognition","forecast") if any(r["task"] == t for r in selected)}
            summary.append({"fold":i,"treatment":treatment,**sums,"supervised_total":sum(sums.values())})
    args.out.mkdir(parents=True,exist_ok=False)
    csv_out(args.out/"fold_summary.csv",summary)
    for name,rows in (("fold_metrics",pooled_all),("horizon_metrics",horizons_all),
                      ("source_metrics",sources_all),("transition_strata",strata_all)):
        csv_out(args.out/f"{name}.csv",rows)
    json_out(args.out/"oof_paired_effects.json",paired)
    json_out(args.out/"learning_curves.json",learning)
    json_out(args.out/"selected_checkpoints.json",checkpoint_records)
    json_out(args.out/"multifold_manifest.json",{
        "only_original_training_payloads_read":True, "folds":fold_rows,
        "recipe":recipe,"recipe_sha256":sha(args.recipe),"data":input_manifest,
        "git_base":subprocess.check_output(["git","rev-parse","HEAD"],cwd=cwd,text=True).strip(),
        "code_sha256":{name:sha(cwd/name) for name in (
            "training/omg_final_generalization_gate.py","training/omg_production_remediation.py",
            "datasets/loaders/omg_native_va_window_dataset.py","tools/diagnostics/omg_protocol_coverage.py",
            "tools/diagnostics/omg_expressive_information.py")},
        "torch_version":str(torch.__version__),"threads":1,"device":"cpu",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config-root","dataset-root","window-dir","recipe","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
