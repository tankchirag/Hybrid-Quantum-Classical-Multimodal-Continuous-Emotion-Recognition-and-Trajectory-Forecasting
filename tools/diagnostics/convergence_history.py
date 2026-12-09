"""Reconstruct selected historical production runs without loading a checkpoint."""
import argparse
from pathlib import Path

import yaml

from tools.diagnostics.omg_expressive_information import json_out, read_json, sha


def classify(train, held, selected):
    if len(train) < 2:
        return "single epoch; convergence unidentified"
    if train[-1]>=train[0]:
        return "no net observed training improvement"
    if held[-1]>held[selected-1]:
        return "training improved; held objective rebounded from selected minimum"
    if held[-1]<held[0]:
        return "training and held objective improved"
    return "training improved; held objective did not improve"


def capture(omg,case,case_v2,repo):
    result = []
    for method in ("b1","b2","b3","qsal"):
        p = omg/f"{method}_gpu_dev_v1"
        data = read_json(p/"history.json")
        validation = read_json(repo/f"reports/omg_validation_v1/{method}_validation.json")
        record = read_json(p/"summary.json")
        cfg_path = Path(data["config"])
        cfg = yaml.safe_load(cfg_path.read_text()) if sha(cfg_path)==data["config_sha256"] else {}
        epochs = data["history"]
        result.append({
            "domain":"OMG native historical","method":method,
            "history_sha256":sha(p/"history.json"),"best_checkpoint_sha256":sha(p/"best.pt"),
            "source_commit":data["git_commit"],"config_sha256":data["config_sha256"],
            "windows":[data["train_windows"],data["validation_windows"]],"independent_groups":[50,14],
            "gpu":data["gpu"],"batch_size":data["batch_size"],"seed":data["seed"],
            "optimizer":cfg.get("optimizer"),"scheduler":cfg.get("scheduler"),
            "gradient_clip":cfg.get("training",{}).get("gradient_clip"),
            "selection":"minimum batch-aggregated validation CCC+0.2 MSE",
            "epoch_metric":"historical composite objective, not global MSE or global CCC",
            "best_epoch":validation["checkpoint_epoch"],"selected_global_metrics":validation["metrics"],
            "runtime_seconds":record.get("elapsed_seconds"),"epochs":epochs,
            "training_epoch_mse_and_ccc":None,"validation_epoch_mse_and_ccc":None,
            "forecast_displacement":"See frozen CPU checkpoint replay; absent from historical epoch logs",
            "trainable_scalars":None,
            "behavior":classify([e["train_loss"] for e in epochs],
                                [e["validation_loss"] for e in epochs],validation["checkpoint_epoch"]),
        })
    for method in ("b1","b2","b3","qsal","waveform_b2"):
        waveform = method=="waveform_b2"
        root = case_v2/"b2" if waveform else case/method
        [p] = list((root/"fold_01").glob("*/history.json"))
        protocol = read_json(p.parent/"protocol.json")
        cfg = protocol["config"] if waveform else read_json(p.parent/"config_used.json")
        epochs = read_json(p)
        selected = min(epochs,key=lambda e:e["val"]["loss"])
        result.append({
            "domain":"CASE-V2 waveform historical" if waveform else "CASE-V1 scalar historical",
            "method":"b2" if waveform else method,"fold":1,
            "history_sha256":sha(p),"protocol_sha256":sha(p.parent/"protocol.json"),
            "best_checkpoint_sha256":sha(p.parent/"best.pt"),
            "windows":[protocol["train_windows"],protocol["validation_windows"]] if waveform else [28560,7140],
            "independent_groups":[20,5],"batch_size":cfg["training"]["batch_size"],"seed":cfg["runtime"]["seed"],
            "optimizer":cfg["optimizer"],"scheduler":cfg["scheduler"],
            "gradient_clip":cfg["training"]["gradient_clip"],
            "selection":"minimum full validation four-term pooled MSE","best_epoch":selected["epoch"],
            "epoch_metric":"training batch aggregate MSE; validation full split pooled MSE/CCC",
            "trainable_scalars":None,"per_epoch_training_ccc":None,"per_epoch_lr":None,
            "forecast_displacement":"See matched retrospective CASE replay; absent from epoch logs",
            "runtime_seconds":read_json(p.parent/"summary.json").get("elapsed_seconds"),
            "epochs":epochs,"behavior":classify([e["train"]["loss"] for e in epochs],
                                               [e["val"]["loss"] for e in epochs],selected["epoch"]),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("omg","case","case-v2","repo","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    json_out(args.out,capture(args.omg,args.case,args.case_v2,args.repo))


if __name__ == "__main__":
    main()
