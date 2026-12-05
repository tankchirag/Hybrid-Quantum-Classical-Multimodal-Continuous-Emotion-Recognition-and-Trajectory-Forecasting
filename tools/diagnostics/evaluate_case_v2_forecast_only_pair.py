"""Frozen joint-vs-forecast-only CASE-V2 B2 comparison, development fold only."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import evaluate_split
from tools.diagnostics.evaluate_case_v2_delta_ablation import CaptureAdjacent
from tools.diagnostics.evaluate_case_multiscale_displacement import (
    CaptureDisplacements, HORIZONS,
)

LABELS = ("valence", "arousal")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(args):
    gate = read(args.preflight)
    require(gate["status"] == "PASS" and gate["sealed_test_accessed"] is False,
            "Invalid Gate A isolation")
    require((gate["seed"], gate["batch_size"], gate["epochs"]) == (42, 8, 3),
            "Training protocol mismatch")
    for split, expected in (("train", 28400), ("validation", 7100)):
        require(gate["splits"][split]["matched_windows"] == expected,
                f"Incorrect {split} window count")
        manifest = args.dataset_root / "processed_v2" / "manifests" / f"fold1_{split}.csv"
        require(sha(manifest) == gate["splits"][split]["v2_manifest_sha256"],
                f"Changed {split} manifest")

    records = {}
    for name, run, status in (
        ("joint", args.joint_run, "CONTROLLED_TRAINING_COMPLETE"),
        ("forecast_only", args.forecast_run, "FORECAST_ONLY_TRAINING_COMPLETE"),
    ):
        summary = read(run / "summary.json")
        protocol = read(run / "protocol.json")
        cfg = read(run / "config_used.json")
        ckpt_path = run / "best.pt"
        require(ckpt_path.is_file(), f"{name}: missing checkpoint")
        require(summary["status"] == status and summary["fold"] == 1,
                f"{name}: unexpected run status/fold")
        require(summary["completed_epochs"] == 3 and summary["trainable_parameters"] == 8123204,
                f"{name}: epoch/parameter mismatch")
        require(cfg["history"]["enabled"] is False and
                cfg["history_encoder"]["enabled"] is False,
                f"{name}: privileged history enabled")
        require(cfg["training"]["batch_size"] == 8 and
                cfg["training"]["epochs"] == 3 and
                cfg["runtime"]["seed"] == 42,
                f"{name}: training hyperparameter mismatch")
        require(protocol["data_identity"]["train_schedule_sha256"] == {
            k: v["sha256"] for k, v in gate["batch_schedules"].items() if k.isdigit()
        }, f"{name}: schedule hash mismatch")
        if name == "joint":
            require(summary["sealed_test_accessed"] is False and
                    protocol["sealed_test_accessed"] is False and
                    protocol["preflight_sha256"] == sha(args.preflight),
                    "Joint provenance invalid")
            require(summary["matched_validation_windows"] == 7100 and
                    cfg["loss"]["method"] == "mse_only", "Joint contract mismatch")
        else:
            require(summary["sealed_test_accessed"] is False and
                    protocol["sealed_test_accessed"] is False and
                    protocol["gate_a_sha256"] == sha(args.preflight),
                    "Forecast-only provenance invalid")
            require(summary["matched_validation_windows"] == 7100 and
                    cfg["loss"]["method"] == "forecast_only_mse" and
                    summary["recognition_head_supervised"] is False,
                    "Forecast-only contract mismatch")
            require(protocol["baseline_checkpoint_sha256"] == sha(args.joint_run / "best.pt"),
                    "Forecast-only was paired with a different baseline")
        records[name] = dict(summary=summary, config=cfg, checkpoint=ckpt_path,
                             sha256=sha(ckpt_path))

    joint_cfg = copy.deepcopy(records["joint"]["config"])
    forecast_cfg = copy.deepcopy(records["forecast_only"]["config"])
    joint_cfg.pop("experiment", None)
    forecast_cfg.pop("experiment", None)
    forecast_cfg["loss"]["method"] = "mse_only"
    require(joint_cfg == forecast_cfg, "Non-loss model/training configuration changed")
    return records


def evaluate_one(name, record, root):
    checkpoint = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
    require(int(checkpoint["epoch"]) == int(record["summary"]["best_epoch"]),
            f"{name}: wrong checkpoint epoch")
    model = CaseV2B2(to_namespace(record["config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    require(len(model.temporal_model.encoder.layers) == 4 and
            len(model.temporal_model.decoder.layers) == 4,
            "Architecture changed")
    model.to("cuda").eval()

    displacement = CaptureDisplacements(model)
    adjacent = CaptureAdjacent(displacement)
    result = evaluate_split(adjacent, root, "validation", torch.device("cuda"),
                            batch_size=8, max_batches=0)
    require(result["windows"] == 7100 and result["batches"] == 888 and
            not result["partial"] and set(map(int, result["subjects"])) == set(range(1, 6)),
            f"{name}: incorrect validation coverage")
    forecast_mse = sum(result["global"]["forecasting"][label]["mse"] for label in LABELS)
    expected = (record["summary"]["best_validation_forecast_mse"]
                if name == "forecast_only" else
                sum(record["summary"]["best_validation_metrics"]["forecasting"][label]["mse"]
                    for label in LABELS))
    require(math.isclose(forecast_mse, expected, rel_tol=1e-4, abs_tol=1e-5),
            f"{name}: frozen checkpoint forecast MSE mismatch")
    if name == "joint":
        require(math.isclose(result["checkpoint_objective_mse"],
                             record["summary"]["best_validation_combined_mse"],
                             rel_tol=1e-4, abs_tol=1e-5), "Joint combined objective mismatch")
    print(f"{name.upper()} VERIFIED: forecast_MSE={forecast_mse:.8f}", flush=True)
    return {
        "forecast_mse": forecast_mse,
        "global_forecast": result["global"]["forecasting"],
        "per_subject_forecast": {subject: values["forecasting"]
                                 for subject, values in result["per_subject"].items()},
        "per_horizon": result["per_horizon"],
        "within_horizon_change": result["within_horizon_change"],
        "per_window_trajectory_variation": result["per_window_trajectory_variation"],
        "adjacent_change": adjacent.summarize_adjacent(),
        "displacements": displacement.summarize(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("joint-run", "forecast-run", "dataset-root", "preflight", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    require(not args.output_dir.exists(), "Output already exists")
    records = verify(args)
    if args.preflight_only:
        print("FORECAST_ONLY_PAIR_PREFLIGHT_PASS: no model inference or writes")
        return
    require(torch.cuda.is_available(), "CUDA GPU required")

    results = {}
    for name in ("joint", "forecast_only"):
        results[name] = evaluate_one(name, records[name], args.dataset_root)
        torch.cuda.empty_cache()

    rows = []
    for label in LABELS:
        for horizon, offset in HORIZONS.items():
            j = results["joint"]["displacements"][label][horizon]
            f = results["forecast_only"]["displacements"][label][horizon]
            require(math.isclose(j["zero_change_mse"], f["zero_change_mse"],
                                 rel_tol=1e-9, abs_tol=1e-10), "GT displacement differs")
            rows.append({
                "emotion": label, "horizon": horizon, "offset": offset,
                "zero_change_mse": j["zero_change_mse"],
                "joint_skill": j["skill_vs_zero_change"],
                "forecast_only_skill": f["skill_vs_zero_change"],
                "joint_ccc": j["ccc"], "forecast_only_ccc": f["ccc"],
                "joint_pred_mean_abs_change": j["mean_abs_pred_change"],
                "forecast_only_pred_mean_abs_change": f["mean_abs_pred_change"],
                "true_mean_abs_change": j["mean_abs_true_change"],
            })

    report = {
        "status": "FORECAST_ONLY_PAIRED_EVALUATION_COMPLETE",
        "validation_subjects": [1, 2, 3, 4, 5], "validation_windows": 7100,
        "checkpoint_sha256": {name: records[name]["sha256"] for name in records},
        "best_epoch": {name: records[name]["summary"]["best_epoch"] for name in records},
        "results": results, "displacement_comparison": rows,
        "sealed_test_accessed": False,
        "limitations": ["One development fold, one seed", "Overlapping windows",
                        "Different checkpoint-selection criteria",
                        "Recognition head in forecast-only model is unsupervised",
                        "Full-recording physiological normalization is noncausal"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output_dir / "displacement.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# CASE-V2 — Joint vs forecasting-only frozen checkpoint evaluation", "",
             "Fold 1, 7,100 validation windows, subjects 1–5.", "",
             "## Absolute forecasting", "",
             "| Channel | Joint MSE | Forecast-only MSE | Joint CCC | Forecast-only CCC |",
             "|---|---:|---:|---:|---:|"]
    for label in LABELS:
        j = results["joint"]["global_forecast"][label]
        f = results["forecast_only"]["global_forecast"][label]
        lines.append(f"| {label} | {j['mse']:.6f} | {f['mse']:.6f} | {j['ccc']:.6f} | {f['ccc']:.6f} |")
    lines += ["", "## Displacement skill vs zero-change", "",
              "| Channel | Horizon | Joint skill | Forecast-only skill | Joint change CCC | Forecast-only change CCC |",
              "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['emotion']} | {row['horizon']} | {row['joint_skill']:+.7f} | "
                     f"{row['forecast_only_skill']:+.7f} | {row['joint_ccc']:+.7f} | "
                     f"{row['forecast_only_ccc']:+.7f} |")
    lines += ["", "## Adjacent change and within-window variation", "",
              "| Channel | Joint adjacent CCC | Forecast-only adjacent CCC | Joint SD ratio | Forecast-only SD ratio |",
              "|---|---:|---:|---:|---:|"]
    for label in LABELS:
        j, f = results["joint"], results["forecast_only"]
        lines.append(f"| {label} | {j['adjacent_change'][label]['ccc']:+.7f} | "
                     f"{f['adjacent_change'][label]['ccc']:+.7f} | "
                     f"{j['per_window_trajectory_variation'][label]['within_window_sd_ratio']:.6f} | "
                     f"{f['per_window_trajectory_variation'][label]['within_window_sd_ratio']:.6f} |")
    lines += ["", "## Subject-level forecasting MSE (sum of valence and arousal)", "",
              "| Subject | Joint | Forecast-only | Forecast-only minus joint |",
              "|---|---:|---:|---:|"]
    for subject in map(str, range(1, 6)):
        j = sum(results["joint"]["per_subject_forecast"][subject][label]["mse"] for label in LABELS)
        f = sum(results["forecast_only"]["per_subject_forecast"][subject][label]["mse"] for label in LABELS)
        lines.append(f"| {subject} | {j:.6f} | {f:.6f} | {f-j:+.6f} |")
    lines += ["", "Forecast-only recognition head was not trained; recognition-hold is excluded.",
              "Different checkpoint selection criteria confound causal attribution.",
              "No sealed test, no retraining, and no new data split.", ""]
    markdown = "\n".join(lines)
    (args.output_dir / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown, flush=True)
    print("FORECAST_ONLY_PAIRED_EVALUATION_COMPLETE", flush=True)

if __name__ == "__main__":
    main()
