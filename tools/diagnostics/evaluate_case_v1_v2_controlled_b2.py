"""Frozen-checkpoint evaluation of controlled CASE-V1/V2 B2 Fold 1.

Reuses existing validated inference/metric implementations.
No training or modifications to checkpoints/datasets.
Only development validation participants 1-5.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from tools.diagnostics.compare_case_v1_v2_b2_matched import (
    matching_keys, select_v1_windows, evaluate_v1,
)
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import (
    evaluate_split,
)

LABELS = ("valence", "arousal")
TASKS = ("recognition", "forecasting", "recognition_hold")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_runs(v1run, v2run, preflight, v1fold, v2root):
    gate = read(preflight)
    require(gate["status"] == "PASS", "Invalid Gate A")
    require(gate["sealed_test_accessed"] is False,
            "Gate A test isolation unverified")
    require(
        (gate["epochs"], gate["batch_size"], gate["seed"])
        == (3, 8, 42),
        "Unexpected controlled experiment protocol",
    )

    for split in ("train", "validation"):
        for prefix, path in (
            ("v1", v1fold / "manifests" / f"{split}_manifest.csv"),
            ("v2", v2root / "processed_v2" / "manifests"
             / f"fold1_{split}.csv"),
        ):
            require(
                sha(path) ==
                gate["splits"][split][f"{prefix}_manifest_sha256"],
                f"{prefix}/{split}: manifest changed",
            )

    runs = {}
    configs = {}

    for name, run, params in (
        ("v1", v1run, 8215876),
        ("v2", v2run, 8123204),
    ):
        summary = read(run / "summary.json")
        protocol = read(run / "protocol.json")
        cfg = read(run / "config_used.json")

        require(summary["status"] == "CONTROLLED_TRAINING_COMPLETE",
                f"{name}: training incomplete")
        require(summary["model"] == name and
                protocol["model"] == name,
                f"{name}: incorrect model")
        require(summary["fold"] == protocol["fold"] == 1,
                f"{name}: wrong fold")
        require(summary["completed_epochs"] == 3,
                f"{name}: incomplete epochs")
        require(summary["trainable_parameters"] ==
                protocol["trainable_parameters"] == params,
                f"{name}: unexpected parameter count")
        require(summary["sealed_test_accessed"] is False and
                protocol["sealed_test_accessed"] is False,
                f"{name}: test isolation unverified")
        require(summary["history_label_input_enabled"] is False,
                f"{name}: history enabled")
        require(cfg["history"]["enabled"] is False and
                cfg["history_encoder"]["enabled"] is False,
                f"{name}: privileged history pathway")
        require(summary["matched_training_windows"] == 28400 and
                summary["matched_validation_windows"] == 7100,
                f"{name}: unexpected window counts")
        require(protocol["preflight_sha256"] == sha(preflight),
                f"{name}: Gate A report mismatch")
        require(protocol["data_identity"]["train_schedule_sha256"] ==
                {str(k): v["sha256"]
                 for k, v in gate["batch_schedules"].items()
                 if k.isdigit()},
                f"{name}: training schedule differs")

        require(
            cfg["training"]["epochs"] == 3 and
            cfg["training"]["batch_size"] == 8 and
            cfg["training"]["max_train_batches"] is None and
            cfg["training"]["max_val_batches"] is None,
            f"{name}: training budget differs",
        )
        require(cfg["model"]["dropout"] == 0.15,
                f"{name}: dropout differs")
        require(cfg["optimizer"]["name"].lower() == "adamw" and
                math.isclose(cfg["optimizer"]["lr"], 1e-4) and
                math.isclose(cfg["optimizer"]["weight_decay"], 1e-4),
                f"{name}: optimizer differs")
        require(cfg["loss"]["method"] == "mse_only",
                f"{name}: loss differs")

        require((run / "best.pt").is_file(),
                f"{name}: missing checkpoint")

        runs[name] = {
            "summary": summary,
            "protocol": protocol,
            "checkpoint_sha256": sha(run / "best.pt"),
            "path": str(run.resolve()),
        }
        configs[name] = cfg

    # These are the protocol-controlled quantities, not the
    # inherently different encoder/representation definitions.
    for field in ("optimizer", "scheduler", "loss",
                  "training", "forecasting", "modalities"):
        require(configs["v1"][field] == configs["v2"][field],
                f"Controlled configuration differs: {field}")

    return runs, configs


def compare_results(v1, v2):
    require(v1["windows"] == v2["windows"] == 7100,
            "Incorrect matched validation coverage")
    require(set(map(int, v1["subjects"])) ==
            set(map(int, v2["subjects"])) ==
            set(range(1, 6)),
            "Incorrect validation participant coverage")
    require(v2["partial"] is False,
            "Partial V2 evaluation")

    global_rows = []
    subject_rows = []
    horizon_rows = []
    dynamics_rows = []

    for task in TASKS:
        for label in LABELS:
            a = v1["global"][task][label]
            b = v2["global"][task][label]
            global_rows.append({
                "task": task, "label": label,
                "v1_mse": a["mse"], "v2_mse": b["mse"],
                "v2_minus_v1_mse": b["mse"] - a["mse"],
                "v1_ccc": a["ccc"], "v2_ccc": b["ccc"],
                "v2_minus_v1_ccc": b["ccc"] - a["ccc"],
            })

            for subject in range(1, 6):
                a = v1["per_subject"][str(subject)][task][label]
                b = v2["per_subject"][str(subject)][task][label]
                subject_rows.append({
                    "subject": subject, "task": task, "label": label,
                    "v1_mse": a["mse"], "v2_mse": b["mse"],
                    "v2_minus_v1_mse": b["mse"] - a["mse"],
                    "v1_ccc": a["ccc"], "v2_ccc": b["ccc"],
                })

    for label in LABELS:
        for name, result in (("v1", v1), ("v2", v2)):
            f = result["global"]["forecasting"][label]["mse"]
            h = result["global"]["recognition_hold"][label]["mse"]
            change = result["within_horizon_change"][label]
            variation = result["per_window_trajectory_variation"][label]

            dynamics_rows.append({
                "model": name,
                "label": label,
                "forecast_mse": f,
                "recognition_hold_mse": h,
                "forecast_minus_hold_mse": f - h,
                "future_change_ccc": change["ccc"],
                "future_change_rmse": change["rmse"],
                "pred_true_trajectory_sd_ratio":
                    variation["within_window_sd_ratio"],
            })

        left = v1["per_horizon"][label]
        right = v2["per_horizon"][label]
        require(len(left) == len(right) == 20,
                "Incorrect forecast horizon length")

        for idx, (a, b) in enumerate(zip(left, right), 1):
            horizon_rows.append({
                "label": label, "horizon_step": idx,
                "seconds": idx * 0.5,
                "v1_mse": a["mse"], "v2_mse": b["mse"],
                "v2_minus_v1_mse": b["mse"] - a["mse"],
                "v1_ccc": a["ccc"], "v2_ccc": b["ccc"],
            })

    return {
        "global": global_rows,
        "by_subject": subject_rows,
        "by_horizon": horizon_rows,
        "dynamics": dynamics_rows,
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "v1-run", "v2-run", "v1-fold",
        "v2-root", "preflight", "output-dir",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    require(not args.output_dir.exists(),
            "Refusing to overwrite previous evaluation")

    import torch
    from datasets.wrappers.case_training_dataset import CaseTrainingDataset
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
    from models.wrappers.case_v2_b2 import CaseV2B2

    require(torch.cuda.is_available(), "CUDA allocation required")
    device = torch.device("cuda")

    runs, configs = verify_runs(
        args.v1_run, args.v2_run, args.preflight,
        args.v1_fold, args.v2_root,
    )

    v2_manifest = (
        args.v2_root / "processed_v2" /
        "manifests" / "fold1_validation.csv"
    )
    keys = matching_keys(v2_manifest)

    dataset = CaseTrainingDataset(args.v1_fold, split="val")
    selected = select_v1_windows(dataset, keys)
    require(len(dataset) == 7140 and len(selected) == 7100,
            "Unexpected V1 selected sample count")

    results = {}

    for name, constructor in (
        ("v1", FixedNoHistoryB2),
        ("v2", CaseV2B2),
    ):
        run = args.v1_run if name == "v1" else args.v2_run
        checkpoint = torch.load(
            run / "best.pt",
            map_location="cpu",
            weights_only=False,
        )
        require(
            int(checkpoint["epoch"]) ==
            int(runs[name]["summary"]["best_epoch"]),
            f"{name}: checkpoint epoch does not match summary",
        )

        model = constructor(to_namespace(configs[name]))
        require(getattr(model, "history_enabled", True) is False,
                f"{name}: history pathway enabled")
        model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )
        model.to(device).eval()

        if name == "v1":
            evaluation = evaluate_v1(
                model, dataset, selected, 8, device
            )
        else:
            evaluation = evaluate_split(
                model, args.v2_root, "validation",
                device, 8, 0,
            )

        require(
            math.isclose(
                evaluation["checkpoint_objective_mse"],
                runs[name]["summary"]["best_validation_combined_mse"],
                rel_tol=1e-4, abs_tol=1e-5,
            ),
            f"{name}: frozen checkpoint MSE differs from training",
        )

        results[name] = evaluation
        print(
            f"{name.upper()} VERIFIED: "
            f"MSE={evaluation['checkpoint_objective_mse']:.6f}",
            flush=True,
        )
        del model, checkpoint
        torch.cuda.empty_cache()

    comparison = compare_results(results["v1"], results["v2"])

    report = {
        "status": "CONTROLLED_EVALUATION_COMPLETE",
        "comparison_type":
            "Protocol-controlled Fold-1, independently selected checkpoints",
        "matched_validation_windows": 7100,
        "validation_subjects": [1, 2, 3, 4, 5],
        "training_protocol": {
            "epochs": 3,
            "batch_size": 8,
            "seed": 42,
            "dropout": 0.15,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
        },
        "runs": runs,
        "results": results,
        "comparison": comparison,
        "limitations": [
            "Only Fold 1 and seed 42",
            "Checkpoint epochs differ due to validation selection",
            "Encoder architecture and parameter counts differ",
            "Full-recording preprocessing normalization is noncausal",
            "Overlapping windows are not independent samples",
            "Validation was also used for checkpoint selection",
        ],
        "sealed_test_accessed": False,
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)

    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    for name, rows in comparison.items():
        write_csv(args.output_dir / f"{name}.csv", rows)

    lines = [
        "# CASE-V1/V2 — Controlled B2 Fold-1 evaluation",
        "",
        "**28,400 matched training windows; 7,100 matched validation windows.**",
        "Training protocol matched; encoder architectures not capacity-matched.",
        "",
        "## Absolute emotion estimation",
        "",
        "| Task | Emotion | V1 MSE | V2 MSE | V2−V1 | V1 CCC | V2 CCC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for item in comparison["global"]:
        lines.append(
            f"| {item['task']} | {item['label']} | "
            f"{item['v1_mse']:.6f} | {item['v2_mse']:.6f} | "
            f"{item['v2_minus_v1_mse']:+.6f} | "
            f"{item['v1_ccc']:.5f} | {item['v2_ccc']:.5f} |"
        )

    lines.extend([
        "", "## Genuine future-change forecasting",
        "",
        "| Model | Emotion | Forecast−hold MSE | Change CCC | Trajectory SD ratio |",
        "|---|---|---:|---:|---:|",
    ])

    for item in comparison["dynamics"]:
        lines.append(
            f"| {item['model'].upper()} | {item['label']} | "
            f"{item['forecast_minus_hold_mse']:+.6f} | "
            f"{item['future_change_ccc']:.7f} | "
            f"{item['pred_true_trajectory_sd_ratio']:.6f} |"
        )

    lines.extend([
        "",
        "Positive forecast-minus-hold MSE means forecasting is worse",
        "than repeating the model-recognized current emotion.",
        "",
        "## Scientific limitations",
        "",
        "- Only one held-out participant fold and one seed.",
        "- Encoder architectures and parameter counts differ.",
        "- Full-recording normalization is not strictly causal.",
        "- Validation is used for checkpoint selection.",
        "- Pooled forecast CCC does not prove trajectory skill.",
        "- No sealed test subjects were accessed.",
        "",
        "See by_subject.csv and by_horizon.csv for diagnostic detail.",
        "",
    ])

    text = "\n".join(lines)
    (args.output_dir / "comparison.md").write_text(text)
    print(text, flush=True)
    print("CONTROLLED_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
