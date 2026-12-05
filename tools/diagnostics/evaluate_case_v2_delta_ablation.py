"""Frozen V2 B2 baseline vs adjacent-delta-loss evaluation.

Reuses the existing full-split CASE-V2 B2 evaluator, recording
adjacent predictions during the same inference pass.

No training, no checkpoint modifications, no sealed test participants.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from tools.diagnostics.evaluate_case_v2_b2_checkpoint import (
    evaluate_split,
    metrics,
)
from training.base_training_script import to_namespace
from models.wrappers.case_v2_b2 import CaseV2B2

LABELS = ("valence", "arousal")
TASKS = ("recognition", "forecasting", "recognition_hold")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adjacent_metrics(truth, predicted):
    y = np.asarray(truth, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)

    require(y.shape == p.shape, "Adjacent delta shapes differ")
    require(y.ndim == 2 and y.shape[1] == 19,
            "Expected 19 adjacent changes per sample")

    result = metrics(y, p)
    zero_mse = float(np.mean(y ** 2))

    result["zero_change_mse"] = zero_mse
    result["model_minus_zero_change_mse"] = (
        result["mse"] - zero_mse
    )
    result["improvement_over_zero_change_fraction"] = (
        1.0 - result["mse"] / zero_mse
        if zero_mse > 0 else None
    )
    result["predicted_to_true_sd_ratio"] = (
        result["prediction_std"] / result["target_std"]
        if result["target_std"] > 0 else None
    )

    return result


class CaptureAdjacent(torch.nn.Module):
    """Observe predictions and labels without changing model outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.records = {
            label: {"truth": [], "prediction": []}
            for label in LABELS
        }

    def forward(self, batch):
        prediction = self.model(batch)

        for label in LABELS:
            p = prediction["forecasting"]["continuous"][label]
            y = batch["forecast_targets"]["continuous"][label]

            require(p.shape == y.shape, "Forecast shape mismatch")
            require(p.ndim == 2 and p.shape[1] == 20,
                    "Expected 20 future steps")

            dp = p[:, 1:] - p[:, :-1]
            dy = y[:, 1:] - y[:, :-1]

            self.records[label]["truth"].append(
                dy.detach().cpu().numpy()
            )
            self.records[label]["prediction"].append(
                dp.detach().cpu().numpy()
            )

        return prediction

    def summarize_adjacent(self):
        return {
            label: adjacent_metrics(
                np.concatenate(self.records[label]["truth"], axis=0),
                np.concatenate(self.records[label]["prediction"], axis=0),
            )
            for label in LABELS
        }


def verify(run_baseline, run_delta, preflight, root):
    gate = read(preflight)

    require(gate["status"] == "PASS", "Invalid Gate A report")
    require(gate["sealed_test_accessed"] is False,
            "Gate A sealed-test violation")
    require(
        (gate["epochs"], gate["batch_size"], gate["seed"])
        == (3, 8, 42),
        "Gate A protocol mismatch",
    )

    for split in ("train", "validation"):
        manifest = (
            root / "processed_v2" / "manifests"
            / f"fold1_{split}.csv"
        )
        require(
            sha(manifest) ==
            gate["splits"][split]["v2_manifest_sha256"],
            f"{split} manifest changed since Gate A",
        )

    records = {}

    for name, run, status in (
        ("baseline", run_baseline, "CONTROLLED_TRAINING_COMPLETE"),
        ("delta", run_delta, "DELTA_TRAINING_COMPLETE"),
    ):
        summary = read(run / "summary.json")
        protocol = read(run / "protocol.json")
        config = read(run / "config_used.json")

        require(summary["status"] == status,
                f"{name}: unexpected training status")
        require(summary["fold"] == 1 and
                summary["completed_epochs"] == 3,
                f"{name}: wrong fold/epoch budget")
        require(summary["trainable_parameters"] == 8123204,
                f"{name}: model architecture changed")
        require(config["history"]["enabled"] is False and
                config["history_encoder"]["enabled"] is False,
                f"{name}: privileged history enabled")
        require(
            config["training"]["epochs"] == 3
            and config["training"]["batch_size"] == 8,
            f"{name}: training budget differs",
        )
        require(
            config["runtime"]["seed"] == 42,
            f"{name}: seed differs",
        )
        require(
            (run / "best.pt").is_file(),
            f"{name}: selected checkpoint missing",
        )

        if name == "baseline":
            require(summary["sealed_test_accessed"] is False,
                    "Baseline sealed-test violation")
            require(protocol["sealed_test_accessed"] is False,
                    "Baseline protocol sealed-test violation")
            require(
                protocol["preflight_sha256"] == sha(preflight),
                "Baseline Gate A mismatch",
            )
            require(
                summary["matched_validation_windows"] == 7100,
                "Baseline validation coverage mismatch",
            )
            require(config["loss"]["method"] == "mse_only",
                    "Incorrect baseline loss")
        else:
            require(summary["test_set_accessed"] is False,
                    "Delta run sealed-test violation")
            require(protocol["test_set_accessed"] is False,
                    "Delta protocol sealed-test violation")
            require(
                protocol["gate_a_sha256"] == sha(preflight),
                "Delta Gate A mismatch",
            )
            require(
                summary["validation_windows"] == 7100,
                "Delta validation coverage mismatch",
            )
            require(
                config["loss"]["method"] ==
                "mse_plus_adjacent_delta"
                and config["loss"]["lambda_delta"] == 1.0,
                "Incorrect delta-loss experiment",
            )
            require(
                sha(run_baseline / "best.pt") ==
                protocol["baseline_checkpoint_sha256"],
                "Delta run references different baseline checkpoint",
            )

        records[name] = {
            "summary": summary,
            "protocol": protocol,
            "config": config,
            "checkpoint_sha256": sha(run / "best.pt"),
            "path": str(run.resolve()),
        }

    control_fields = (
        "dataset", "modalities", "model",
        "recognition", "forecasting",
        "history", "history_encoder",
        "recognition_head", "forecast_head",
        "training", "optimizer", "scheduler",
        "runtime", "validation_selection",
    )

    for key in control_fields:
        require(
            records["baseline"]["config"][key] ==
            records["delta"]["config"][key],
            f"Non-loss config differs: {key}",
        )

    return records


def compare(baseline, delta):
    require(
        baseline["windows"] == delta["windows"] == 7100,
        "Expected full validation coverage",
    )
    require(
        set(map(int, baseline["subjects"])) ==
        set(map(int, delta["subjects"])) ==
        set(range(1, 6)),
        "Validation participant mismatch",
    )
    require(
        baseline["partial"] is False and delta["partial"] is False,
        "Partial evaluation is not allowed",
    )

    global_rows = []
    subjects = []
    horizon = []
    dynamics = []

    for task in TASKS:
        for label in LABELS:
            b = baseline["global"][task][label]
            d = delta["global"][task][label]

            global_rows.append({
                "task": task,
                "emotion": label,
                "baseline_mse": b["mse"],
                "delta_mse": d["mse"],
                "delta_minus_baseline_mse": d["mse"] - b["mse"],
                "baseline_ccc": b["ccc"],
                "delta_ccc": d["ccc"],
            })

            for subject in range(1, 6):
                bsub = baseline["per_subject"][str(subject)][task][label]
                dsub = delta["per_subject"][str(subject)][task][label]

                subjects.append({
                    "subject": subject,
                    "task": task,
                    "emotion": label,
                    "baseline_mse": bsub["mse"],
                    "delta_mse": dsub["mse"],
                    "delta_minus_baseline_mse":
                        dsub["mse"] - bsub["mse"],
                    "baseline_ccc": bsub["ccc"],
                    "delta_ccc": dsub["ccc"],
                })

    for label in LABELS:
        for name, result in (
            ("baseline", baseline), ("delta", delta)
        ):
            f = result["global"]["forecasting"][label]["mse"]
            h = result["global"]["recognition_hold"][label]["mse"]

            dynamics.append({
                "model": name,
                "emotion": label,
                "forecast_minus_hold_mse": f - h,
                "first_step_relative_change_ccc":
                    result["within_horizon_change"][label]["ccc"],
                "trajectory_sd_ratio":
                    result["per_window_trajectory_variation"][label]
                    ["within_window_sd_ratio"],
                "adjacent_change_ccc":
                    result["adjacent_change"][label]["ccc"],
                "adjacent_change_mse":
                    result["adjacent_change"][label]["mse"],
                "zero_adjacent_change_mse":
                    result["adjacent_change"][label]["zero_change_mse"],
                "adjacent_minus_zero_mse":
                    result["adjacent_change"][label]
                    ["model_minus_zero_change_mse"],
                "adjacent_pred_true_sd_ratio":
                    result["adjacent_change"][label]
                    ["predicted_to_true_sd_ratio"],
            })

        b_steps = baseline["per_horizon"][label]
        d_steps = delta["per_horizon"][label]

        require(
            len(b_steps) == len(d_steps) == 20,
            "Forecast horizon mismatch",
        )

        for step, (b, d) in enumerate(zip(b_steps, d_steps), 1):
            horizon.append({
                "emotion": label,
                "step": step,
                "seconds": step * 0.5,
                "baseline_mse": b["mse"],
                "delta_mse": d["mse"],
                "delta_minus_baseline_mse": d["mse"] - b["mse"],
                "baseline_ccc": b["ccc"],
                "delta_ccc": d["ccc"],
            })

    return {
        "global": global_rows,
        "by_subject": subjects,
        "by_horizon": horizon,
        "dynamics": dynamics,
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in (
        "baseline-run", "delta-run", "dataset-root",
        "preflight", "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)

    args = parser.parse_args()

    require(not args.output_dir.exists(),
            "Refusing to overwrite previous evaluation")
    require(torch.cuda.is_available(), "CUDA allocation required")

    runs = verify(
        args.baseline_run, args.delta_run,
        args.preflight, args.dataset_root,
    )

    evaluated = {}

    for name, run in (
        ("baseline", args.baseline_run),
        ("delta", args.delta_run),
    ):
        entry = runs[name]

        # Trusted, project-generated checkpoints only.
        checkpoint = torch.load(
            run / "best.pt",
            map_location="cpu",
            weights_only=False,
        )

        require(
            int(checkpoint["epoch"]) ==
            int(entry["summary"]["best_epoch"]),
            f"{name}: selected epoch mismatch",
        )

        model = CaseV2B2(
            to_namespace(entry["config"])
        )
        model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )
        model = model.to("cuda").eval()

        capture = CaptureAdjacent(model).to("cuda")

        result = evaluate_split(
            capture,
            args.dataset_root,
            "validation",
            "cuda",
            batch_size=8,
            max_batches=0,
        )
        result["adjacent_change"] = capture.summarize_adjacent()

        require(
            math.isclose(
                result["checkpoint_objective_mse"],
                entry["summary"]["best_validation_combined_mse"],
                rel_tol=1e-4,
                abs_tol=1e-5,
            ),
            f"{name}: checkpoint validation score mismatch",
        )

        evaluated[name] = result

        print(
            f"{name.upper()} VERIFIED: "
            f"MSE={result['checkpoint_objective_mse']:.6f}",
            flush=True,
        )

        del capture, model, checkpoint
        torch.cuda.empty_cache()

    comparison = compare(evaluated["baseline"], evaluated["delta"])

    report = {
        "status": "V2_DELTA_ABLATION_EVALUATION_COMPLETE",
        "matched_validation_windows": 7100,
        "validation_subjects": [1, 2, 3, 4, 5],
        "runs": {
            name: {
                "path": entry["path"],
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "best_epoch": entry["summary"]["best_epoch"],
                "best_validation_combined_mse":
                    entry["summary"]["best_validation_combined_mse"],
            }
            for name, entry in runs.items()
        },
        "results": evaluated,
        "comparison": comparison,
        "limitations": [
            "Single fold and seed",
            "Nondeterministic GPU operations may affect reproducibility",
            "Validation also used for checkpoint selection",
            "Overlapping windows are correlated",
            "Full-recording physiological normalization is noncausal",
            "Adjacency at 2 Hz may have low signal-to-noise ratio",
            "No independent final test performed",
        ],
        "sealed_test_accessed": False,
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)

    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    for filename, rows in comparison.items():
        write_csv(args.output_dir / f"{filename}.csv", rows)

    lines = [
        "# CASE-V2 B2 — Adjacent-delta loss ablation",
        "",
        "7,100 matched validation windows, subjects 1–5.",
        "",
        "## Absolute recognition and forecasting",
        "",
        "| Task | Emotion | Baseline MSE | Δ-loss MSE | Difference | Baseline CCC | Δ-loss CCC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for item in comparison["global"]:
        lines.append(
            f"| {item['task']} | {item['emotion']} | "
            f"{item['baseline_mse']:.6f} | {item['delta_mse']:.6f} | "
            f"{item['delta_minus_baseline_mse']:+.6f} | "
            f"{item['baseline_ccc']:.6f} | {item['delta_ccc']:.6f} |"
        )

    lines += [
        "",
        "## Forecast dynamics",
        "",
        "| Model | Emotion | Forecast−hold MSE | Relative-change CCC | Trajectory SD ratio | Adjacent-change CCC | Adjacent−zero MSE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for item in comparison["dynamics"]:
        lines.append(
            f"| {item['model']} | {item['emotion']} | "
            f"{item['forecast_minus_hold_mse']:+.6f} | "
            f"{item['first_step_relative_change_ccc']:.7f} | "
            f"{item['trajectory_sd_ratio']:.6f} | "
            f"{item['adjacent_change_ccc']:.7f} | "
            f"{item['adjacent_minus_zero_mse']:+.8f} |"
        )

    lines += [
        "",
        "Negative adjacent−zero MSE means predicted changes beat",
        "the zero-change baseline. Positive values indicate worse results.",
        "",
        "## Interpretation safeguards",
        "",
        "- Increased motion alone is not forecasting skill.",
        "- Check adjacent-change CCC and error against zero-change.",
        "- Evaluate absolute MSE and recognition-hold jointly.",
        "- One development fold/seed cannot establish general superiority.",
        "- No sealed test subjects accessed.",
        "",
        "See comparison.json, by_subject.csv and by_horizon.csv.",
        "",
    ]

    summary = "\n".join(lines)

    (args.output_dir / "comparison.md").write_text(
        summary, encoding="utf-8"
    )

    print(summary, flush=True)
    print("V2_DELTA_ABLATION_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
