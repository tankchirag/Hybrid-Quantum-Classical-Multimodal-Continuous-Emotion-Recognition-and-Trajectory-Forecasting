"""Frozen V2 checkpoint evaluation of multi-horizon emotion displacements.

Validation subjects 1-5 only. Compares forecast displacement from
first future prediction with zero displacement at 2, 5 and 9.5 sec.
Uses existing model inference and evaluator; never trains.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import (
    evaluate_split,
    metrics,
)
from tools.diagnostics.evaluate_case_v2_delta_ablation import verify

HORIZONS = {"2_seconds": 4, "5_seconds": 10, "9_5_seconds": 19}
LABELS = ("valence", "arousal")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def displacement_metrics(truth, predicted):
    y = np.asarray(truth, dtype=np.float64).reshape(-1)
    p = np.asarray(predicted, dtype=np.float64).reshape(-1)
    require(y.size > 0 and y.shape == p.shape, "Invalid displacement arrays")
    require(np.isfinite(y).all() and np.isfinite(p).all(),
            "Nonfinite displacement values")

    result = metrics(y, p)
    zero_mse = float(np.mean(y * y))
    result["zero_change_mse"] = zero_mse
    result["model_minus_zero_mse"] = result["mse"] - zero_mse
    result["skill_vs_zero_change"] = (
        1.0 - result["mse"] / zero_mse
        if zero_mse > 0 else None
    )
    result["mean_abs_true_change"] = float(np.abs(y).mean())
    result["mean_abs_pred_change"] = float(np.abs(p).mean())
    result["true_large_change_fraction"] = float(
        (np.abs(y) > 0.05).mean()
    )
    result["pred_large_change_fraction"] = float(
        (np.abs(p) > 0.05).mean()
    )
    return result


class CaptureDisplacements(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.records = {
            label: {
                horizon: {"truth": [], "prediction": []}
                for horizon in HORIZONS
            }
            for label in LABELS
        }

    def forward(self, batch):
        outputs = self.model(batch)

        for label in LABELS:
            p = outputs["forecasting"]["continuous"][label]
            y = batch["forecast_targets"]["continuous"][label]

            require(p.shape == y.shape and p.ndim == 2,
                    "Forecast/target shape mismatch")
            require(p.shape[1] == 20,
                    "Expected 20 future steps")

            for horizon, offset in HORIZONS.items():
                true_change = y[:, offset] - y[:, 0]
                pred_change = p[:, offset] - p[:, 0]
                self.records[label][horizon]["truth"].append(
                    true_change.detach().cpu().numpy()
                )
                self.records[label][horizon]["prediction"].append(
                    pred_change.detach().cpu().numpy()
                )

        return outputs

    def summarize(self):
        return {
            label: {
                horizon: displacement_metrics(
                    np.concatenate(items["truth"]),
                    np.concatenate(items["prediction"]),
                )
                for horizon, items in horizons.items()
            }
            for label, horizons in self.records.items()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "baseline-run", "delta-run", "dataset-root",
        "preflight", "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    require(not args.output_dir.exists(),
            "Refusing to overwrite an existing report")
    require(torch.cuda.is_available(), "CUDA allocation required")

    runs = verify(
        args.baseline_run,
        args.delta_run,
        args.preflight,
        args.dataset_root,
    )

    results = {}
    objective_scores = {}

    for name, run in (
        ("baseline", args.baseline_run),
        ("delta", args.delta_run),
    ):
        entry = runs[name]

        # Load only trusted checkpoints from the existing project runs.
        checkpoint = torch.load(
            run / "best.pt",
            map_location="cpu",
            weights_only=False,
        )

        require(
            int(checkpoint["epoch"]) ==
            int(entry["summary"]["best_epoch"]),
            f"{name}: selected checkpoint epoch mismatch",
        )

        model = CaseV2B2(to_namespace(entry["config"]))
        model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )
        model.to("cuda").eval()

        capture = CaptureDisplacements(model).to("cuda")

        result = evaluate_split(
            capture,
            args.dataset_root,
            "validation",
            "cuda",
            batch_size=8,
            max_batches=0,
        )

        actual = result["checkpoint_objective_mse"]
        expected = entry["summary"]["best_validation_combined_mse"]

        require(
            math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-5),
            f"{name}: checkpoint MSE failed verification",
        )
        require(
            result["windows"] == 7100 and not result["partial"],
            f"{name}: incomplete validation evaluation",
        )

        results[name] = capture.summarize()
        objective_scores[name] = actual
        for label in LABELS:
            for horizon in HORIZONS:
                require(
                    results[name][label][horizon]["n"] == 7100,
                    "Incomplete displacement metric",
                )

        print(
            f"{name.upper()} VERIFIED: "
            f"global_MSE={actual:.6f}",
            flush=True,
        )
        del capture, model, checkpoint
        torch.cuda.empty_cache()

    rows = []

    for label in LABELS:
        for horizon, offset in HORIZONS.items():
            b = results["baseline"][label][horizon]
            d = results["delta"][label][horizon]

            require(
                math.isclose(
                    b["zero_change_mse"],
                    d["zero_change_mse"],
                    rel_tol=1e-9,
                    abs_tol=1e-10,
                ),
                "Ground-truth displacement changed between evaluations",
            )

            rows.append({
                "label": label,
                "horizon": horizon,
                "offset_steps": offset,
                "zero_change_mse": b["zero_change_mse"],
                "baseline_mse": b["mse"],
                "delta_mse": d["mse"],
                "baseline_skill_vs_zero": b["skill_vs_zero_change"],
                "delta_skill_vs_zero": d["skill_vs_zero_change"],
                "baseline_change_ccc": b["ccc"],
                "delta_change_ccc": d["ccc"],
                "baseline_mean_abs_pred_change":
                    b["mean_abs_pred_change"],
                "delta_mean_abs_pred_change":
                    d["mean_abs_pred_change"],
                "true_mean_abs_change":
                    b["mean_abs_true_change"],
                "true_large_change_fraction":
                    b["true_large_change_fraction"],
            })

    report = {
        "status": "MULTISCALE_DISPLACEMENT_EVALUATION_COMPLETE",
        "scope": "CASE Fold-1 validation subjects 1-5",
        "windows": 7100,
        "change_anchor":
            "first future prediction; corresponding true future label used only as evaluation target",
        "objective_scores": objective_scores,
        "checkpoint_sha256": {
            name: runs[name]["checkpoint_sha256"]
            for name in ("baseline", "delta")
        },
        "results": results,
        "comparison": rows,
        "sealed_test_accessed": False,
        "cautions": [
            "Single fold and seed",
            "Overlapping windows are correlated",
            "Validation was used for checkpoint selection",
            "A larger target change does not guarantee predictability",
            "Full-recording physiological normalization is noncausal",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)

    (args.output_dir / "displacement.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    with (args.output_dir / "displacement.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# CASE-V2 B2 — Multi-horizon displacement diagnostic",
        "",
        "7,100 Fold-1 validation windows, subjects 1–5.",
        "",
        "**Skill = 1 − model change MSE / zero-change MSE.**",
        "Positive skill means better than predicting zero change.",
        "",
        "| Emotion | Horizon | True mean abs Δ | Zero MSE | Baseline skill | Δ-loss skill | Baseline CCC | Δ-loss CCC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for item in rows:
        lines.append(
            f"| {item['label']} | {item['horizon']} | "
            f"{item['true_mean_abs_change']:.6f} | "
            f"{item['zero_change_mse']:.6f} | "
            f"{item['baseline_skill_vs_zero']:+.6f} | "
            f"{item['delta_skill_vs_zero']:+.6f} | "
            f"{item['baseline_change_ccc']:+.7f} | "
            f"{item['delta_change_ccc']:+.7f} |"
        )

    lines.extend([
        "",
        "Forecast displacements are computed from predictions only.",
        "No oracle future label is supplied to the model.",
        "The first future label is used solely for diagnostic targets.",
        "",
        "Single fold/seed; no sealed subjects accessed.",
        "",
    ])

    markdown = "\n".join(lines)
    (args.output_dir / "displacement.md").write_text(markdown)
    print(markdown, flush=True)
    print("MULTISCALE_DISPLACEMENT_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
