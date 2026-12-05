"""Frozen four-layer versus two-layer CASE-V2 B2 evaluation.

Uses existing complete validation evaluator and displacement metrics.
No training or checkpoint modifications. Subjects 1-5 only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from models.wrappers.case_v2_b2 import CaseV2B2
from training.train_case_v2_b2_decoder_depth import (
    TwoLayerDecoderCaseV2B2,
)
from training.base_training_script import to_namespace
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import evaluate_split
from tools.diagnostics.evaluate_case_multiscale_displacement import (
    CaptureDisplacements,
    HORIZONS,
)
from tools.diagnostics.audit_case_v2_decoder_collapse import VariationStats


LABELS = ("valence", "arousal")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(args):
    gate = read(args.preflight)
    require(gate["status"] == "PASS", "Gate A failed")
    require(gate["sealed_test_accessed"] is False,
            "Gate A test isolation failed")
    require((gate["seed"], gate["batch_size"], gate["epochs"])
            == (42, 8, 3), "Incorrect Gate A protocol")

    for split in ("train", "validation"):
        manifest = (
            args.dataset_root / "processed_v2" / "manifests"
            / f"fold1_{split}.csv"
        )
        require(
            digest(manifest) ==
            gate["splits"][split]["v2_manifest_sha256"],
            f"{split} manifest changed",
        )

    records = {}
    for name, run, status, parameters, layers in (
        ("baseline", args.baseline_run,
         "CONTROLLED_TRAINING_COMPLETE", 8123204, 4),
        ("depth2", args.depth_run,
         "DECODER_DEPTH_TRAINING_COMPLETE", 6016324, 2),
    ):
        summary = read(run / "summary.json")
        protocol = read(run / "protocol.json")
        cfg = read(run / "config_used.json")

        require(summary["status"] == status,
                f"{name}: training incomplete")
        require(summary["fold"] == 1
                and summary["completed_epochs"] == 3,
                f"{name}: wrong fold/epochs")
        require(summary["trainable_parameters"] == parameters,
                f"{name}: parameter mismatch")
        require(summary["history_label_input_enabled"] is False,
                f"{name}: history enabled")
        require(cfg["loss"]["method"] == "mse_only",
                f"{name}: loss changed")
        require(cfg["history"]["enabled"] is False
                and cfg["history_encoder"]["enabled"] is False,
                f"{name}: privileged labels enabled")
        require((run / "best.pt").is_file(),
                f"{name}: checkpoint missing")

        if name == "baseline":
            require(summary["sealed_test_accessed"] is False
                    and protocol["sealed_test_accessed"] is False,
                    "Baseline test isolation violated")
            require(protocol["preflight_sha256"] ==
                    digest(args.preflight),
                    "Baseline Gate A mismatch")
            require(summary["matched_validation_windows"] == 7100,
                    "Baseline validation mismatch")
        else:
            require(summary["test_set_accessed"] is False
                    and protocol["sealed_test_accessed"] is False,
                    "Depth run test isolation violated")
            require(protocol["gate_a_sha256"] ==
                    digest(args.preflight),
                    "Depth Gate A mismatch")
            require(summary["validation_windows"] == 7100,
                    "Depth validation mismatch")
            require(summary["encoder_layers"] == 4
                    and summary["decoder_layers"] == layers,
                    "Depth contract mismatch")
            require(
                protocol["baseline_checkpoint_sha256"] ==
                digest(args.baseline_run / "best.pt"),
                "Depth run compared with different baseline",
            )
            require(
                protocol["data_identity"]["train_schedule_sha256"] ==
                {
                    key: value["sha256"]
                    for key, value in gate["batch_schedules"].items()
                    if key.isdigit()
                },
                "Depth training schedule mismatch",
            )

        records[name] = {
            "summary": summary,
            "protocol": protocol,
            "config": cfg,
            "checkpoint_sha256": digest(run / "best.pt"),
            "path": str(run.resolve()),
        }

    baseline_cfg = dict(records["baseline"]["config"])
    depth_cfg = dict(records["depth2"]["config"])

    for cfg in (baseline_cfg, depth_cfg):
        cfg.pop("experiment", None)
        cfg.pop("decoder_depth_ablation", None)

    require(baseline_cfg == depth_cfg,
            "Non-depth configuration mismatch")

    return records


class DepthCapture(CaptureDisplacements):
    """Reuse displacement capture and observe final decoder states."""

    def __init__(self, model):
        super().__init__(model)
        self.decoder_stats = VariationStats()
        self.decoder_calls = 0

        def observe(module, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            self.decoder_stats.add(tensor)
            self.decoder_calls += 1

        self.handle = model.temporal_model.decoder.register_forward_hook(
            observe
        )

    def close(self):
        self.handle.remove()


def run_one(name, run, record, device):
    checkpoint = torch.load(
        run / "best.pt",
        map_location="cpu",
        weights_only=False,  # Trusted project-generated checkpoint.
    )

    require(
        int(checkpoint["epoch"]) ==
        int(record["summary"]["best_epoch"]),
        f"{name}: selected epoch mismatch",
    )

    constructor = (
        CaseV2B2 if name == "baseline"
        else TwoLayerDecoderCaseV2B2
    )
    model = constructor(to_namespace(record["config"]))
    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    model.to(device).eval()

    expected_depth = 4 if name == "baseline" else 2
    require(
        len(model.temporal_model.encoder.layers) == 4 and
        len(model.temporal_model.decoder.layers) == expected_depth,
        "Loaded model depth mismatch",
    )

    queries = VariationStats()
    queries.add(model.temporal_model.query_tokens.detach().unsqueeze(0))

    capture = DepthCapture(model).to(device)
    try:
        evaluated = evaluate_split(
            capture,
            run_one.dataset_root,
            "validation",
            device,
            batch_size=8,
            max_batches=0,
        )
    finally:
        capture.close()

    require(
        evaluated["windows"] == 7100
        and evaluated["partial"] is False
        and capture.decoder_calls == 888,
        f"{name}: incomplete validation",
    )
    require(
        set(map(int, evaluated["subjects"])) == set(range(1, 6)),
        f"{name}: validation participants changed",
    )

    score = evaluated["checkpoint_objective_mse"]
    require(
        math.isclose(
            score,
            record["summary"]["best_validation_combined_mse"],
            rel_tol=1e-4, abs_tol=1e-5,
        ),
        f"{name}: checkpoint score does not reproduce",
    )

    result = {
        "objective_mse": score,
        "global": evaluated["global"],
        "within_horizon_change": evaluated["within_horizon_change"],
        "per_window_trajectory_variation":
            evaluated["per_window_trajectory_variation"],
        "displacement": capture.summarize(),
        "query_variation": queries.result(),
        "decoder_variation": capture.decoder_stats.result(),
        "per_subject": evaluated["per_subject"],
        "per_horizon": evaluated["per_horizon"],
    }

    print(
        f"{name.upper()} VERIFIED: "
        f"combined_MSE={score:.6f}",
        flush=True,
    )

    del capture, model, checkpoint
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "baseline-run", "depth-run", "dataset-root",
        "preflight", "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    require(not args.output_dir.exists(),
            "Refusing to overwrite an existing report")
    require(torch.cuda.is_available(), "CUDA allocation required")
    records = verify(args)

    run_one.dataset_root = args.dataset_root
    device = torch.device("cuda")

    results = {
        "baseline": run_one(
            "baseline", args.baseline_run,
            records["baseline"], device,
        ),
        "depth2": run_one(
            "depth2", args.depth_run,
            records["depth2"], device,
        ),
    }

    rows = []
    for label in LABELS:
        for horizon, offset in HORIZONS.items():
            b = results["baseline"]["displacement"][label][horizon]
            d = results["depth2"]["displacement"][label][horizon]

            require(
                math.isclose(
                    b["zero_change_mse"],
                    d["zero_change_mse"],
                    rel_tol=1e-9, abs_tol=1e-10,
                ),
                "Ground-truth labels differ between runs",
            )

            rows.append({
                "emotion": label,
                "horizon": horizon,
                "offset_steps": offset,
                "zero_change_mse": b["zero_change_mse"],
                "baseline_skill": b["skill_vs_zero_change"],
                "depth2_skill": d["skill_vs_zero_change"],
                "baseline_change_ccc": b["ccc"],
                "depth2_change_ccc": d["ccc"],
                "baseline_change_mse": b["mse"],
                "depth2_change_mse": d["mse"],
                "true_mean_abs_change": b["mean_abs_true_change"],
                "baseline_mean_abs_pred_change":
                    b["mean_abs_pred_change"],
                "depth2_mean_abs_pred_change":
                    d["mean_abs_pred_change"],
            })

    report = {
        "status": "DECODER_DEPTH_FROZEN_EVALUATION_COMPLETE",
        "fold": 1,
        "validation_subjects": [1, 2, 3, 4, 5],
        "validation_windows": 7100,
        "checkpoints": {
            name: {
                "path": item["path"],
                "sha256": item["checkpoint_sha256"],
                "best_epoch": item["summary"]["best_epoch"],
            }
            for name, item in records.items()
        },
        "results": results,
        "displacement_comparison": rows,
        "sealed_test_accessed": False,
        "limitations": [
            "Single subject-disjoint fold and seed",
            "Overlapping validation windows are correlated",
            "Validation used for checkpoint selection",
            "Decoder depth also changes parameter count",
            "Within-layer variation is not forecasting accuracy",
            "Physiological normalization remains noncausal",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    with (args.output_dir / "displacement.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# CASE-V2 B2 — Four-layer vs two-layer decoder",
        "",
        "7,100 matched validation windows, subjects 1–5.",
        "",
        "## Absolute prediction",
        "",
        "| Metric | Four layers | Two layers |",
        "|---|---:|---:|",
    ]

    for task in ("recognition", "forecasting", "recognition_hold"):
        for label in LABELS:
            b = results["baseline"]["global"][task][label]
            d = results["depth2"]["global"][task][label]
            for metric in ("mse", "ccc"):
                lines.append(
                    f"| {task}/{label} {metric} | "
                    f"{b[metric]:.6f} | {d[metric]:.6f} |"
                )

    lines += [
        "",
        "## Multi-horizon displacement",
        "",
        "Skill = 1 - predicted-change MSE / zero-change MSE.",
        "Positive skill beats zero-change; negative skill is worse.",
        "",
        "| Emotion | Horizon | Four-layer skill | Two-layer skill | Four-layer change CCC | Two-layer change CCC |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            f"| {r['emotion']} | {r['horizon']} | "
            f"{r['baseline_skill']:+.7f} | "
            f"{r['depth2_skill']:+.7f} | "
            f"{r['baseline_change_ccc']:+.7f} | "
            f"{r['depth2_change_ccc']:+.7f} |"
        )

    lines += [
        "",
        "## Decoder output variation",
        "",
        "| Model | RMS horizon SD | Relative variation |",
        "|---|---:|---:|",
    ]

    for name in ("baseline", "depth2"):
        stats = results[name]["decoder_variation"]
        lines.append(
            f"| {name} | "
            f"{stats['rms_within_horizon_sd']:.8f} | "
            f"{stats['relative_horizon_variation']:.8f} |"
        )

    lines += [
        "",
        "## Recognition-hold comparison",
        "",
        "| Emotion | Four-layer forecast−hold MSE | Two-layer forecast−hold MSE |",
        "|---|---:|---:|",
    ]

    for label in LABELS:
        differences = []
        for name in ("baseline", "depth2"):
            global_metrics = results[name]["global"]
            difference = (
                global_metrics["forecasting"][label]["mse"]
                - global_metrics["recognition_hold"][label]["mse"]
            )
            differences.append(difference)
        lines.append(
            f"| {label} | {differences[0]:+.6f} | "
            f"{differences[1]:+.6f} |"
        )

    lines += [
        "",
        "## Limitations",
        "",
        "One development fold and seed; no sealed-test evaluation.",
        "Improved decoder variation alone does not demonstrate",
        "correct future emotional-change prediction.",
        "",
    ]

    markdown = "\n".join(lines)
    (args.output_dir / "comparison.md").write_text(
        markdown, encoding="utf-8"
    )

    print(markdown, flush=True)
    print("DECODER_DEPTH_FROZEN_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
