"""Frozen joint versus recognition-only CASE-V2 B2 validation evaluation.

Uses established evaluate_split metric definitions. No training; no test access.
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
from training.base_training_script import to_namespace
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import evaluate_split

LABELS = ("valence", "arousal")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(args):
    require(not args.output_dir.exists(), "Report destination exists: refusing overwrite")
    require(args.dataset_root.is_dir(), "Missing dataset root")
    gate = read(args.preflight)
    require(gate["status"] == "PASS", "Gate A did not pass")
    require(gate["sealed_test_accessed"] is False, "Gate A test isolation violation")
    require((gate["seed"], gate["batch_size"], gate["epochs"]) == (42, 8, 3),
            "Unexpected controlled schedule")
    for split in ("train", "validation"):
        manifest = args.dataset_root / "processed_v2" / "manifests" / f"fold1_{split}.csv"
        require(sha(manifest) == gate["splits"][split]["v2_manifest_sha256"],
                f"Modified {split} manifest")
    records = {}
    for name, run, status in (
        ("joint", args.joint_run, "CONTROLLED_TRAINING_COMPLETE"),
        ("recognition_only", args.recognition_run, "RECOGNITION_ONLY_TRAINING_COMPLETE"),
    ):
        require(run.is_dir() and (run / "best.pt").is_file(), f"{name} run/checkpoint missing")
        summary = read(run / "summary.json")
        protocol = read(run / "protocol.json")
        config = read(run / "config_used.json")
        require(summary["status"] == status and summary["fold"] == 1
                and summary["completed_epochs"] == 3, f"{name}: invalid run")
        require(summary["trainable_parameters"] == 8123204,
                f"{name}: architecture changed")
        require(config["runtime"]["seed"] == 42
                and config["training"]["batch_size"] == 8
                and config["training"]["epochs"] == 3,
                f"{name}: controlled configuration changed")
        require(config["history"]["enabled"] is False
                and config["history_encoder"]["enabled"] is False,
                f"{name}: privileged history enabled")
        if name == "joint":
            require(config["loss"]["method"] == "mse_only", "Joint loss changed")
            require(summary["sealed_test_accessed"] is False
                    and protocol["sealed_test_accessed"] is False,
                    "Joint sealed test violation")
            require(protocol["preflight_sha256"] == sha(args.preflight),
                    "Joint preflight changed")
            require(summary["matched_validation_windows"] == 7100,
                    "Joint validation coverage changed")
        else:
            require(config["loss"]["method"] == "recognition_only_mse",
                    "Recognition-only loss changed")
            require(summary["recognition_head_supervised"] is True
                    and summary["forecasting_head_supervised"] is False,
                    "Incorrect supervised task")
            require(summary["sealed_test_accessed"] is False
                    and protocol["sealed_test_accessed"] is False,
                    "Recognition-only sealed test violation")
            require(protocol["gate_a_sha256"] == sha(args.preflight),
                    "Recognition-only Gate A changed")
            require(protocol["baseline_checkpoint_sha256"] == sha(args.joint_run / "best.pt"),
                    "Recognition-only used different reference baseline")
            require(summary["matched_validation_windows"] == 7100,
                    "Recognition-only validation coverage changed")
        records[name] = {"summary": summary, "protocol": protocol, "config": config,
                         "run": run, "checkpoint_sha256": sha(run / "best.pt")}

    fields = ("dataset", "modalities", "model", "recognition", "forecasting",
              "history", "history_encoder", "recognition_head", "forecast_head",
              "training", "optimizer", "scheduler", "runtime")
    for field in fields:
        require(records["joint"]["config"][field]
                == records["recognition_only"]["config"][field],
                f"Non-loss model/training config changed: {field}")
    return records


def evaluate(name, entry, args):
    # These are trusted, locally trained project checkpoints.
    checkpoint = torch.load(entry["run"] / "best.pt", map_location="cpu", weights_only=False)
    require(int(checkpoint["epoch"]) == int(entry["summary"]["best_epoch"]),
            f"{name}: selected checkpoint epoch differs")
    model = CaseV2B2(to_namespace(entry["config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    require(len(model.temporal_model.encoder.layers) == 4
            and len(model.temporal_model.decoder.layers) == 4,
            "Incorrect encoder/decoder depth")
    model.to("cuda").eval()
    result = evaluate_split(model, args.dataset_root, "validation", "cuda", 8, 0)
    require(result["windows"] == 7100 and result["partial"] is False
            and result["batches"] == 888,
            f"{name}: incomplete validation")
    require(set(map(int, result["subjects"])) == set(range(1, 6)),
            f"{name}: incorrect subject set")
    recognition_mse = sum(result["global"]["recognition"][label]["mse"]
                          for label in LABELS)
    expected = (entry["summary"]["best_validation_combined_mse"]
                if name == "joint" else entry["summary"]["best_validation_recognition_mse"])
    actual = result["checkpoint_objective_mse"] if name == "joint" else recognition_mse
    require(math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-5),
            f"{name}: selected checkpoint validation objective mismatch: {actual} vs {expected}")
    print(f"{name.upper()} VERIFIED: recognition_MSE={recognition_mse:.8f}", flush=True)
    del model, checkpoint
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("joint-run", "recognition-run", "dataset-root", "preflight", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    records = verify(args)
    if args.preflight_only:
        print("RECOGNITION_ONLY_PAIR_PREFLIGHT_PASS: no model inference or writes")
        return
    require(torch.cuda.is_available(), "CUDA allocation required")
    results = {name: evaluate(name, entry, args) for name, entry in records.items()}

    global_rows, subject_rows = [], []
    for label in LABELS:
        joint = results["joint"]["global"]["recognition"][label]
        solo = results["recognition_only"]["global"]["recognition"][label]
        global_rows.append({"channel": label, "joint_mse": joint["mse"],
                            "recognition_only_mse": solo["mse"],
                            "mse_difference": solo["mse"] - joint["mse"],
                            "joint_ccc": joint["ccc"], "recognition_only_ccc": solo["ccc"]})
    for subject in range(1, 6):
        for label in LABELS:
            joint = results["joint"]["per_subject"][str(subject)]["recognition"][label]
            solo = results["recognition_only"]["per_subject"][str(subject)]["recognition"][label]
            subject_rows.append({"subject": subject, "channel": label,
                                 "joint_mse": joint["mse"],
                                 "recognition_only_mse": solo["mse"],
                                 "mse_difference": solo["mse"] - joint["mse"],
                                 "joint_ccc": joint["ccc"], "recognition_only_ccc": solo["ccc"],
                                 "windows": joint["n"]})
    report = {
        "status": "RECOGNITION_ONLY_PAIRED_EVALUATION_COMPLETE",
        "fold": 1, "validation_subjects": [1, 2, 3, 4, 5], "validation_windows": 7100,
        "runs": {name: {"path": str(entry["run"].resolve()),
                        "sha256": entry["checkpoint_sha256"],
                        "best_epoch": entry["summary"]["best_epoch"]}
                 for name, entry in records.items()},
        "global": global_rows, "by_subject": subject_rows,
        "recognition_only_forecasting_untrained": True,
        "sealed_test_accessed": False,
        "limitations": ["One subject-disjoint fold and one seed",
                        "Validation used for checkpoint selection",
                        "Different checkpoint-selection criteria",
                        "Overlapping windows are correlated",
                        "Physiological normalization remains noncausal"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for filename, rows in (("global.csv", global_rows), ("by_subject.csv", subject_rows)):
        with (args.output_dir / filename).open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# CASE-V2 B2 — Joint vs recognition-only", "",
             "Fold 1, 7,100 matched validation windows, subjects 1–5.", "",
             "## Recognition", "",
             "| Channel | Joint MSE | Recognition-only MSE | Joint CCC | Recognition-only CCC |",
             "|---|---:|---:|---:|---:|"]
    for row in global_rows:
        lines.append(f"| {row['channel']} | {row['joint_mse']:.6f} | "
                     f"{row['recognition_only_mse']:.6f} | {row['joint_ccc']:.6f} | "
                     f"{row['recognition_only_ccc']:.6f} |")
    lines += ["", "## Subject-level recognition (sum valence + arousal MSE)", "",
              "| Subject | Joint | Recognition-only | Difference |", "|---|---:|---:|---:|"]
    for subject in range(1, 6):
        part = [r for r in subject_rows if r["subject"] == subject]
        j = sum(r["joint_mse"] for r in part)
        s = sum(r["recognition_only_mse"] for r in part)
        lines.append(f"| {subject} | {j:.6f} | {s:.6f} | {s-j:+.6f} |")
    lines += ["", "The recognition-only model's forecasting head was not supervised.",
              "No recognition-only forecasting results are interpreted.",
              "Different checkpoint objectives confound causal attribution.",
              "Single fold/seed; no sealed test accessed.", ""]
    markdown = "\n".join(lines)
    (args.output_dir / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown, flush=True)
    print("RECOGNITION_ONLY_PAIRED_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
