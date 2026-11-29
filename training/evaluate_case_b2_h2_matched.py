"""Evaluate saved H1 checkpoints on strict H2-eligible windows.

Read-only evaluation:
- Verifies model/checkpoint/fold provenance.
- Recomputes the original full-validation combined MSE.
- Filters predictions by exact (recording, window-index) identity.
- Reports original and matched-subset trajectory metrics.
- Never trains, alters checkpoints or reads sealed test subjects.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from evaluation.case_trajectory_metrics import summarize
from training.base_training_script import build_dataloaders, to_namespace
from training.case_b2_history_policy import TargetSafeHistoryB2
from training.evaluate_case_b2_h1 import collect, read_json, sha256
from training.train_case_b2_grouped_cv import verify_fold


FOLD_MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)
ELIGIBILITY = Path(
    "runs/case_h2_eligibility/"
    "fold_01_20261128T205337_933407Z"
)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def build_mask(loader, eligibility_dir, info):
    """Map eligibility keys to the real sequential dataset order."""
    dataset = loader.dataset

    if not isinstance(loader.sampler, SequentialSampler):
        raise RuntimeError("Validation loader is not sequential")

    if loader.drop_last:
        raise RuntimeError("Validation loader drops samples")

    index = getattr(dataset, "window_index", None)
    base = getattr(dataset, "base_dataset", None)
    files = getattr(base, "files", None)

    if index is None or files is None:
        raise RuntimeError("Dataset index mapping unavailable")

    summary_path = eligibility_dir / "eligibility_summary.json"
    index_path = eligibility_dir / "eligible_window_index.csv"
    plan = read_json(summary_path)

    if plan["fold"] != 1:
        raise RuntimeError("Expected H2 eligibility Fold 1")

    manifest = (
        Path(info["fold_root"])
        / "manifests"
        / "validation_manifest.csv"
    )

    expected_hash = plan["provenance"][
        "validation_manifest_sha256"
    ]

    if sha256(manifest) != expected_hash:
        raise RuntimeError("Validation manifest checksum mismatch")

    if plan["provenance"]["test_set_accessed"] is not False:
        raise RuntimeError("Invalid eligibility provenance")

    eligible = set()

    for row in read_rows(index_path):
        if row["split"] != "validation":
            continue

        filename = Path(row["file_name"]).name
        i = int(row["current_window_index"])
        first = int(row["teacher_first_index"])
        last = int(row["teacher_last_index"])
        subject = int(row["subject_id"])

        if subject not in info["validation_subject_ids"]:
            raise RuntimeError("Unexpected validation participant")

        if first != i - 119 or last != i - 1:
            raise RuntimeError("Invalid causal eligibility index")

        key = (filename, i)

        if key in eligible:
            raise RuntimeError("Duplicate eligibility key")

        eligible.add(key)

    if len(eligible) != 2485:
        raise RuntimeError(
            f"Expected 2485 eligible keys, got {len(eligible)}"
        )

    all_keys = [
        (Path(files[file_idx]).name, int(window_idx))
        for file_idx, window_idx in index
    ]

    if len(all_keys) != len(set(all_keys)):
        raise RuntimeError("Duplicate validation dataset keys")

    if len(all_keys) != len(dataset):
        raise RuntimeError("Dataset index length mismatch")

    if len(all_keys) != 7140:
        raise RuntimeError("Unexpected full-validation size")

    mask = np.asarray(
        [key in eligible for key in all_keys],
        dtype=bool,
    )

    if int(mask.sum()) != len(eligible):
        raise RuntimeError(
            "Eligibility keys do not match validation dataset"
        )

    # Verify every eligible key exists exactly once.
    if set(key for key, keep in zip(all_keys, mask) if keep) != eligible:
        raise RuntimeError("Eligibility mapping mismatch")

    subjects = np.asarray([
        int(filename.split("_")[1])
        for filename, _ in all_keys
    ], dtype=np.int16)

    allowed = set(info["validation_subject_ids"])
    if not set(subjects.tolist()).issubset(allowed):
        raise RuntimeError("Unexpected subject in validation loader")

    return mask, subjects, sha256(index_path)


def evaluate(run_dir, device, batch_size, eligibility_dir):
    run_dir = run_dir.resolve(strict=True)

    cfg_file = run_dir / "config_used.json"
    protocol_file = run_dir / "protocol.json"
    summary_file = run_dir / "summary.json"
    checkpoint_file = run_dir / "best.pt"

    for path in (
        cfg_file, protocol_file, summary_file, checkpoint_file
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = read_json(cfg_file)
    protocol = read_json(protocol_file)
    summary = read_json(summary_file)

    if protocol.get("model_class") != "TargetSafeHistoryB2":
        raise RuntimeError("Unsupported model class")

    if protocol.get("oracle_lagged_history") is not True:
        raise RuntimeError("Not an oracle-lagged H1 checkpoint")

    if protocol.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid test-set provenance")

    if cfg["history"]["enabled"] is not True:
        raise RuntimeError("History encoder disabled")

    if cfg["history_encoder"]["ratio"] != 4:
        raise RuntimeError("Unexpected history ratio")

    if cfg["history"]["source"] != "ground_truth":
        raise RuntimeError("Unexpected history source")

    if summary["method"] != "b2" or summary["fold"] != 1:
        raise RuntimeError("Expected B2 development Fold 1")

    info = verify_fold(FOLD_MANIFEST, 1)

    if protocol["manifest_sha256"] != sha256(FOLD_MANIFEST):
        raise RuntimeError("Fold manifest mismatch")

    if (
        protocol["fold_info"]["validation_subject_ids"]
        != info["validation_subject_ids"]
    ):
        raise RuntimeError("Validation participants differ")

    if (
        Path(cfg["dataset"]["root_dir"]).resolve()
        != Path(info["fold_root"]).resolve()
    ):
        raise RuntimeError("Dataset root mismatch")

    for filename, expected_hash in protocol[
        "source_hashes"
    ].items():
        path = Path(filename)
        if not path.is_file() or sha256(path) != expected_hash:
            raise RuntimeError(
                f"Training source changed: {filename}"
            )

    cfg["training"]["batch_size"] = batch_size

    _, val_loader = build_dataloaders(
        to_namespace(cfg), device
    )

    mask, subjects, eligibility_hash = build_mask(
        val_loader, eligibility_dir, info
    )

    model = TargetSafeHistoryB2(
        to_namespace(cfg)
    ).to(device)

    if model.history_dim != 64:
        raise RuntimeError("Unexpected history encoder dimension")

    checkpoint = torch.load(
        checkpoint_file,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    if int(checkpoint["epoch"]) != int(
        summary["best_epoch"]
    ):
        raise RuntimeError("Checkpoint epoch mismatch")

    rp, rt, fp, ft, previous = collect(
        model, val_loader, device
    )

    if len(rp) != len(mask):
        raise RuntimeError("Prediction and subset mapping mismatch")

    # First verify the checkpoint against its original saved score.
    whole = summarize(rp, rt, fp, ft, previous)
    actual = whole["combined_model_mse"]
    expected = float(summary["best_val_combined_mse"])

    if abs(actual - expected) > 1e-4:
        raise RuntimeError(
            f"Full-validation checkpoint fidelity failed: "
            f"{actual} != {expected}"
        )

    matched = summarize(
        rp[mask],
        rt[mask],
        fp[mask],
        ft[mask],
        previous[mask],
    )

    per_subject = {}

    for subject in info["validation_subject_ids"]:
        selected = mask & (subjects == subject)

        if not selected.any():
            raise RuntimeError(
                f"No eligible windows for subject {subject}"
            )

        per_subject[str(subject)] = summarize(
            rp[selected],
            rt[selected],
            fp[selected],
            ft[selected],
            previous[selected],
        )

    return {
        "run_dir": str(run_dir),
        "checkpoint_sha256": sha256(checkpoint_file),
        "config_sha256": sha256(cfg_file),
        "protocol_sha256": sha256(protocol_file),
        "eligibility_index_sha256": eligibility_hash,
        "best_epoch": summary["best_epoch"],
        "saved_combined_mse": expected,
        "verified_full_combined_mse": actual,
        "full": whole,
        "matched": matched,
        "per_subject": per_subject,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--h1-run", type=Path, required=True
    )
    parser.add_argument(
        "--delta-run", type=Path, required=True
    )
    parser.add_argument(
        "--eligibility-dir", type=Path, default=ELIGIBILITY
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_h2_matched_baselines"),
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device(args.device)
    results = {}

    for label, run_dir in (
        ("h1_mse_only", args.h1_run),
        ("h1_delta_lambda10", args.delta_run),
    ):
        print("EVALUATING:", label, flush=True)

        results[label] = evaluate(
            run_dir, device, args.batch_size,
            args.eligibility_dir
        )

        print(
            "FULL MSE:",
            results[label]["verified_full_combined_mse"],
            flush=True,
        )
        print(
            "MATCHED MSE:",
            results[label]["matched"]["combined_model_mse"],
            flush=True,
        )

    if (
        results["h1_mse_only"]["eligibility_index_sha256"]
        != results["h1_delta_lambda10"]["eligibility_index_sha256"]
    ):
        raise RuntimeError("Models used different eligibility indices")

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = args.output_base / f"fold_01_{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "experiment": "CASE B2 H1 matched H2 eligibility",
        "fold": 1,
        "validation_subject_ids": [1, 2, 3, 4, 5],
        "matched_window_count": 2485,
        "test_set_accessed": False,
        "models": results,
    }

    (output / "matched_evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V1 — H1 Matched-Window Evaluation",
        "",
        "- Development Fold 1",
        "- Validation subjects: 1–5",
        "- Full windows: 7,140",
        "- Strict H2-eligible windows: 2,485",
        "- No retraining or sealed-test access",
        "",
        "| Metric | H1 MSE-only | H1+Delta |",
        "|---|---:|---:|",
    ]

    def metric(path):
        values = []
        for name in ("h1_mse_only", "h1_delta_lambda10"):
            obj = results[name]["matched"]

            for key in path:
                obj = obj[key]

            values.append(float(obj))

        return values

    def row(label, path):
        a, b = metric(path)
        lines.append(
            f"| {label} | {a:.6f} | {b:.6f} |"
        )

    row("Combined MSE", ["combined_model_mse"])

    for channel in ("valence", "arousal"):
        row(
            f"{channel} forecast MSE",
            ["forecast", channel, "model", "mse"],
        )
        row(
            f"{channel} forecast CCC",
            ["forecast", channel, "model", "ccc"],
        )
        row(
            f"{channel} change CCC",
            ["delta", channel, "ccc"],
        )
        row(
            f"{channel} predicted/true change SD ratio",
            ["delta", channel,
             "prediction_to_truth_std_ratio"],
        )
        row(
            f"{channel} persistence MSE",
            ["forecast", channel,
             "oracle_previous_persistence", "mse"],
        )
        row(
            f"{channel} recognition-hold MSE",
            ["forecast", channel,
             "recognition_hold", "mse"],
        )

    lines.extend([
        "",
        "## Scientific limitations",
        "",
        "- Both models receive oracle historical VA.",
        "- Matched subset excludes early recording windows.",
        "- Model comparisons are developmental, not test results.",
        "- Sliding windows are temporally correlated.",
        "- This report does not evaluate predicted-history H2.",
    ])

    report_file = (
        output
        / "case_b2_h1_delta_matched_window_experiment_report.md"
    )

    report_file.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("MATCHED EVALUATION PASS")
    print("Output:", output)
    print("Report:", report_file)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
