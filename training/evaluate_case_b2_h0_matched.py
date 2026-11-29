"""Read-only CASE B2 H0 matched-window checkpoint evaluation.

H0 = FixedNoHistoryB2, without historical emotion input.

Verifies:
- Original training provenance and participant split.
- Strict no-history model configuration.
- Saved checkpoint epoch and complete validation MSE.
- Exact strict-H2 eligibility mapping.
- Matched-window trajectory and subject metrics.

No training, checkpoint modification or sealed-test access.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from evaluation.case_trajectory_metrics import summarize
from training.base_training_script import (
    build_dataloaders,
    to_namespace,
)
from training.evaluate_case_b2_h1 import (
    collect,
    read_json,
    sha256,
)
from training.evaluate_case_b2_h2_matched import build_mask
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.train_case_b2_grouped_cv import verify_fold


DEFAULT_RUN = Path(
    "runs/case_four_method_cv/b2/fold_01/"
    "20261128_121138_003033"
)

DEFAULT_ELIGIBILITY = Path(
    "runs/case_h2_eligibility/"
    "fold_01_20261128T205337_933407Z"
)

DEFAULT_MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)


def evaluate(args):
    run = args.run_dir.resolve(strict=True)

    config_path = run / "config_used.json"
    protocol_path = run / "protocol.json"
    summary_path = run / "summary.json"
    checkpoint_path = run / "best.pt"

    for path in (
        config_path, protocol_path, summary_path, checkpoint_path
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = read_json(config_path)
    protocol = read_json(protocol_path)
    summary = read_json(summary_path)

    info = verify_fold(args.fold_manifest, 1)

    # H0 is architecturally different from H1.
    if cfg.get("history", {}).get("enabled") is not False:
        raise RuntimeError("H0 history module must be disabled")

    if cfg.get("history_encoder", {}).get("enabled") is not False:
        raise RuntimeError("H0 history encoder must be disabled")

    if cfg.get("loss", {}).get("method") != "mse_only":
        raise RuntimeError("Expected original MSE-only H0")

    if cfg.get("validation_selection") != (
        "global_sum_of_channel_mse_all_windows"
    ):
        raise RuntimeError("Unexpected checkpoint selection policy")

    if Path(cfg["dataset"]["root_dir"]).resolve() != (
        Path(info["fold_root"]).resolve()
    ):
        raise RuntimeError("Frozen fold dataset mismatch")

    if int(summary["fold"]) != 1:
        raise RuntimeError("Expected development Fold 1")

    if summary.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid test-set provenance")

    if protocol.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid protocol provenance")

    if protocol.get("model_class") != "FixedNoHistoryB2":
        raise RuntimeError(
            "Saved protocol does not identify the H0 model class"
        )

    fold_info = protocol.get("fold_info", {})

    if fold_info.get("validation_subject_ids") != (
        info["validation_subject_ids"]
    ):
        raise RuntimeError("Validation subjects differ")

    if fold_info.get("training_subject_ids") != (
        info["training_subject_ids"]
    ):
        raise RuntimeError("Training subjects differ")

    if fold_info.get("manifest_sha256") != (
        sha256(args.fold_manifest)
    ):
        raise RuntimeError("Training fold manifest mismatch")

    device = torch.device(args.device)

    cfg["training"]["batch_size"] = args.batch_size

    _, loader = build_dataloaders(
        to_namespace(cfg), device
    )

    mask, subjects, eligibility_hash = build_mask(
        loader, args.eligibility_dir, info
    )

    model = FixedNoHistoryB2(
        to_namespace(cfg)
    ).to(device)

    if model.history_enabled is not False:
        raise RuntimeError("H0 unexpectedly enables history")

    if model.history_encoder is not None:
        raise RuntimeError("H0 unexpectedly has a history encoder")

    if model.history_injection is not None:
        raise RuntimeError("H0 unexpectedly injects history")

    checkpoint = torch.load(
        checkpoint_path,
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
        raise RuntimeError("Saved checkpoint epoch mismatch")

    rp, rt, fp, ft, previous = collect(
        model, loader, device
    )

    if len(rp) != 7140 or len(mask) != 7140:
        raise RuntimeError("Unexpected validation window count")

    # Verify the original complete-validation checkpoint first.
    full = summarize(rp, rt, fp, ft, previous)

    actual = float(full["combined_model_mse"])
    expected = float(summary["best_val_combined_mse"])

    if abs(actual - expected) > 1e-4:
        raise RuntimeError(
            f"H0 checkpoint fidelity failure: "
            f"{actual} versus {expected}"
        )

    if int(mask.sum()) != 2485:
        raise RuntimeError("Expected 2485 matched windows")

    matched = summarize(
        rp[mask],
        rt[mask],
        fp[mask],
        ft[mask],
        previous[mask],
    )

    per_subject = {}

    for sid in info["validation_subject_ids"]:
        selected = mask & (subjects == sid)

        if not np.any(selected):
            raise RuntimeError(
                f"No matched samples for participant {sid}"
            )

        per_subject[str(sid)] = summarize(
            rp[selected],
            rt[selected],
            fp[selected],
            ft[selected],
            previous[selected],
        )

    result = {
        "experiment": "CASE B2 H0 strict-H2 matched evaluation",
        "model": "FixedNoHistoryB2",
        "history_policy": "physiology_only",
        "fold": 1,
        "validation_subject_ids": info[
            "validation_subject_ids"
        ],
        "full_window_count": 7140,
        "matched_window_count": 2485,
        "saved_best_epoch": summary["best_epoch"],
        "saved_full_combined_mse": expected,
        "verified_full_combined_mse": actual,
        "checkpoint_sha256": sha256(checkpoint_path),
        "config_sha256": sha256(config_path),
        "protocol_sha256": sha256(protocol_path),
        "fold_manifest_sha256": sha256(args.fold_manifest),
        "eligibility_index_sha256": eligibility_hash,
        "test_set_accessed": False,
        "full": full,
        "matched": matched,
        "per_subject": per_subject,
    }

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = args.output_base / f"fold_01_{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    (output / "matched_h0_evaluation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V1 B2 H0 — Matched-Window Experiment Report",
        "",
        "- Model: FixedNoHistoryB2",
        "- History input: disabled",
        "- Fold 1 validation subjects: 1–5",
        "- Original validation windows: 7140",
        "- Strict H2-matched windows: 2485",
        "- No retraining or sealed-test access",
        "",
        f"- Saved full MSE: {expected:.9f}",
        f"- Recomputed full MSE: {actual:.9f}",
        "",
        "| Metric | H0 matched |",
        "|---|---:|",
        (
            f"| Combined MSE | "
            f"{matched['combined_model_mse']:.6f} |"
        ),
    ]

    for label in ("valence", "arousal"):
        forecast = matched["forecast"][label]
        delta = matched["delta"][label]

        lines += [
            (
                f"| {label} forecast MSE | "
                f"{forecast['model']['mse']:.6f} |"
            ),
            (
                f"| {label} forecast CCC | "
                f"{forecast['model']['ccc']:.6f} |"
            ),
            (
                f"| {label} trajectory-change CCC | "
                f"{delta['ccc']:.6f} |"
            ),
            (
                f"| {label} change SD ratio | "
                f"{delta['prediction_to_truth_std_ratio']:.6f} |"
            ),
            (
                f"| {label} oracle persistence MSE | "
                f"{forecast['oracle_previous_persistence']['mse']:.6f} |"
            ),
        ]

    lines += [
        "",
        "## Methodological limitations",
        "",
        "- Oracle persistence is a diagnostic, not an H0 input-matched predictor.",
        "- Matched-window evaluation removes early recording windows.",
        "- H0 was trained on all original training windows.",
        "- Evaluation is development Fold 1 only.",
        "- Overlapping windows are not independent observations.",
        "- H2 has not yet been trained or evaluated.",
        "",
        "## Provenance",
        "",
        f"- H0 checkpoint SHA256: `{sha256(checkpoint_path)}`",
        f"- Eligibility index SHA256: `{eligibility_hash}`",
    ]

    report = (
        output
        / "case_b2_h0_matched_window_experiment_report.md"
    )
    report.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("H0 MATCHED EVALUATION PASS")
    print("Full combined MSE:", actual)
    print("Matched combined MSE:", matched["combined_model_mse"])
    print("Output:", output)
    print("Report:", report)
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir", type=Path, default=DEFAULT_RUN
    )
    parser.add_argument(
        "--fold-manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )
    parser.add_argument(
        "--eligibility-dir",
        type=Path,
        default=DEFAULT_ELIGIBILITY,
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_h2_matched_h0"),
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    evaluate(args)


if __name__ == "__main__":
    main()
