"""Matched recognition-teacher comparison on CASE Fold 1.

A: previously cached joint-objective H0 teacher.
B: newly trained recognition-only B2 teacher.

Same validation subjects, recordings, and unique historical timestamps.
Inference only. No sealed-test access or model training.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from training.base_training_script import build_dataloaders, to_namespace
from training.evaluate_case_b2_h1 import (
    collect, read_json, sha256,
)
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.train_case_b2_grouped_cv import verify_fold


MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)

NEW_RUN = Path(
    "runs/case_h2_recognition_teacher/"
    "fold_01_20261128T221000_606746Z"
)

OLD_CACHE = Path(
    "runs/case_h2_teacher_cache/"
    "fold_01_validation_20261128T212927_098254Z"
)


def ccc(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    mp, mt = p.mean(), t.mean()
    vp, vt = p.var(), t.var()
    cov = np.mean((p - mp) * (t - mt))
    den = vp + vt + (mp - mt) ** 2

    return float(2 * cov / den) if den > 1e-15 else None


def metrics(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    if p.shape != t.shape or p.ndim != 2 or p.shape[1] != 2:
        raise RuntimeError("Invalid matched prediction shapes")

    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise RuntimeError("Nonfinite matched predictions or targets")

    result = {}

    for column, label in enumerate(("valence", "arousal")):
        a, b = p[:, column], t[:, column]
        sd_a, sd_b = float(a.std()), float(b.std())

        result[label] = {
            "mse": float(np.mean((a - b) ** 2)),
            "mae": float(np.mean(np.abs(a - b))),
            "ccc": ccc(a, b),
            "prediction_std": sd_a,
            "target_std": sd_b,
            "prediction_to_truth_std_ratio": (
                sd_a / sd_b if sd_b > 1e-12 else None
            ),
        }

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-run", type=Path, default=NEW_RUN)
    ap.add_argument("--old-cache", type=Path, default=OLD_CACHE)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument(
        "--output-base", type=Path,
        default=Path("runs/case_h2_teacher_comparison"),
    )
    args = ap.parse_args()

    if args.batch_size < 1:
        ap.error("Batch size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    info = verify_fold(MANIFEST, 1)
    run = args.new_run.resolve(strict=True)
    cache_dir = args.old_cache.resolve(strict=True)

    cfg_path = run / "config_used.json"
    proto_path = run / "protocol.json"
    summary_path = run / "summary.json"
    ckpt_path = run / "best.pt"

    cfg = read_json(cfg_path)
    protocol = read_json(proto_path)
    summary = read_json(summary_path)
    old = read_json(cache_dir / "cache_manifest.json")

    if (
        protocol.get("model_class") != "FixedNoHistoryB2"
        or protocol.get("objective") != "recognition_mse_only"
        or protocol.get("test_set_accessed") is not False
        or summary.get("test_set_accessed") is not False
    ):
        raise RuntimeError("Invalid new-teacher provenance")

    if protocol.get("fold_manifest_sha256") != sha256(MANIFEST):
        raise RuntimeError("Fold manifest hash mismatch")

    for key, expected in (
        ("training_subject_ids", info["training_subject_ids"]),
        ("validation_subject_ids", info["validation_subject_ids"]),
    ):
        if protocol.get(key) != expected:
            raise RuntimeError(f"Unexpected new teacher {key}")

    for filename, expected in protocol.get("source_hashes", {}).items():
        path = Path(filename)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Changed teacher source: {filename}")

    if old.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid original teacher-cache provenance")

    if old.get("teacher_training_subject_ids") != info["training_subject_ids"]:
        raise RuntimeError("Original teacher trained on wrong subjects")

    if old.get("prediction_subject_ids") != info["validation_subject_ids"]:
        raise RuntimeError("Original teacher predicted wrong subjects")

    if old.get("n_eligible") != 2485:
        raise RuntimeError("Original cache coverage mismatch")

    if cfg["history"]["enabled"] or cfg["history_encoder"]["enabled"]:
        raise RuntimeError("New teacher uses forbidden label history")

    if Path(cfg["dataset"]["root_dir"]).resolve() != (
        Path(info["fold_root"]).resolve()
    ):
        raise RuntimeError("New teacher dataset mismatch")

    cfg["training"]["batch_size"] = args.batch_size
    device = torch.device(args.device)

    _, loader = build_dataloaders(to_namespace(cfg), device)

    if len(loader.dataset) != 7140:
        raise RuntimeError("Unexpected validation sample count")

    model = FixedNoHistoryB2(to_namespace(cfg)).to(device)

    if (
        model.history_enabled is not False
        or model.history_encoder is not None
        or model.history_injection is not None
    ):
        raise RuntimeError("New teacher is not physiology-only")

    checkpoint = torch.load(
        ckpt_path, map_location="cpu", weights_only=True
    )
    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )

    if int(checkpoint["epoch"]) != int(summary["best_epoch"]):
        raise RuntimeError("New teacher checkpoint epoch mismatch")

    rp, rt, _, _, _ = collect(model, loader, device)

    actual_rec_mse = float(np.mean((rp - rt) ** 2, axis=0).sum())
    expected_rec_mse = float(summary["best_val_recognition_mse"])

    if abs(actual_rec_mse - expected_rec_mse) > 1e-4:
        raise RuntimeError(
            f"New teacher checkpoint fidelity failed: "
            f"{actual_rec_mse} != {expected_rec_mse}"
        )

    # Build exact recording/window identity for the new predictions.
    dataset = loader.dataset
    files = dataset.base_dataset.files
    by_file = defaultdict(dict)

    for j, (file_idx, window_idx) in enumerate(dataset.window_index):
        filename = Path(files[file_idx]).name
        if int(window_idx) in by_file[filename]:
            raise RuntimeError("Duplicate validation window")
        by_file[filename][int(window_idx)] = (
            rp[j], rt[j]
        )

    old_levels, new_levels, truths = [], [], []
    old_changes, new_changes, true_changes = [], [], []
    by_subject = defaultdict(lambda: [[], [], []])
    total_points = 0
    total_histories = 0

    for item in old["recordings"]:
        filename = item["file_name"]
        path = cache_dir / "predictions" / filename

        if sha256(path) != item["cache_sha256"]:
            raise RuntimeError(f"Modified old cache: {filename}")

        with np.load(path, allow_pickle=False) as data:
            timeline = data["teacher_timeline"].copy()
            indices = data["window_index"].copy()
            histories = data["predicted_history"]

            if histories.shape != (len(indices), 119, 2):
                raise RuntimeError("Invalid cached historical tensor")

        n = len(timeline)
        if sorted(by_file[filename]) != list(range(n)):
            raise RuntimeError(f"New teacher missing windows: {filename}")

        if not np.array_equal(indices, np.arange(119, n)):
            raise RuntimeError(f"Unexpected eligibility: {filename}")

        if int(item["n_eligible"]) != len(indices):
            raise RuntimeError("Recording eligibility mismatch")

        new_timeline = np.stack(
            [by_file[filename][j][0] for j in range(n)]
        )
        truth_timeline = np.stack(
            [by_file[filename][j][1] for j in range(n)]
        )

        # Same unique usable historical timestamps as old audit.
        old_p = timeline[:-1]
        new_p = new_timeline[:-1]
        t = truth_timeline[:-1]

        if old_p.shape != new_p.shape or old_p.shape != t.shape:
            raise RuntimeError("Historical point alignment failed")

        old_levels.append(old_p)
        new_levels.append(new_p)
        truths.append(t)

        old_changes.append(np.diff(old_p, axis=0))
        new_changes.append(np.diff(new_p, axis=0))
        true_changes.append(np.diff(t, axis=0))

        sid = int(filename.split("_")[1])
        if sid not in info["validation_subject_ids"]:
            raise RuntimeError("Unexpected validation subject")

        by_subject[sid][0].append(old_p)
        by_subject[sid][1].append(new_p)
        by_subject[sid][2].append(t)

        total_points += len(t)
        total_histories += len(indices)

    if total_histories != 2485 or total_points != 6615:
        raise RuntimeError("Historical coverage unexpectedly changed")

    def join(chunks):
        return np.concatenate(chunks, axis=0)

    comparison = {
        "level": {
            "original_joint_H0": metrics(join(old_levels), join(truths)),
            "recognition_only": metrics(join(new_levels), join(truths)),
        },
        "consecutive_change": {
            "original_joint_H0": metrics(
                join(old_changes), join(true_changes)
            ),
            "recognition_only": metrics(
                join(new_changes), join(true_changes)
            ),
        },
    }

    per_subject = {}
    for sid, (a, b, t) in sorted(by_subject.items()):
        per_subject[str(sid)] = {
            "n_points": sum(len(x) for x in t),
            "original_joint_H0": metrics(join(a), join(t)),
            "recognition_only": metrics(join(b), join(t)),
        }

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = args.output_base / f"fold_01_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "experiment": "CASE H2 matched recognition teacher comparison",
        "fold": 1,
        "n_unique_historical_points": total_points,
        "n_h2_eligible_histories": total_histories,
        "new_teacher_best_epoch": summary["best_epoch"],
        "new_teacher_full_recognition_mse_verified": actual_rec_mse,
        "comparison": comparison,
        "per_subject": per_subject,
        "provenance": {
            "new_checkpoint_sha256": sha256(ckpt_path),
            "new_config_sha256": sha256(cfg_path),
            "original_cache_manifest_sha256": sha256(
                cache_dir / "cache_manifest.json"
            ),
            "fold_manifest_sha256": sha256(MANIFEST),
            "test_set_accessed": False,
        },
    }

    (output / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE H2 — Matched Recognition Teacher Comparison",
        "",
        f"- Unique historical timestamps: {total_points}",
        f"- Eligible histories: {total_histories}",
        "- Development Fold 1, subjects 1–5",
        "- No training or sealed-test access",
        "",
        "| Metric | Original H0 | Recognition-only |",
        "|---|---:|---:|",
    ]

    for section in ("level", "consecutive_change"):
        for label in ("valence", "arousal"):
            for name in (
                "mse", "ccc", "prediction_to_truth_std_ratio"
            ):
                a = comparison[section]["original_joint_H0"][label][name]
                b = comparison[section]["recognition_only"][label][name]
                def fmt(x):
                    return "N/A" if x is None else f"{x:.6f}"
                lines.append(
                    f"| {section}/{label}/{name} | "
                    f"{fmt(a)} | {fmt(b)} |"
                )

    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "- Training objectives and training budgets differ.",
        "- This is a matched recognition comparison, not H2 forecasting.",
        "- Original and new teachers use the same held-out subjects.",
        "- Overlapping/adjacent timestamps are correlated.",
        "- No final teacher candidate is selected automatically.",
    ])

    md_path = (
        output
        / "case_h2_teacher_matched_comparison_experiment_report.md"
    )
    md_path.write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print("MATCHED TEACHER COMPARISON PASS")
    print("Output:", output)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
