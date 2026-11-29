"""Plan strict, causal H2 history eligibility for CASE-V1.

Uses complete 120-step physiological teacher inputs only.

For current window i, its 119 predicted history elements must
come from teacher windows [i-119, ..., i-1].

The planner:
- Reads only the selected development fold's train/validation files.
- Verifies stride-one physiological and label alignment.
- Records eligible current-window indices.
- Does not deserialize object arrays.
- Does not train or evaluate neural networks.
- Never reads sealed-test participant files.
- Produces structured and human-readable experimental records.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


HISTORY_LENGTH = 120
TEACHER_COUNT = HISTORY_LENGTH - 1
FORECAST_LENGTH = 20
CHANNELS = 2
FEATURES = 8


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"Empty manifest: {path}")

    if not {"file_name", "subject_id"}.issubset(rows[0]):
        raise RuntimeError(f"Unexpected manifest columns: {path}")

    return rows


def eligible_indices(n_windows: int) -> range:
    """Current indices with all 119 complete earlier teacher windows."""
    if n_windows < 1:
        raise ValueError("n_windows must be positive")

    return range(TEACHER_COUNT, n_windows)


def teacher_range(current_index: int) -> tuple[int, int]:
    """Inclusive range of causal teacher-window indices."""
    if current_index < TEACHER_COUNT:
        raise ValueError("Current window lacks full teacher history")

    return current_index - TEACHER_COUNT, current_index - 1


def validate_recording(path: Path, subject_id: int) -> dict:
    with np.load(path, allow_pickle=False) as data:
        X = data["X"]
        history = data["label_history"]
        future = data["y"]
        stored_subject = int(data["subject_id"])

    if stored_subject != subject_id:
        raise RuntimeError(f"Subject mismatch: {path}")

    if X.ndim != 3 or X.shape[1:] != (HISTORY_LENGTH, FEATURES):
        raise RuntimeError(f"Invalid X dimensions: {path}")

    n = X.shape[0]

    if history.shape != (n, HISTORY_LENGTH, CHANNELS):
        raise RuntimeError(f"Invalid label_history dimensions: {path}")

    if future.shape != (n, FORECAST_LENGTH, CHANNELS):
        raise RuntimeError(f"Invalid target dimensions: {path}")

    if not all(np.isfinite(a).all() for a in (X, history, future)):
        raise RuntimeError(f"Nonfinite values: {path}")

    checks = {
        "physiology_stride_one": np.array_equal(
            X[:-1, 1:, :], X[1:, :-1, :]
        ),
        "historical_label_stride_one": np.array_equal(
            history[:-1, 1:, :],
            history[1:, :-1, :],
        ),
        "forecast_stride_one": np.array_equal(
            future[:-1, 1:, :],
            future[1:, :-1, :],
        ),
        "current_previous_alignment": np.array_equal(
            history[:-1, -1, :],
            history[1:, -2, :],
        ),
        "future_current_alignment": np.array_equal(
            future[:-1, 0, :],
            history[1:, -1, :],
        ),
    }

    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f"Temporal alignment failed: {path}: {failed}")

    return {
        "n_windows": n,
        "n_eligible": len(eligible_indices(n)),
        "n_excluded": n - len(eligible_indices(n)),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument(
        "--fold-base",
        type=Path,
        default=Path("runs/case_b2_cv_folds/20261126"),
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_h2_eligibility"),
    )
    args = parser.parse_args()

    if not 1 <= args.fold <= 5:
        raise SystemExit("Development fold must be 1–5")

    root = args.fold_base / f"fold_{args.fold:02d}"
    sample_root = (root / "samples").resolve()

    records = []
    index_rows = []
    manifest_hashes = {}
    subject_sets = {}

    for split, expected_files in (
        ("train", 160),
        ("validation", 40),
    ):
        manifest = root / "manifests" / f"{split}_manifest.csv"
        entries = read_manifest(manifest)

        if len(entries) != expected_files:
            raise RuntimeError(
                f"{split}: expected {expected_files} recordings, "
                f"received {len(entries)}"
            )

        manifest_hashes[split] = digest(manifest)
        seen_files = set()
        subjects = set()

        for entry in entries:
            sid = int(entry["subject_id"])
            if not 1 <= sid <= 25:
                raise RuntimeError("Sealed subject referenced")

            subjects.add(sid)

            filename = entry["file_name"]
            path = (sample_root / filename).resolve()

            if not path.is_relative_to(sample_root):
                raise RuntimeError("Manifest path escapes sample directory")
            if path in seen_files:
                raise RuntimeError(f"Duplicate recording: {path}")

            seen_files.add(path)

            stats = validate_recording(path, sid)
            records.append({
                "split": split,
                "subject_id": sid,
                "file_name": filename,
                "n_windows": stats["n_windows"],
                "n_eligible": stats["n_eligible"],
                "n_excluded": stats["n_excluded"],
                "npz_sha256": digest(path),
            })

            for i in eligible_indices(stats["n_windows"]):
                first, last = teacher_range(i)

                # Mathematical guards against future physiology.
                assert first >= 0
                assert last == i - 1
                assert last < i
                assert last - first + 1 == TEACHER_COUNT

                index_rows.append({
                    "split": split,
                    "subject_id": sid,
                    "file_name": filename,
                    "current_window_index": i,
                    "teacher_first_index": first,
                    "teacher_last_index": last,
                })

        subject_sets[split] = sorted(subjects)

    if set(subject_sets["train"]) & set(subject_sets["validation"]):
        raise RuntimeError("Training/validation subject overlap")

    if len(subject_sets["train"]) != 20:
        raise RuntimeError("Expected 20 outer-training subjects")
    if len(subject_sets["validation"]) != 5:
        raise RuntimeError("Expected five outer-validation subjects")

    totals = {}
    for split in ("train", "validation"):
        subset = [r for r in records if r["split"] == split]
        totals[split] = {
            "recordings": len(subset),
            "original_windows": sum(r["n_windows"] for r in subset),
            "eligible_windows": sum(r["n_eligible"] for r in subset),
            "excluded_windows": sum(r["n_excluded"] for r in subset),
        }

    if totals["train"]["original_windows"] != 28560:
        raise RuntimeError("Unexpected original train-window count")

    if totals["validation"]["original_windows"] != 7140:
        raise RuntimeError("Unexpected original validation-window count")

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = args.output_base / f"fold_{args.fold:02d}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    def write_csv(filename, rows):
        with (output / filename).open(
            "x", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("recording_eligibility.csv", records)
    write_csv("eligible_window_index.csv", index_rows)

    summary = {
        "experiment": "CASE-V1 H2 causal-window eligibility",
        "fold": args.fold,
        "teacher_input_steps": HISTORY_LENGTH,
        "predicted_history_steps": TEACHER_COUNT,
        "teacher_current_window_offset": [-119, -1],
        "sampling_hz": 2,
        "train_subjects": subject_sets["train"],
        "validation_subjects": subject_sets["validation"],
        "totals": totals,
        "provenance": {
            "train_manifest_sha256": manifest_hashes["train"],
            "validation_manifest_sha256": manifest_hashes["validation"],
            "planner_source_sha256": digest(Path(__file__)),
            "test_set_accessed": False,
        },
        "limitations": [
            "Strict complete-context eligibility only",
            "No teacher has been trained",
            "No predicted VA values have been generated",
            "Baseline models require evaluation on matching indices",
            "No sealed-test access",
        ],
    }

    (output / "eligibility_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V1 H2 — Causal Window Eligibility Report",
        "",
        f"- Development fold: {args.fold}",
        "- Teacher input: complete 120-step physiological window",
        "- H2 history: 119 predicted historical VA points",
        "- Teacher indices for current i: [i-119, ..., i-1]",
        "- No teacher training performed",
        "",
        "| Split | Original windows | Eligible | Excluded |",
        "|---|---:|---:|---:|",
    ]

    for split in ("train", "validation"):
        t = totals[split]
        lines.append(
            f"| {split} | {t['original_windows']} | "
            f"{t['eligible_windows']} | {t['excluded_windows']} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "All listed recordings passed exact stride-one alignment checks.",
        "Strict eligibility requires complete causal teacher context.",
        "H0/H1 comparisons must be repeated on identical window indices.",
        "This is a development-only planning report, not final-test evidence.",
        "",
        "## Provenance",
        "",
        f"- Train manifest SHA256: `{manifest_hashes['train']}`",
        f"- Validation manifest SHA256: `{manifest_hashes['validation']}`",
        f"- Planner SHA256: `{digest(Path(__file__))}`",
    ])

    report = output / "case_h2_eligibility_experiment_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("H2 ELIGIBILITY PLANNER PASS")
    print("Output:", output)
    for split, values in totals.items():
        print(split, values)
    print("Report:", report)


if __name__ == "__main__":
    main()
