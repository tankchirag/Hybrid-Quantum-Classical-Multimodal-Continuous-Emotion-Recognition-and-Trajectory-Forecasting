"""Audit quality of CASE-V1 H2 validation recognition-teacher predictions.

Read-only diagnostic. Compares cached teacher predictions with
recognition targets on the original 2 Hz recording timeline.

No teacher training, no H2 training, no sealed-test access.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


LABELS = ("valence", "arousal")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ccc(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.shape != b.shape or a.size < 2:
        return None

    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    covariance = np.mean((a - ma) * (b - mb))
    denominator = va + vb + (ma - mb) ** 2

    if denominator <= 1e-15:
        return None

    return float(2.0 * covariance / denominator)


def metrics(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)

    if pred.shape != truth.shape or len(pred) == 0:
        raise ValueError("Invalid prediction/target arrays")

    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite values")

    result = {}

    for channel, label in enumerate(LABELS):
        p = pred[:, channel]
        t = truth[:, channel]

        error = p - t

        result[label] = {
            "mse": float(np.mean(error ** 2)),
            "mae": float(np.mean(np.abs(error))),
            "ccc": ccc(p, t),
            "prediction_mean": float(p.mean()),
            "target_mean": float(t.mean()),
            "prediction_std": float(p.std()),
            "target_std": float(t.std()),
            "prediction_to_truth_std_ratio": (
                float(p.std() / t.std())
                if t.std() > 1e-12 else None
            ),
        }

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--fold-root",
        type=Path,
        default=Path(
            "runs/case_b2_cv_folds/20261126/fold_01"
        ),
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_h2_teacher_quality"),
    )
    args = parser.parse_args()

    cache_dir = args.cache_dir.resolve(strict=True)
    cache_manifest_file = cache_dir / "cache_manifest.json"

    cache = json.loads(
        cache_manifest_file.read_text(encoding="utf-8")
    )

    if cache["fold"] != 1 or cache["split"] != "validation":
        raise RuntimeError("Expected Fold 1 validation cache")

    if cache["test_set_accessed"] is not False:
        raise RuntimeError("Invalid test-set provenance")

    if set(cache["teacher_training_subject_ids"]) != set(
        range(6, 26)
    ):
        raise RuntimeError("Unexpected teacher training subjects")

    if set(cache["prediction_subject_ids"]) != set(
        range(1, 6)
    ):
        raise RuntimeError("Unexpected prediction subjects")

    validation_manifest = (
        args.fold_root / "manifests/validation_manifest.csv"
    )

    with validation_manifest.open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) != 40:
        raise RuntimeError("Expected 40 validation recordings")

    source = {
        row["file_name"]: int(row["subject_id"])
        for row in rows
    }

    if len(source) != 40:
        raise RuntimeError("Duplicate validation recording")

    if set(source.values()) != set(range(1, 6)):
        raise RuntimeError("Incorrect validation subjects")

    records = cache["recordings"]

    # The original split contains 40 recordings, but recordings
    # with fewer than 120 windows contribute no strict H2 histories.
    # The cache builder deliberately omits those recordings.
    eligibility_dir = Path(
        "runs/case_h2_eligibility/"
        "fold_01_20261128T205337_933407Z"
    )
    eligibility_path = eligibility_dir / "eligible_window_index.csv"

    if (
        sha256(eligibility_path)
        != cache["eligibility_index_sha256"]
    ):
        raise RuntimeError("Eligibility-index checksum mismatch")

    with eligibility_path.open(
        newline="", encoding="utf-8"
    ) as stream:
        eligible_rows = [
            row for row in csv.DictReader(stream)
            if row["split"] == "validation"
        ]

    from collections import Counter

    expected_counts = Counter(
        row["file_name"] for row in eligible_rows
    )
    expected_files = set(expected_counts)
    cached_files = {r["file_name"] for r in records}

    if len(cached_files) != len(records):
        raise RuntimeError("Duplicate cached recording")

    if cached_files != expected_files:
        raise RuntimeError(
            "Cache does not cover exactly the eligible recordings"
        )

    if not cached_files.issubset(set(source)):
        raise RuntimeError("Cache includes an unknown recording")

    if sum(expected_counts.values()) != 2485:
        raise RuntimeError("Eligibility total mismatch")

    for record in records:
        filename = record["file_name"]
        if record["n_eligible"] != expected_counts[filename]:
            raise RuntimeError(
                f"Eligibility count mismatch: {filename}"
            )

    print(
        "PASS: Cache covers all",
        len(cached_files),
        "eligible recordings"
    )
    print(
        "Recordings with zero eligible windows:",
        len(source) - len(cached_files)
    )

    predictions = []
    targets = []

    diff_predictions = []
    diff_targets = []

    subject_data = {
        sid: {"pred": [], "truth": []}
        for sid in range(1, 6)
    }

    n_sequences = 0
    unique_teacher_points = 0

    for record in records:
        filename = record["file_name"]
        sid = source[filename]

        cached_path = cache_dir / "predictions" / filename
        source_path = args.fold_root / "samples" / filename

        if sha256(cached_path) != record["cache_sha256"]:
            raise RuntimeError(
                f"Cached predictions changed: {filename}"
            )

        with np.load(
            cached_path, allow_pickle=False
        ) as data:
            timeline = data["teacher_timeline"].copy()
            history = data["predicted_history"].copy()
            indices = data["window_index"].copy()

        with np.load(
            source_path, allow_pickle=False
        ) as data:
            original = data["label_history"].copy()
            recorded_subject = int(data["subject_id"])

        if recorded_subject != sid:
            raise RuntimeError("Recording subject mismatch")

        n = len(original)

        if timeline.shape != (n, 2):
            raise RuntimeError("Invalid teacher timeline shape")

        if history.shape != (len(indices), 119, 2):
            raise RuntimeError("Invalid predicted history shape")

        if not np.array_equal(
            indices, np.arange(119, n)
        ):
            raise RuntimeError("Unexpected eligibility indices")

        if len(indices) != record["n_eligible"]:
            raise RuntimeError("Eligibility count mismatch")

        # Check that every cache history is exactly the corresponding
        # causal slice of the teacher timeline.
        for row, current in enumerate(indices):
            expected = timeline[current - 119:current]

            if not np.array_equal(history[row], expected):
                raise RuntimeError(
                    f"History alignment mismatch: {filename}"
                )

        # Unique historical positions actually available to H2.
        # A timeline index j can be used as an H2 historical
        # position when j < some eligible current index.
        last_usable = n - 2

        if last_usable < 0:
            raise RuntimeError("Empty teacher timeline")

        p = timeline[:last_usable + 1]
        t = original[:last_usable + 1, -1, :]

        if p.shape != t.shape:
            raise RuntimeError("Recognition target mismatch")

        predictions.append(p)
        targets.append(t)

        subject_data[sid]["pred"].append(p)
        subject_data[sid]["truth"].append(t)

        # Consecutive changes on the original recording timeline.
        # No differences are taken across recording boundaries.
        diff_predictions.append(np.diff(p, axis=0))
        diff_targets.append(np.diff(t, axis=0))

        n_sequences += len(indices)
        unique_teacher_points += len(p)

    if n_sequences != 2485:
        raise RuntimeError(
            f"Expected 2485 H2 sequences, got {n_sequences}"
        )

    pred = np.concatenate(predictions, axis=0)
    truth = np.concatenate(targets, axis=0)

    pred_delta = np.concatenate(
        diff_predictions, axis=0
    )
    true_delta = np.concatenate(
        diff_targets, axis=0
    )

    level_metrics = metrics(pred, truth)
    change_metrics = metrics(pred_delta, true_delta)

    per_subject = {}

    for sid, arrays in subject_data.items():
        p = np.concatenate(arrays["pred"], axis=0)
        t = np.concatenate(arrays["truth"], axis=0)

        per_subject[str(sid)] = {
            "n_unique_points": len(p),
            "level": metrics(p, t),
        }

    report = {
        "experiment": "CASE H2 validation teacher quality",
        "fold": 1,
        "teacher": "B2 H0 physiology-only",
        "prediction_subjects": list(range(1, 6)),
        "history_sequences": n_sequences,
        "unique_teacher_timestamps": unique_teacher_points,
        "level_metrics": level_metrics,
        "consecutive_change_metrics": change_metrics,
        "per_subject": per_subject,
        "provenance": {
            "teacher_checkpoint_sha256": (
                cache["teacher_checkpoint_sha256"]
            ),
            "cache_manifest_sha256": sha256(
                cache_manifest_file
            ),
            "diagnostic_source_sha256": sha256(
                Path(__file__)
            ),
            "test_set_accessed": False,
        },
        "limitations": [
            "Development-fold validation only",
            "Teacher predictions are not H2 student predictions",
            "Unique timeline points are counted once per recording",
            "Early and late timeline coverage differs by recording",
            "Adjacent measurements are temporally correlated",
            "This is not a matched H0/H1/H2 forecasting comparison",
        ],
    }

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = (
        args.output_base
        / f"fold_01_{timestamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    (output / "teacher_quality.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V1 — H2 Recognition Teacher Quality",
        "",
        "- Teacher: B2 H0 physiology-only",
        "- Outer validation subjects: 1–5",
        f"- H2 histories: {n_sequences}",
        f"- Unique evaluated teacher timestamps: {unique_teacher_points}",
        "- No H2 training performed",
        "",
        "| Metric | Valence | Arousal |",
        "|---|---:|---:|",
    ]

    for metric_name in (
        "mse",
        "mae",
        "ccc",
        "prediction_std",
        "target_std",
        "prediction_to_truth_std_ratio",
    ):
        a = level_metrics["valence"][metric_name]
        b = level_metrics["arousal"][metric_name]

        lines.append(
            f"| Level/{metric_name} | "
            f"{a if a is None else f'{a:.6f}'} | "
            f"{b if b is None else f'{b:.6f}'} |"
        )

    for metric_name in (
        "mse",
        "ccc",
        "prediction_std",
        "target_std",
        "prediction_to_truth_std_ratio",
    ):
        a = change_metrics["valence"][metric_name]
        b = change_metrics["arousal"][metric_name]

        lines.append(
            f"| Consecutive change/{metric_name} | "
            f"{a if a is None else f'{a:.6f}'} | "
            f"{b if b is None else f'{b:.6f}'} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "This audit measures recognition-teacher reliability.",
        "It does not measure H2 student forecasting skill.",
        "No validation subjects were used to train the teacher.",
        "Historical teacher predictions use their own causal windows.",
        "H2 requires separate out-of-fold training predictions.",
    ])

    report_path = (
        output
        / "case_h2_teacher_quality_experiment_report.md"
    )

    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("H2 TEACHER QUALITY AUDIT PASS")
    print("Histories:", n_sequences)
    print("Unique teacher timestamps:", unique_teacher_points)
    print()
    print("\n".join(lines))
    print()
    print("Output:", output)


if __name__ == "__main__":
    main()
