"""Prepare four CASE H2 inner teacher folds.

Only the frozen outer-fold training manifest is used.
No outer validation participants and no sealed test data.
No training or GPU execution.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


OUTER = Path(
    "runs/case_b2_cv_folds/20261126/fold_01"
)

OUTPUT = Path(
    "runs/case_h2_inner_folds/20261128"
)

GROUPS = [
    list(range(6, 11)),
    list(range(11, 16)),
    list(range(16, 21)),
    list(range(21, 26)),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    if not fields or not {"file_name", "subject_id"} <= set(fields):
        raise RuntimeError("Invalid source manifest")

    return fields, rows


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    from training.train_case_b2_grouped_cv import verify_fold

    outer_info = verify_fold(
        Path("runs/case_b2_cv_folds/20261126/fold_manifest.json"),
        1,
    )

    source_path = OUTER / "manifests/train_manifest.csv"
    fields, source = read_csv(source_path)

    expected = set(range(6, 26))

    if len(source) != 160:
        raise RuntimeError("Expected 160 outer-training recordings")

    if {int(r["subject_id"]) for r in source} != expected:
        raise RuntimeError("Outer-training subjects differ")

    names = [r["file_name"] for r in source]
    if len(set(names)) != 160:
        raise RuntimeError("Duplicate source recordings")

    # Resolve the existing samples symlink. Do not copy datasets.
    samples = (OUTER / "samples").resolve(strict=True)

    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}. "
            "Frozen manifests must not be overwritten."
        )

    OUTPUT.mkdir(parents=True)

    document = {
        "experiment": "CASE H2 inner recognition-teacher folds",
        "outer_fold": 1,
        "source_manifest_sha256": digest(source_path),
        "outer_manifest_sha256": outer_info["manifest_sha256"],
        "outer_training_subject_ids": sorted(expected),
        "outer_validation_subject_ids": list(range(1, 6)),
        "sealed_test_subject_ids": list(range(26, 31)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_set_accessed": False,
        "folds": [],
    }

    predicted_subjects = set()
    predicted_files = set()

    for number, held_out in enumerate(GROUPS, start=1):
        validation_ids = set(held_out)
        training_ids = expected - validation_ids

        assert len(training_ids) == 15
        assert len(validation_ids) == 5
        assert not (training_ids & validation_ids)

        inner_train = [
            row for row in source
            if int(row["subject_id"]) in training_ids
        ]

        inner_val = [
            row for row in source
            if int(row["subject_id"]) in validation_ids
        ]

        if len(inner_train) != 120 or len(inner_val) != 40:
            raise RuntimeError(
                f"Inner fold {number}: incorrect recording counts"
            )

        train_files = {r["file_name"] for r in inner_train}
        val_files = {r["file_name"] for r in inner_val}

        if train_files & val_files:
            raise RuntimeError("Recording leakage detected")

        predicted_subjects.update(validation_ids)
        predicted_files.update(val_files)

        root = OUTPUT / f"inner_{number:02d}"
        manifests = root / "manifests"
        manifests.mkdir(parents=True)

        (root / "samples").symlink_to(
            samples, target_is_directory=True
        )

        train_path = manifests / "train_manifest.csv"
        val_path = manifests / "validation_manifest.csv"

        write_csv(train_path, fields, inner_train)
        write_csv(val_path, fields, inner_val)

        document["folds"].append({
            "inner_fold": number,
            "dataset_root": str(root.resolve()),
            "training_subject_ids": sorted(training_ids),
            "prediction_subject_ids": sorted(validation_ids),
            "train_recordings": len(inner_train),
            "prediction_recordings": len(inner_val),
            "train_manifest_sha256": digest(train_path),
            "validation_manifest_sha256": digest(val_path),
        })

        print(
            f"INNER {number} PASS: "
            f"train_subjects={sorted(training_ids)} "
            f"prediction_subjects={sorted(validation_ids)}"
        )

    if predicted_subjects != expected:
        raise RuntimeError("Incomplete participant coverage")

    if predicted_files != set(names):
        raise RuntimeError("Incomplete recording coverage")

    manifest_path = OUTPUT / "inner_fold_manifest.json"

    manifest_path.write_text(
        json.dumps(document, indent=2) + "\n",
        encoding="utf-8",
    )

    print("H2 INNER-FOLD PREPARATION PASS")
    print("Inner folds:", 4)
    print("Train recordings per fold:", 120)
    print("Prediction recordings per fold:", 40)
    print("Covered outer-training subjects:", 20)
    print("No participant overlap within any inner fold")
    print("No outer-validation or sealed-test access")
    print("Manifest:", manifest_path)
    print("SHA256:", digest(manifest_path))


if __name__ == "__main__":
    main()
