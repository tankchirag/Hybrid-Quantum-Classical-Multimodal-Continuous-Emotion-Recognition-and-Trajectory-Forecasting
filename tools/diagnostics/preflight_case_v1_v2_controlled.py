"""Read-only preflight for matched CASE-V1/V2 Fold-1 B2 training.

Validates development-only manifests, V1 NPZ window counts,
exact V1/V2 window identities and deterministic grouped batches.

No model inference, training, checkpoint writes or sealed-test access.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

EXPECTED_SPLITS = {
    "train": {
        "subjects": set(range(6, 26)),
        "files": 160,
        "windows": 28400,
    },
    "validation": {
        "subjects": set(range(1, 6)),
        "files": 40,
        "windows": 7100,
    },
}
PATTERN = re.compile(r"^sub_(\d{2})_vid_(\d{2})\.npz$")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key_for_filename(name):
    match = PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected CASE filename: {name}")
    subject, video = map(int, match.groups())
    if not (1 <= subject <= 25 and 1 <= video <= 8):
        raise ValueError(f"Forbidden subject/video: {name}")
    return subject, video


def verify_split(v1fold, v2root, split):
    expected = EXPECTED_SPLITS[split]

    v1_file = v1fold / "manifests" / f"{split}_manifest.csv"
    v2_file = (
        v2root / "processed_v2" / "manifests"
        / f"fold1_{split}.csv"
    )

    v1_rows = read_csv(v1_file)
    v2_rows = read_csv(v2_file)

    v1_files = {}

    for row in v1_rows:
        name = row["file_name"]
        subject, video = key_for_filename(name)

        if int(row["subject_id"]) != subject:
            raise ValueError(f"V1 subject conflict: {name}")
        if subject not in expected["subjects"]:
            raise ValueError(f"Wrong V1 split: {name}")
        if (subject, video) in v1_files:
            raise ValueError(f"Duplicate V1 video: {name}")

        v1_files[(subject, video)] = name

    if len(v1_files) != expected["files"]:
        raise ValueError(f"Wrong V1 file count: {split}")

    # Construct expected V1 window keys directly from the
    # actual source NPZ lengths. Window zero is excluded.
    expected_keys = set()
    source_shapes = {}

    for (subject, video), name in sorted(v1_files.items()):
        source = v1fold / "samples" / name
        if not source.is_file():
            raise FileNotFoundError(source)

        with np.load(source, allow_pickle=False) as archive:
            x = archive["X"]
            n = int(x.shape[0])

            if x.ndim != 3 or x.shape[1:] != (120, 8):
                raise ValueError(f"Unexpected V1 shape: {source}")
            if archive["y"].shape != (n, 20, 2):
                raise ValueError(f"Unexpected V1 forecast shape: {source}")
            if archive["label_history"].shape != (n, 120, 2):
                raise ValueError(f"Unexpected V1 history shape: {source}")

        if n < 2:
            raise ValueError(f"Too few V1 windows: {source}")

        source_shapes[name] = n

        for index in range(1, n):
            expected_keys.add((subject, video, index))

    actual_keys = set()

    for row in v2_rows:
        subject = int(row["subject_id"])
        video = int(row["video_id"])
        window = int(row["v1_window_start"])
        frame = int(row["frame_start"])

        if row["split"] != split:
            raise ValueError("V2 manifest split mismatch")
        if subject not in expected["subjects"]:
            raise ValueError("V2 participant outside assigned split")
        if (subject, video) not in v1_files:
            raise ValueError("V2 references unknown V1 video")
        if window < 1 or frame != window - 1:
            raise ValueError("V1/V2 window offset mismatch")
        if int(row["observation_steps"]) != 120:
            raise ValueError("Observation length mismatch")
        if int(row["forecast_steps"]) != 20:
            raise ValueError("Forecast horizon mismatch")

        key = subject, video, window
        if key in actual_keys:
            raise ValueError(f"Duplicate V2 window: {key}")
        actual_keys.add(key)

    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)[:5]
        extra = sorted(actual_keys - expected_keys)[:5]
        raise ValueError(
            f"{split}: window mismatch; "
            f"missing={missing}; extra={extra}"
        )

    if len(actual_keys) != expected["windows"]:
        raise ValueError(
            f"{split}: expected {expected['windows']} windows, "
            f"got {len(actual_keys)}"
        )

    if {s for s, _, _ in actual_keys} != expected["subjects"]:
        raise ValueError(f"{split}: participant coverage mismatch")

    return sorted(actual_keys), {
        "split": split,
        "subjects": sorted(expected["subjects"]),
        "video_count": len(v1_files),
        "matched_windows": len(actual_keys),
        "excluded_first_windows": len(v1_files),
        "v1_manifest_sha256": digest(v1_file),
        "v2_manifest_sha256": digest(v2_file),
        "v1_sample_window_counts": source_shapes,
    }


def grouped_batch_schedule(keys, batch_size, seed):
    """Match V2 grouped-batch construction using canonical identities."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    groups = defaultdict(list)
    for key in keys:
        groups[key[:2]].append(key)

    rng = random.Random(seed)
    batches = []

    for group in sorted(groups):
        indices = sorted(groups[group])
        rng.shuffle(indices)
        batches.extend(
            indices[i:i + batch_size]
            for i in range(0, len(indices), batch_size)
        )

    rng.shuffle(batches)
    return batches


def schedule_hash(schedule):
    encoded = json.dumps(
        schedule, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def preflight(v1fold, v2root, batch_size, seed, epochs):
    if epochs < 1:
        raise ValueError("Epoch count must be positive")

    splits = {}
    schedules = {}

    for split in ("train", "validation"):
        keys, info = verify_split(v1fold, v2root, split)
        splits[split] = info

        if split == "train":
            for epoch in range(epochs):
                schedule = grouped_batch_schedule(
                    keys, batch_size, seed + epoch
                )
                flattened = [key for batch in schedule for key in batch]
                if len(flattened) != len(keys):
                    raise ValueError("Batch coverage mismatch")
                if len(set(flattened)) != len(keys):
                    raise ValueError("Repeated window in an epoch")
                if set(flattened) != set(keys):
                    raise ValueError("Missing window in epoch")

                schedules[str(epoch + 1)] = {
                    "seed": seed + epoch,
                    "batches": len(schedule),
                    "window_count": len(flattened),
                    "sha256": schedule_hash(schedule),
                }

        else:
            schedules["validation"] = {
                "batches_sequential": math.ceil(len(keys) / batch_size),
                "window_count": len(keys),
            }

    train_ids = set(splits["train"]["subjects"])
    validation_ids = set(splits["validation"]["subjects"])
    if train_ids & validation_ids:
        raise ValueError("Training/validation subject overlap")

    return {
        "status": "PASS",
        "scope": "Fold 1 development-only matched-data preflight",
        "fold": 1,
        "batch_size": batch_size,
        "seed": seed,
        "epochs": epochs,
        "splits": splits,
        "batch_schedules": schedules,
        "model_forward_tested": False,
        "optimizer_tested": False,
        "gpu_training_started": False,
        "sealed_test_accessed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-fold", required=True, type=Path)
    parser.add_argument("--v2-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output already exists; refusing overwrite")

    result = preflight(
        args.v1_fold, args.v2_root,
        args.batch_size, args.seed, args.epochs
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "preflight.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("MATCHED CONTROLLED-DATA PREFLIGHT PASS")
    for split, info in result["splits"].items():
        print(
            split,
            "videos:", info["video_count"],
            "windows:", info["matched_windows"],
            "excluded first windows:", info["excluded_first_windows"],
        )

    for epoch, info in result["batch_schedules"].items():
        print("Schedule:", epoch, info)

    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
