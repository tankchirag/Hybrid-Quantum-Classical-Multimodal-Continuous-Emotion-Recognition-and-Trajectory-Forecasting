"""Read-only CASE Fold-1 matched-validation forecast-label dynamics audit."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(arrays):
    curves = np.concatenate(arrays, axis=0).astype(np.float64)

    if curves.ndim != 2 or curves.shape[1] != 20:
        raise ValueError(f"Unexpected forecast labels {curves.shape}")
    if not np.isfinite(curves).all():
        raise ValueError("Nonfinite forecast labels")

    adjacent = np.diff(curves, axis=1)
    relative = curves - curves[:, :1]
    absolute_steps = np.abs(adjacent)
    window_sd = curves.std(axis=1)

    return {
        "windows": int(len(curves)),
        "adjacent_steps": int(adjacent.size),
        "mean_abs_adjacent_change": float(absolute_steps.mean()),
        "median_abs_adjacent_change": float(
            np.median(absolute_steps)
        ),
        "p95_abs_adjacent_change": float(
            np.percentile(absolute_steps, 95)
        ),
        "p99_abs_adjacent_change": float(
            np.percentile(absolute_steps, 99)
        ),
        "adjacent_zero_change_mse": float(
            np.mean(adjacent ** 2)
        ),
        "mean_abs_first_to_last_change": float(
            np.abs(curves[:, -1] - curves[:, 0]).mean()
        ),
        "mean_abs_first_step_relative_change": float(
            np.abs(relative).mean()
        ),
        "mean_within_window_sd": float(window_sd.mean()),
        "median_within_window_sd": float(
            np.median(window_sd)
        ),
        "fraction_adjacent_abs_change_gt_0_001": float(
            (absolute_steps > 0.001).mean()
        ),
        "fraction_adjacent_abs_change_gt_0_01": float(
            (absolute_steps > 0.01).mean()
        ),
        "fraction_adjacent_abs_change_gt_0_05": float(
            (absolute_steps > 0.05).mean()
        ),
        "fraction_windows_first_last_change_gt_0_05": float(
            (np.abs(curves[:, -1] - curves[:, 0]) > 0.05).mean()
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-fold", required=True, type=Path)
    parser.add_argument("--v2-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    with args.v2_manifest.open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) != 7100:
        raise ValueError("Expected 7100 matched validation windows")

    grouped = defaultdict(list)
    identities = set()

    for row in rows:
        if row["split"] != "validation":
            raise ValueError("Unexpected split")

        subject = int(row["subject_id"])
        video = int(row["video_id"])
        index = int(row["v1_window_start"])

        if not (1 <= subject <= 5 and 1 <= video <= 8):
            raise ValueError("Forbidden participant/video")
        if index < 1:
            raise ValueError("Unexpected V1 first-window inclusion")
        if int(row["frame_start"]) != index - 1:
            raise ValueError("Window alignment mismatch")

        key = subject, video, index
        if key in identities:
            raise ValueError(f"Duplicate key {key}")
        identities.add(key)
        grouped[(subject, video)].append(index)

    if len(grouped) != 40:
        raise ValueError("Expected 40 validation videos")

    by_label = {
        label: [] for label in ("valence", "arousal")
    }
    per_subject = {
        subject: {
            label: [] for label in ("valence", "arousal")
        }
        for subject in range(1, 6)
    }

    for (subject, video), indices in sorted(grouped.items()):
        source = (
            args.v1_fold / "samples" /
            f"sub_{subject:02d}_vid_{video:02d}.npz"
        )

        with np.load(source, allow_pickle=False) as archive:
            y = archive["y"][sorted(indices)]

        if y.ndim != 3 or y.shape[1:] != (20, 2):
            raise ValueError(f"Invalid target shape: {source}")

        for channel, label in enumerate(("valence", "arousal")):
            curves = y[:, :, channel]
            by_label[label].append(curves)
            per_subject[subject][label].append(curves)

    report = {
        "status": "LABEL_DYNAMICS_AUDIT_COMPLETE",
        "scope": "CASE Fold-1 matched validation targets",
        "validation_subjects": [1, 2, 3, 4, 5],
        "videos": len(grouped),
        "windows": len(identities),
        "sample_interval_seconds": 0.5,
        "forecast_steps": 20,
        "global": {
            label: summarize(arrays)
            for label, arrays in by_label.items()
        },
        "per_subject": {
            str(subject): {
                label: summarize(arrays)
                for label, arrays in channels.items()
            }
            for subject, channels in per_subject.items()
        },
        "sealed_test_accessed": False,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")

    print("LABEL_DYNAMICS_AUDIT_COMPLETE")
    print("Matched validation windows:", len(identities))

    for label, stats in report["global"].items():
        print(f"\n{label.upper()}")
        for key, value in stats.items():
            print(f"  {key}: {value}")

    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()
