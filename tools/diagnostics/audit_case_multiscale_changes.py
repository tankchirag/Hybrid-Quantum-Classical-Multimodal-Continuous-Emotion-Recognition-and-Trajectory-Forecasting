"""Read-only multi-timescale CASE Fold-1 validation-label audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HORIZONS = {
    "2_seconds": 4,
    "5_seconds": 10,
    "9_5_seconds": 19,
}
LABELS = ("valence", "arousal")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def statistics(values):
    changes = np.asarray(values, dtype=np.float64).reshape(-1)
    require(changes.size > 0, "Empty change array")
    require(np.isfinite(changes).all(), "Nonfinite change values")

    absolute = np.abs(changes)
    return {
        "n": int(changes.size),
        "mean_signed_change": float(changes.mean()),
        "mean_abs_change": float(absolute.mean()),
        "median_abs_change": float(np.median(absolute)),
        "p90_abs_change": float(np.percentile(absolute, 90)),
        "p95_abs_change": float(np.percentile(absolute, 95)),
        "p99_abs_change": float(np.percentile(absolute, 99)),
        "signed_change_std": float(changes.std()),
        "zero_change_mse": float(np.mean(changes ** 2)),
        "fraction_abs_gt_0_01": float(np.mean(absolute > 0.01)),
        "fraction_abs_gt_0_05": float(np.mean(absolute > 0.05)),
        "fraction_abs_gt_0_10": float(np.mean(absolute > 0.10)),
        "fraction_positive_gt_0_05": float(np.mean(changes > 0.05)),
        "fraction_negative_lt_minus_0_05": float(
            np.mean(changes < -0.05)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-fold", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    require(not args.output.exists(), "Refusing to overwrite audit")
    gate = json.loads(args.preflight.read_text())
    require(gate["status"] == "PASS", "Gate A failed")
    require(gate["sealed_test_accessed"] is False,
            "Test isolation not verified")
    require(
        digest(args.manifest) ==
        gate["splits"]["validation"]["v2_manifest_sha256"],
        "Validation manifest differs from Gate A",
    )

    with args.manifest.open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(csv.DictReader(stream))

    require(len(rows) == 7100, "Incorrect window count")

    grouped = defaultdict(list)
    identities = set()

    for row in rows:
        require(row["split"] == "validation", "Wrong split")
        s = int(row["subject_id"])
        v = int(row["video_id"])
        w = int(row["v1_window_start"])
        frame = int(row["frame_start"])

        require(1 <= s <= 5, "Forbidden subject")
        require(1 <= v <= 8, "Unexpected video")
        require(w >= 1 and frame == w - 1,
                "Invalid V1/V2 temporal correspondence")
        require((s, v, w) not in identities, "Duplicate window")

        identities.add((s, v, w))
        grouped[(s, v)].append(w)

    require(len(grouped) == 40, "Expected 40 subject-video pairs")
    require(
        {s for s, _ in grouped} == set(range(1, 6)),
        "Incomplete validation participants",
    )

    data = {
        label: {h: [] for h in HORIZONS}
        for label in LABELS
    }
    subjects = {
        str(s): {
            label: {h: [] for h in HORIZONS}
            for label in LABELS
        }
        for s in range(1, 6)
    }

    for (s, v), window_ids in sorted(grouped.items()):
        source = (
            args.v1_fold / "samples" /
            f"sub_{s:02d}_vid_{v:02d}.npz"
        )

        with np.load(source, allow_pickle=False) as archive:
            y = archive["y"][sorted(window_ids)]

        require(y.shape == (len(window_ids), 20, 2),
                f"Unexpected target shape: {source}")
        require(np.isfinite(y).all(), f"Nonfinite targets: {source}")

        for channel, label in enumerate(LABELS):
            curves = y[:, :, channel].astype(np.float64)

            for horizon, offset in HORIZONS.items():
                # Label-only change relative to FIRST future label.
                difference = curves[:, offset] - curves[:, 0]
                data[label][horizon].append(difference)
                subjects[str(s)][label][horizon].append(difference)

    global_report = {
        label: {
            horizon: statistics(np.concatenate(items))
            for horizon, items in horizons.items()
        }
        for label, horizons in data.items()
    }

    per_subject = {
        subject: {
            label: {
                horizon: statistics(np.concatenate(items))
                for horizon, items in horizons.items()
            }
            for label, horizons in channels.items()
        }
        for subject, channels in subjects.items()
    }

    report = {
        "status": "MULTISCALE_AUDIT_COMPLETE",
        "scope": "CASE Fold-1 matched validation, labels only",
        "windows": len(identities),
        "subjects": list(range(1, 6)),
        "sampling_hz": 2,
        "change_anchor": "first future label, diagnostic only",
        "manifest_sha256": digest(args.manifest),
        "global": global_report,
        "per_subject": per_subject,
        "sealed_test_accessed": False,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")

    print("MULTISCALE_AUDIT_COMPLETE", flush=True)

    for label, horizons in global_report.items():
        print(f"\n{label.upper()}", flush=True)

        for horizon, result in horizons.items():
            print(
                f"  {horizon}: "
                f"mean_abs={result['mean_abs_change']:.6f} "
                f"zero_MSE={result['zero_change_mse']:.8f} "
                f"fraction_>0.05="
                f"{result['fraction_abs_gt_0_05']:.4f}",
                flush=True,
            )

    print(f"\nSaved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
