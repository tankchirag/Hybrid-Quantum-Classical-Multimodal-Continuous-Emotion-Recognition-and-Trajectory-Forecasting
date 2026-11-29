"""Read-only CASE-V1 H2 temporal-alignment audit.

Checks:
- Physiological windows advance by one timestep.
- Historical VA windows advance by one timestep.
- Forecast target windows advance by one timestep.
- Forecast labels align with subsequent historical labels.
- Availability of prior complete physiology windows.

No pickle deserialization, network access, training or file writes.
"""

from pathlib import Path
import argparse
import json
import numpy as np


def compare(name, a, b, tolerance=1e-5):
    if a.shape != b.shape:
        raise ValueError(
            f"{name}: shape mismatch {a.shape} vs {b.shape}"
        )

    difference = np.abs(a.astype(np.float64) -
                        b.astype(np.float64))

    max_error = float(np.max(difference))
    fraction_matching = float(np.mean(difference <= tolerance))

    result = {
        "name": name,
        "shape": list(a.shape),
        "max_abs_error": max_error,
        "matching_fraction": fraction_matching,
        "all_match": bool(max_error <= tolerance),
    }

    return result


def audit_file(path):
    with np.load(path, allow_pickle=False) as archive:
        X = archive["X"]
        history = archive["label_history"]
        future = archive["y"]
        subject = int(archive["subject_id"])
        video = int(archive["video_id"])
        metadata = str(archive["metadata"].item())

    if not (1 <= subject <= 25):
        raise RuntimeError("Sealed test subject not permitted")

    if X.ndim != 3 or X.shape[1:] != (120, 8):
        raise ValueError("Unexpected X dimensions")

    if history.shape != (len(X), 120, 2):
        raise ValueError("Unexpected history dimensions")

    if future.shape != (len(X), 20, 2):
        raise ValueError("Unexpected forecast dimensions")

    if len(X) < 2:
        raise ValueError("At least two windows required")

    if not all(np.isfinite(a).all()
               for a in (X, history, future)):
        raise ValueError("Nonfinite dataset values")

    checks = [
        compare(
            "X overlap, stride 1",
            X[:-1, 1:, :],
            X[1:, :-1, :],
        ),
        compare(
            "label_history overlap, stride 1",
            history[:-1, 1:, :],
            history[1:, :-1, :],
        ),
        compare(
            "future overlap, stride 1",
            future[:-1, 1:, :],
            future[1:, :-1, :],
        ),
        compare(
            "current historical VA equals next window prior VA",
            history[:-1, -1, :],
            history[1:, -2, :],
        ),
        compare(
            "first forecast target equals next window current VA",
            future[:-1, 0, :],
            history[1:, -1, :],
        ),
    ]

    # A full teacher window ending at the previous historical
    # timestamp is located at the previous window index, provided
    # stride-one alignment passes.
    #
    # To obtain 119 separate past predictions from complete 120-step
    # teacher windows, the current index must be at least 119.
    full_history = 119
    eligible = max(0, len(X) - full_history)

    return {
        "file": str(path),
        "subject_id": subject,
        "video_id": video,
        "n_windows": len(X),
        "observed_history_steps": 120,
        "lagged_history_steps": 119,
        "complete_context_eligible_windows": eligible,
        "complete_context_ineligible_windows": len(X) - eligible,
        "checks": checks,
        "metadata_preview": metadata[:500],
        "all_checks_pass": all(c["all_match"] for c in checks),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        type=Path,
        default=Path(
            "runs/case_b2_cv_folds/20261126/fold_01/"
            "samples/sub_01_vid_01.npz"
        ),
    )
    args = parser.parse_args()

    report = audit_file(args.sample)
    print(json.dumps(report, indent=2))

    if not report["all_checks_pass"]:
        raise SystemExit(
            "ALIGNMENT NOT VERIFIED: investigate before building H2"
        )

    print("H2 TEMPORAL ALIGNMENT PASS")
    print(
        "NOTE: Complete-context eligibility is conditional on "
        "the confirmed stride-one and target-time conventions."
    )


if __name__ == "__main__":
    main()
