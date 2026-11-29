"""CASE H2 eligibility-selection audit.

Compares the full Fold 1 validation set with its strict-context
H2-eligible subset. Uses only immutable CASE-V1 arrays and the
previously generated eligibility index.

This script evaluates data characteristics, not H2 model skill.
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
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def calculate(history, future):
    """Measure reference errors and actual future changes."""
    if history.ndim != 3 or history.shape[1:] != (120, 2):
        raise ValueError("Unexpected history shape")

    if future.shape != (len(history), 20, 2):
        raise ValueError("Unexpected forecast shape")

    if len(history) == 0:
        raise ValueError("Empty evaluation subset")

    previous = history[:, -2, :]
    current = history[:, -1, :]
    endpoint = future[:, -1, :] - future[:, 0, :]
    consecutive = np.diff(future, axis=1)

    result = {"n_windows": len(history)}

    for c, name in enumerate(LABELS):
        truth = future[:, :, c]

        lagged = previous[:, None, c]
        privileged = current[:, None, c]

        endpoint_change = endpoint[:, c]

        result[name] = {
            "lagged_persistence_mse": float(
                np.mean((truth - lagged) ** 2)
            ),
            "current_persistence_mse_privileged": float(
                np.mean((truth - privileged) ** 2)
            ),
            "consecutive_change_mae": float(
                np.mean(np.abs(consecutive[:, :, c]))
            ),
            "within_horizon_delta_std": float(
                np.std(truth[:, 1:] - truth[:, :1])
            ),
            "endpoint_change_mae": float(
                np.mean(np.abs(endpoint_change))
            ),
            "endpoint_change_std": float(
                np.std(endpoint_change)
            ),
            "endpoint_abs_change_gt_0_10_fraction": float(
                np.mean(np.abs(endpoint_change) > 0.10)
            ),
        }

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eligibility-dir",
        type=Path,
        required=True,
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
        default=Path("runs/case_h2_subset_audit"),
    )
    args = parser.parse_args()

    index_file = (
        args.eligibility_dir / "eligible_window_index.csv"
    )
    summary_file = (
        args.eligibility_dir / "eligibility_summary.json"
    )
    validation_manifest = (
        args.fold_root / "manifests/validation_manifest.csv"
    )

    plan = json.loads(
        summary_file.read_text(encoding="utf-8")
    )

    if plan["fold"] != 1:
        raise RuntimeError("Expected development Fold 1")

    if plan["provenance"]["test_set_accessed"] is not False:
        raise RuntimeError("Invalid eligibility provenance")

    if (
        sha256(validation_manifest)
        != plan["provenance"]["validation_manifest_sha256"]
    ):
        raise RuntimeError("Validation manifest changed")

    manifest_rows = read_csv(validation_manifest)

    if len(manifest_rows) != 40:
        raise RuntimeError("Expected 40 validation recordings")

    eligible_rows = [
        row for row in read_csv(index_file)
        if row["split"] == "validation"
    ]

    eligible = {}

    for row in eligible_rows:
        filename = row["file_name"]
        index = int(row["current_window_index"])
        first = int(row["teacher_first_index"])
        last = int(row["teacher_last_index"])

        if first != index - 119 or last != index - 1:
            raise RuntimeError("Invalid causal teacher range")

        key = (filename, index)

        if key in eligible:
            raise RuntimeError("Duplicate eligible window")

        eligible[key] = int(row["subject_id"])

    if len(eligible) != 2485:
        raise RuntimeError(
            f"Expected 2485 eligible windows, got {len(eligible)}"
        )

    results = {}
    sample_root = (args.fold_root / "samples").resolve()

    for row in manifest_rows:
        filename = row["file_name"]
        sid = int(row["subject_id"])

        if sid not in range(1, 6):
            raise RuntimeError("Unexpected Fold 1 subject")

        path = (sample_root / filename).resolve()

        if not path.is_relative_to(sample_root):
            raise RuntimeError("Unsafe manifest path")

        with np.load(path, allow_pickle=False) as archive:
            history = archive["label_history"].astype(
                np.float64
            )
            future = archive["y"].astype(np.float64)

            if int(archive["subject_id"]) != sid:
                raise RuntimeError("Subject mismatch")

        if future.shape != (len(history), 20, 2):
            raise RuntimeError("Invalid recording dimensions")

        selected = np.array([
            (filename, i) in eligible
            for i in range(len(history))
        ], dtype=bool)

        for i in np.flatnonzero(selected):
            if eligible[(filename, int(i))] != sid:
                raise RuntimeError("Eligibility subject mismatch")

        for subset, mask in (
            ("full", np.ones(len(history), dtype=bool)),
            ("eligible", selected),
        ):
            results.setdefault(subset, []).append(
                (history[mask], future[mask])
            )

    report = {}

    for subset, arrays in results.items():
        histories = np.concatenate([a for a, _ in arrays])
        futures = np.concatenate([b for _, b in arrays])
        report[subset] = calculate(histories, futures)

    if report["full"]["n_windows"] != 7140:
        raise RuntimeError("Full validation count mismatch")

    if report["eligible"]["n_windows"] != 2485:
        raise RuntimeError("Eligible validation count mismatch")

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    out = args.output_base / f"fold_01_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    artifact = {
        "experiment": "CASE H2 eligibility selection-bias audit",
        "fold": 1,
        "selection": "complete-context causal H2",
        "full": report["full"],
        "eligible": report["eligible"],
        "provenance": {
            "eligibility_index_sha256": sha256(index_file),
            "validation_manifest_sha256": sha256(
                validation_manifest
            ),
            "source_sha256": sha256(Path(__file__)),
            "test_set_accessed": False,
        },
    }

    (out / "subset_audit.json").write_text(
        json.dumps(artifact, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V1 H2 — Eligibility Selection Audit",
        "",
        "Development Fold 1, validation subjects 1–5.",
        "",
        "This report compares data characteristics, not models.",
        "",
        "| Metric | Full validation | H2-eligible |",
        "|---|---:|---:|",
        (
            f"| Windows | {report['full']['n_windows']} | "
            f"{report['eligible']['n_windows']} |"
        ),
    ]

    for label in LABELS:
        for key in report["full"][label]:
            lines.append(
                f"| {label}/{key} | "
                f"{report['full'][label][key]:.6f} | "
                f"{report['eligible'][label][key]:.6f} |"
            )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- H2 eligibility excludes early recording windows.",
        "- A lower eligible-subset MSE does not demonstrate model gain.",
        "- H0/H1/H2 must be evaluated on identical eligible indices.",
        "- The sealed test subjects were not accessed.",
        "- Overlapping windows are not independent samples.",
        "",
        "## Provenance",
        "",
        f"- Eligibility index SHA256: `{sha256(index_file)}`",
        f"- Source SHA256: `{sha256(Path(__file__))}`",
    ])

    filename = (
        out / "case_h2_subset_selection_experiment_report.md"
    )

    filename.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("H2 SUBSET AUDIT PASS")
    print("Full:", report["full"]["n_windows"])
    print("Eligible:", report["eligible"]["n_windows"])
    print("Report:", filename)
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
