"""CASE-V2 development-only participant distribution-shift audit.

Reads the existing preprocessing-audit CSV. No model execution,
dataset modification, retraining, or sealed-test access.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

FIELDS = ("mean", "std", "p01", "p99")
EXPECTED = {( "waveform", c) for c in (
    "ecg", "bvp", "gsr", "rsp", "skt",
    "emg_zygo", "emg_coru", "emg_trap"
)} | {("recognition_target", c) for c in ("valence", "arousal")}


def robust_z(value, reference):
    """Deviation from training median, scaled by robust MAD."""
    center = statistics.median(reference)
    mad = statistics.median(abs(x - center) for x in reference)
    scale = 1.4826 * mad

    if scale < 1e-10:
        return None if abs(value - center) > 1e-10 else 0.0

    return (value - center) / scale


def analyze(source):
    with source.open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    records = {}
    for row in raw:
        sid = int(row["subject"])
        if not 1 <= sid <= 25:
            raise ValueError(f"Sealed or invalid subject: {sid}")
        expected_split = "validation" if sid <= 5 else "train"
        if row["split"] != expected_split:
            raise ValueError(f"Wrong split for subject {sid}")

        key = (sid, row["kind"], row["channel"])
        if key in records:
            raise ValueError(f"Duplicate subject/channel record: {key}")
        if (row["kind"], row["channel"]) not in EXPECTED:
            raise ValueError(f"Unexpected channel: {key}")

        values = {field: float(row[field]) for field in FIELDS}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"Nonfinite input: {key}")
        records[key] = values

    for sid in range(1, 26):
        observed = {(k, c) for s, k, c in records if s == sid}
        if observed != EXPECTED:
            raise ValueError(f"Incomplete subject {sid}: {observed ^ EXPECTED}")

    results = []
    for kind, channel in sorted(EXPECTED):
        for field in FIELDS:
            reference = [
                records[(sid, kind, channel)][field]
                for sid in range(6, 26)
            ]
            median = statistics.median(reference)

            for sid in range(1, 6):
                value = records[(sid, kind, channel)][field]
                z = robust_z(value, reference)
                results.append({
                    "subject": sid,
                    "kind": kind,
                    "channel": channel,
                    "statistic": field,
                    "value": value,
                    "train_median": median,
                    "robust_z": z,
                })

    return sorted(
        results,
        key=lambda r: (
            r["robust_z"] is None,
            -abs(r["robust_z"]) if r["robust_z"] is not None else 0,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Missing audit CSV: {args.input}")
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite: {args.output_dir}")

    rows = analyze(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    with (args.output_dir / "subject_shift.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "source": str(args.input),
        "training_subjects": list(range(6, 26)),
        "validation_subjects": list(range(1, 6)),
        "sealed_subjects_accessed": False,
        "method": "Training-cohort median and 1.4826*MAD",
        "warning": (
            "Descriptive subject-shift screening, not proof of data corruption "
            "or a causal explanation for model errors. Waveform input statistics "
            "were sampled by the preceding preprocessing audit."
        ),
        "rows": rows,
    }
    (args.output_dir / "subject_shift.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V2 participant distribution-shift screening",
        "",
        "Training subjects: 6–25. Validation subjects: 1–5.",
        "",
        "Deviation is computed relative to the training-cohort median/MAD.",
        "Large deviations flag candidates for investigation, not errors.",
        "",
        "| Subject | Kind | Channel | Statistic | Robust z |",
        "|---:|---|---|---|---:|",
    ]

    for row in rows[:30]:
        z = row["robust_z"]
        lines.append(
            f"| {row['subject']} | {row['kind']} | {row['channel']} | "
            f"{row['statistic']} | {z:.2f} |"
            if z is not None else
            f"| {row['subject']} | {row['kind']} | {row['channel']} | "
            f"{row['statistic']} | undefined |"
        )

    lines += [
        "",
        "## Limitations",
        "",
        "- Only descriptive distribution statistics are tested.",
        "- No raw-signal spectral or anti-aliasing fidelity is established.",
        "- No model-performance causality is established.",
        "- See subject_shift.csv for every validation participant and statistic.",
        "",
    ]

    (args.output_dir / "subject_shift.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("PASS: Subject-shift analysis complete")
    print(f"Output: {args.output_dir}")
    print("Top 10 deviations:")
    for row in rows[:10]:
        z = row["robust_z"]
        print(
            f"Subject {row['subject']:2} "
            f"{row['kind']:19} {row['channel']:10} "
            f"{row['statistic']:4} "
            f"z={z:.2f}" if z is not None else
            f"Subject {row['subject']:2} undefined robust z"
        )


if __name__ == "__main__":
    main()
