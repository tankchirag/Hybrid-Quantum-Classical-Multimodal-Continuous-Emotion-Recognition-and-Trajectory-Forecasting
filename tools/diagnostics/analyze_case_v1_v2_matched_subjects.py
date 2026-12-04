"""Subject-level paired analysis of existing CASE V1/V2 B2 results.

No model inference, training, raw-data access or sealed-test access.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

TASKS = ("recognition", "forecasting", "recognition_hold")
LABELS = ("valence", "arousal")
SUBJECTS = tuple(range(1, 6))


def analyze(document):
    if document["matched_windows"] != 7100:
        raise ValueError("Expected 7100 matched validation windows")
    if document.get("sealed_test_accessed") is not False:
        raise ValueError("Test isolation not confirmed")

    v1 = document["v1"]
    v2 = document["v2_validation"]

    if v1["windows"] != 7100 or v2["windows"] != 7100:
        raise ValueError("Evaluation window counts differ")

    if set(map(int, v1["per_subject"])) != set(SUBJECTS):
        raise ValueError("V1 participant mismatch")
    if set(map(int, v2["per_subject"])) != set(SUBJECTS):
        raise ValueError("V2 participant mismatch")

    rows = []

    for subject in SUBJECTS:
        left = v1["per_subject"][str(subject)]
        right = v2["per_subject"][str(subject)]

        for task in TASKS:
            for label in LABELS:
                a = left[task][label]
                b = right[task][label]

                a_mse = float(a["mse"])
                b_mse = float(b["mse"])
                a_ccc = float(a["ccc"])
                b_ccc = float(b["ccc"])

                rows.append({
                    "subject": subject,
                    "task": task,
                    "label": label,
                    "v1_mse": a_mse,
                    "v2_mse": b_mse,
                    "v2_minus_v1_mse": b_mse - a_mse,
                    "v1_ccc": a_ccc,
                    "v2_ccc": b_ccc,
                    "v2_minus_v1_ccc": b_ccc - a_ccc,
                })

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output directory exists; refusing overwrite")

    document = json.loads(args.comparison.read_text())
    rows = analyze(document)

    counts = {}
    for task in TASKS:
        for label in LABELS:
            subset = [
                r for r in rows
                if r["task"] == task and r["label"] == label
            ]
            counts[f"{task}_{label}"] = {
                "v2_better_mse_subjects": sum(
                    r["v2_minus_v1_mse"] < 0 for r in subset
                ),
                "v2_better_ccc_subjects": sum(
                    r["v2_minus_v1_ccc"] > 0 for r in subset
                ),
                "total_subjects": len(subset),
            }

    args.output_dir.mkdir(parents=True, exist_ok=False)

    with (args.output_dir / "by_subject.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (args.output_dir / "summary.json").write_text(
        json.dumps({
            "matched_windows": 7100,
            "validation_subjects": list(SUBJECTS),
            "counts": counts,
            "limitations": [
                "Only five held-out participants",
                "Highly overlapping temporal windows",
                "Historical checkpoint configurations differ",
                "Counts are descriptive, not statistical significance",
            ],
            "sealed_test_accessed": False,
        }, indent=2) + "\n"
    )

    lines = [
        "# CASE-V1/V2 B2 — Paired participant analysis",
        "",
        "7,100 matched windows; five held-out participants.",
        "",
        "Negative V2−V1 MSE indicates an improvement.",
        "",
        "| Subject | Task | Channel | V1 MSE | V2 MSE | Difference |",
        "|---|---|---|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            f"| {r['subject']} | {r['task']} | {r['label']} | "
            f"{r['v1_mse']:.5f} | {r['v2_mse']:.5f} | "
            f"{r['v2_minus_v1_mse']:+.5f} |"
        )

    lines.extend(["", "## Participant-level improvement counts", ""])

    for metric, c in counts.items():
        lines.append(
            f"- {metric}: V2 lower MSE for "
            f"{c['v2_better_mse_subjects']}/5 subjects; "
            f"higher CCC for {c['v2_better_ccc_subjects']}/5."
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "This analysis is descriptive, not a significance test.",
        "Five participants are too few for strong statistical claims.",
        "The models have different training configurations.",
        "No causal effect of waveform preservation can be inferred.",
        "",
    ])

    report = "\n".join(lines)
    (args.output_dir / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
