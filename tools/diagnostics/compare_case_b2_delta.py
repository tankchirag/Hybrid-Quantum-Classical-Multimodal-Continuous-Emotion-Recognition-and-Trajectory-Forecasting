"""Compare CASE B2 H1 MSE-only against H1+Delta evaluation artifacts.

Reads immutable numerical outputs. Writes a dedicated experiment report
without modifying either checkpoint or its evaluation results.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

H1_ROOT = Path("runs/case_history_ablation/evaluation")
DELTA_ROOT = Path("runs/case_b2_delta_h1_cv/evaluation")
OUTPUT_ROOT = Path("runs/case_b2_delta_h1_cv/comparison")


def latest(root: Path, prefix: str) -> Path:
    candidates = sorted(root.glob(f"{prefix}*/evaluation.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No evaluation.json found for {prefix} under {root}"
        )
    return candidates[-1]


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    h0_file = latest(H1_ROOT, "b2_h1_fold01_")
    h1_file = latest(DELTA_ROOT, "b2_h1_delta_fold01_")

    base = read(h0_file)
    delta = read(h1_file)

    for report in (base, delta):
        assert report["fold"] == 1
        assert report["validation_subject_ids"] == [1, 2, 3, 4, 5]
        assert report["overall"]["n_windows"] == 7140
        assert report["test_set_accessed"] is False

    assert (
        base["fold_manifest_sha256"]
        == delta["fold_manifest_sha256"]
    )

    assert (
        base["checkpoint_sha256"]
        != delta["checkpoint_sha256"]
    ), "Expected independently trained checkpoints"

    lines = [
        "# CASE B2 — H1 versus H1+Delta Experimental Comparison",
        "",
        "## Experiment",
        "",
        "- Dataset: CASE-V1 frozen development Fold 1",
        "- Validation subjects: 1–5",
        "- Validation windows: 7,140",
        "- Control: H1, original four-term MSE objective",
        "- Experimental: H1+Delta, adjacent-step loss, lambda=10",
        "- Same architecture and oracle-lagged VA history policy",
        "- Positive MSE difference means Delta is worse",
        "- Development validation only; no final-test claim",
        "",
        "## Overall metrics",
        "",
        "| Metric | H1 MSE-only | H1+Delta | Difference |",
        "|---|---:|---:|---:|",
    ]

    rows = []

    def record(name, a, b):
        a, b = float(a), float(b)
        rows.append({
            "metric": name,
            "h1": a,
            "delta": b,
            "difference": b - a,
        })
        lines.append(
            f"| {name} | {a:.6f} | {b:.6f} | {b-a:+.6f} |"
        )

    record(
        "Combined four-term MSE",
        base["overall"]["combined_model_mse"],
        delta["overall"]["combined_model_mse"],
    )

    for task in ("recognition", "forecast"):
        for label in ("valence", "arousal"):
            for metric in ("mse", "ccc", "mae"):
                record(
                    f"{task}/{label}/{metric}",
                    base["overall"][task][label]["model"][metric],
                    delta["overall"][task][label]["model"][metric],
                )

    for label in ("valence", "arousal"):
        for metric in ("ccc", "prediction_to_truth_std_ratio"):
            record(
                f"within_horizon_change/{label}/{metric}",
                base["overall"]["delta"][label][metric],
                delta["overall"]["delta"][label][metric],
            )
        record(
            f"forecast_minus_oracle/{label}/mse",
            base["overall"]["forecast"][label][
                "model_minus_oracle_mse"
            ],
            delta["overall"]["forecast"][label][
                "model_minus_oracle_mse"
            ],
        )
        record(
            f"forecast_minus_recognition_hold/{label}/mse",
            base["overall"]["forecast"][label][
                "model_minus_recognition_hold_mse"
            ],
            delta["overall"]["forecast"][label][
                "model_minus_recognition_hold_mse"
            ],
        )

    lines.extend([
        "",
        "## Participant and horizon diagnostics",
        "",
    ])

    for label in ("valence", "arousal"):
        wins = 0
        for sid in ("1", "2", "3", "4", "5"):
            original = base["per_subject"][sid]["forecast"][
                label
            ]["model"]["mse"]
            experimental = delta["per_subject"][sid]["forecast"][
                label
            ]["model"]["mse"]
            wins += int(experimental < original)

        horizon_wins = 0
        for a, b in zip(
            base["overall"]["horizon"],
            delta["overall"]["horizon"],
        ):
            assert a["step"] == b["step"]
            horizon_wins += int(
                b[label]["model"]["mse"]
                < a[label]["model"]["mse"]
            )

        lines.extend([
            f"- {label}: Delta improves forecast MSE for "
            f"{wins}/5 subjects",
            f"- {label}: Delta improves forecast MSE for "
            f"{horizon_wins}/20 horizons",
        ])

    lines.extend([
        "",
        "## Scientific interpretation",
        "",
        "- Evaluate changes in forecasting CCC and delta CCC separately.",
        "- Improved delta variability alone is not evidence of useful forecasting.",
        "- Oracle-label history is unavailable in prediction-only deployment.",
        "- Overlapping windows are not independent evaluation samples.",
        "- This single development fold is insufficient for generalization claims.",
        "- Select no new final architecture based on this experiment alone.",
        "",
        "## Source artifacts",
        "",
        f"- Control: `{h0_file}`",
        f"- Delta experiment: `{h1_file}`",
        f"- Control checkpoint SHA256: `{base['checkpoint_sha256']}`",
        f"- Delta checkpoint SHA256: `{delta['checkpoint_sha256']}`",
        "",
    ])

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    folder = OUTPUT_ROOT / stamp
    folder.mkdir(parents=True, exist_ok=False)

    (folder / "case_b2_delta_comparison_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    (folder / "comparison.json").write_text(
        json.dumps({
            "control_evaluation": str(h0_file),
            "delta_evaluation": str(h1_file),
            "fold": 1,
            "metric_comparison": rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print("COMPARISON PASS")
    print("Report:", folder / "case_b2_delta_comparison_report.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
