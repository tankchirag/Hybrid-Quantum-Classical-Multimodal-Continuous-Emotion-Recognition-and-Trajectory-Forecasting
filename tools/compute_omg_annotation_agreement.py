"""
tools/compute_omg_annotation_agreement.py

Purpose
-------
Audit inter-annotator agreement in the OMG dataset.

For each utterance:

    0.txt
    1.txt
    2.txt
    3.txt
    4.txt

compute:

    mean_valence
    std_valence

    mean_arousal
    std_arousal

Generate:

    reports/omg_annotation_agreement.json

This is part of:

    Phase 2A
    DetailedAnnotation Audit

No preprocessing.
No feature extraction.
No model training.
"""

from __future__ import annotations

import json

from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd


# ==========================================================
# Dataset Paths
# ==========================================================

DATASET_ROOT = Path(
    r"D:\Datasets\OMG"
)

ANNOTATION_ROOT = (
    DATASET_ROOT
    / "DetailedAnnotation"
)

REPORT_PATH = Path(
    "reports/omg_annotation_agreement.json"
)


# ==========================================================
# Utilities
# ==========================================================

def read_annotation_file(
    file_path: Path,
) -> dict | None:
    """
    Read a single annotator file.

    Returns
    -------
    dict or None
    """

    try:

        df = pd.read_csv(
            file_path
        )

        return {

            "arousal":
                float(
                    df.iloc[0]["arousal"]
                ),

            "valence":
                float(
                    df.iloc[0]["valence"]
                ),

            "emotion":
                str(
                    df.iloc[0]["emotion"]
                ),
        }

    except Exception:

        return None


# ==========================================================
# Agreement Computation
# ==========================================================

def compute_agreement() -> dict:
    """
    Compute agreement statistics
    over all utterances.
    """

    utterance_reports = []

    valence_std_global = []
    arousal_std_global = []

    processed = 0

    for video_dir in (
        ANNOTATION_ROOT
        / "train"
    ).iterdir():

        if not video_dir.is_dir():
            continue

        for outer_dir in video_dir.iterdir():

            if not outer_dir.is_dir():
                continue

            # use only matching inner folder

            inner_dir = (
                outer_dir
                / outer_dir.name
            )

            if not inner_dir.exists():
                continue

            annotation_files = sorted(
                inner_dir.glob("*.txt")
            )

            if len(annotation_files) < 2:
                continue

            valence_values = []
            arousal_values = []

            for txt_file in annotation_files:

                result = (
                    read_annotation_file(
                        txt_file
                    )
                )

                if result is None:
                    continue

                valence_values.append(
                    result["valence"]
                )

                arousal_values.append(
                    result["arousal"]
                )

            if len(valence_values) < 2:
                continue

            valence_std = float(
                np.std(
                    valence_values
                )
            )

            arousal_std = float(
                np.std(
                    arousal_values
                )
            )

            valence_std_global.append(
                valence_std
            )

            arousal_std_global.append(
                arousal_std
            )

            utterance_reports.append(
                {
                    "video":
                        video_dir.name,

                    "utterance":
                        outer_dir.name,

                    "annotators":
                        len(
                            annotation_files
                        ),

                    "valence_mean":
                        float(
                            np.mean(
                                valence_values
                            )
                        ),

                    "valence_std":
                        valence_std,

                    "arousal_mean":
                        float(
                            np.mean(
                                arousal_values
                            )
                        ),

                    "arousal_std":
                        arousal_std,
                }
            )

            processed += 1

    return {

        "utterances_processed":
            processed,

        "mean_valence_std":
            float(
                mean(
                    valence_std_global
                )
            ),

        "mean_arousal_std":
            float(
                mean(
                    arousal_std_global
                )
            ),

        "max_valence_std":
            float(
                max(
                    valence_std_global
                )
            ),

        "max_arousal_std":
            float(
                max(
                    arousal_std_global
                )
            ),

        "min_valence_std":
            float(
                min(
                    valence_std_global
                )
            ),

        "min_arousal_std":
            float(
                min(
                    arousal_std_global
                )
            ),

        "example_utterances":
            utterance_reports[:10],
    }


# ==========================================================
# Main
# ==========================================================

def main() -> None:

    report = compute_agreement()

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as fp:

        json.dump(
            report,
            fp,
            indent=4,
        )

    print()
    print("=" * 70)
    print(
        "OMG ANNOTATION AGREEMENT AUDIT"
    )
    print("=" * 70)

    print()

    for key, value in report.items():

        if key == "example_utterances":
            continue

        print(
            f"{key}: {value}"
        )

    print()
    print(
        f"Report saved to:\n{REPORT_PATH}"
    )


if __name__ == "__main__":
    main()