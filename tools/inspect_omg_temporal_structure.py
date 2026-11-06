"""
tools/inspect_omg_temporal_structure.py

Purpose
-------
Audit temporal continuity of OMG utterances.

Questions answered
------------------

1. Are utterances ordered correctly?

2. Are there temporal gaps?

3. Are there overlaps?

4. Can emotional trajectories be reconstructed?

Outputs
-------

reports/omg_temporal_structure.json
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================================
# Paths
# ==========================================================

DATASET_ROOT = Path(
    r"D:\Datasets\OMG"
)

TRAIN_CSV = (
    DATASET_ROOT /
    "omg_TrainVideos.csv"
)

VALID_CSV = (
    DATASET_ROOT /
    "omg_ValidationVideos.csv"
)

REPORT_PATH = Path(
    "reports/omg_temporal_structure.json"
)


# ==========================================================
# Load Metadata
# ==========================================================

def load_data() -> pd.DataFrame:

    train_df = pd.read_csv(
        TRAIN_CSV
    )

    valid_df = pd.read_csv(
        VALID_CSV
    )

    df = pd.concat(
        [train_df, valid_df],
        ignore_index=True
    )

    return df


# ==========================================================
# Gap Analysis
# ==========================================================

def analyze_video(
    video_df: pd.DataFrame
) -> dict:

    video_df = video_df.sort_values(
        "start"
    ).reset_index(drop=True)

    overlaps = 0
    gaps = 0

    gap_lengths = []
    overlap_lengths = []

    for i in range(
        len(video_df) - 1
    ):

        current_end = float(
            video_df.iloc[i]["end"]
        )

        next_start = float(
            video_df.iloc[i + 1]["start"]
        )

        delta = (
            next_start
            - current_end
        )

        if delta > 0:

            gaps += 1

            gap_lengths.append(
                delta
            )

        elif delta < 0:

            overlaps += 1

            overlap_lengths.append(
                abs(delta)
            )

    return {

        "utterances":
            len(video_df),

        "gaps":
            gaps,

        "overlaps":
            overlaps,

        "max_gap":
            max(gap_lengths)
            if gap_lengths
            else 0.0,

        "mean_gap":
            float(
                np.mean(
                    gap_lengths
                )
            )
            if gap_lengths
            else 0.0,

        "max_overlap":
            max(overlap_lengths)
            if overlap_lengths
            else 0.0,

        "mean_overlap":
            float(
                np.mean(
                    overlap_lengths
                )
            )
            if overlap_lengths
            else 0.0,
    }


# ==========================================================
# Dataset Analysis
# ==========================================================

def analyze_dataset():

    df = load_data()

    analyses = []

    total_gaps = 0
    total_overlaps = 0

    video_groups = df.groupby(
        "video"
    )

    for video_id, video_df in video_groups:

        report = analyze_video(
            video_df
        )

        report["video"] = (
            video_id
        )

        analyses.append(
            report
        )

        total_gaps += (
            report["gaps"]
        )

        total_overlaps += (
            report["overlaps"]
        )

    return {

        "videos":
            len(analyses),

        "total_gaps":
            total_gaps,

        "total_overlaps":
            total_overlaps,

        "videos_with_gaps":
            sum(
                x["gaps"] > 0
                for x in analyses
            ),

        "videos_with_overlaps":
            sum(
                x["overlaps"] > 0
                for x in analyses
            ),

        "sample_videos":
            analyses[:10],
    }


# ==========================================================
# Main
# ==========================================================

def main():

    result = analyze_dataset()

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as fp:

        json.dump(
            result,
            fp,
            indent=4
        )

    print()
    print("=" * 70)
    print(
        "OMG TEMPORAL STRUCTURE AUDIT"
    )
    print("=" * 70)

    print()

    for k, v in result.items():

        if k == "sample_videos":
            continue

        print(
            f"{k}: {v}"
        )

    print()
    print(
        f"Saved: {REPORT_PATH}"
    )


if __name__ == "__main__":
    main()