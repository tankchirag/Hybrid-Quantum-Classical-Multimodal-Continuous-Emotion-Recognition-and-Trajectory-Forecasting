"""
tools/inspect_omg_true_trajectories.py

Purpose
-------
Inspect true temporal trajectories in OMG.

Trajectory unit:
    YouTube source video (link)

Questions
---------
1. How many utterances exist per source video?

2. How long are trajectories?

3. Are trajectories continuous?

4. How many gaps exist?

5. How many overlaps exist?

Outputs
-------
reports/omg_true_trajectory_report.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================================
# PATHS
# ==========================================================

DATASET_ROOT = Path(
    r"D:\Datasets\OMG"
)

TRAIN_CSV = DATASET_ROOT / "omg_TrainVideos.csv"

VALID_CSV = DATASET_ROOT / "omg_ValidationVideos.csv"

REPORT_PATH = Path(
    "reports/omg_true_trajectory_report.json"
)


# ==========================================================
# LOAD
# ==========================================================

def load_data():

    train_df = pd.read_csv(TRAIN_CSV)

    valid_df = pd.read_csv(VALID_CSV)

    return pd.concat(
        [train_df, valid_df],
        ignore_index=True,
    )


# ==========================================================
# ANALYZE SINGLE TRAJECTORY
# ==========================================================

def analyze_trajectory(video_df):

    video_df = (
        video_df
        .sort_values("start")
        .reset_index(drop=True)
    )

    gaps = []
    overlaps = []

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

            gaps.append(delta)

        elif delta < 0:

            overlaps.append(
                abs(delta)
            )

    trajectory_duration = (
        float(
            video_df["end"].max()
        )
        -
        float(
            video_df["start"].min()
        )
    )

    return {

        "utterances":
            len(video_df),

        "duration":
            trajectory_duration,

        "gaps":
            len(gaps),

        "overlaps":
            len(overlaps),

        "max_gap":
            max(gaps)
            if gaps else 0.0,

        "mean_gap":
            float(
                np.mean(gaps)
            )
            if gaps else 0.0,

        "max_overlap":
            max(overlaps)
            if overlaps else 0.0,

        "mean_overlap":
            float(
                np.mean(overlaps)
            )
            if overlaps else 0.0
    }


# ==========================================================
# DATASET LEVEL
# ==========================================================

def analyze_dataset(df):

    reports = []

    grouped = df.groupby(
        "link"
    )

    for link, group in grouped:

        result = analyze_trajectory(
            group
        )

        result["link"] = link

        reports.append(
            result
        )

    utterances = [
        r["utterances"]
        for r in reports
    ]

    durations = [
        r["duration"]
        for r in reports
    ]

    summary = {

        "source_videos":
            len(reports),

        "total_utterances":
            len(df),

        "mean_utterances_per_video":
            round(
                float(
                    np.mean(
                        utterances
                    )
                ),
                2
            ),

        "median_utterances_per_video":
            round(
                float(
                    np.median(
                        utterances
                    )
                ),
                2
            ),

        "max_utterances_per_video":
            int(
                np.max(
                    utterances
                )
            ),

        "mean_duration_seconds":
            round(
                float(
                    np.mean(
                        durations
                    )
                ),
                2
            ),

        "max_duration_seconds":
            round(
                float(
                    np.max(
                        durations
                    )
                ),
                2
            ),

        "videos_with_gaps":
            sum(
                r["gaps"] > 0
                for r in reports
            ),

        "videos_with_overlaps":
            sum(
                r["overlaps"] > 0
                for r in reports
            ),

        "sample_videos":
            reports[:10]
    }

    return summary


# ==========================================================
# MAIN
# ==========================================================

def main():

    df = load_data()

    summary = analyze_dataset(
        df
    )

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
            summary,
            fp,
            indent=4
        )

    print()
    print("=" * 70)
    print(
        "OMG TRUE TRAJECTORY AUDIT"
    )
    print("=" * 70)

    print()

    for k, v in summary.items():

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