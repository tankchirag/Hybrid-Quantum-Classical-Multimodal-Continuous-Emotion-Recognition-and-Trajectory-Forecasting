"""
tools/summarize_omg_unique_videos.py

Purpose
-------
Convert utterance-level video availability
results into unique YouTube video statistics.

Input
-----
reports/omg_video_availability.csv

Output
------
reports/omg_unique_video_summary.json

Questions Answered
------------------

How many unique YouTube videos exist?

How many are available?

How many are unavailable?

What is the true recovery percentage?
"""

from __future__ import annotations

import json

from pathlib import Path

import pandas as pd


# ==========================================================
# Paths
# ==========================================================

INPUT_CSV = Path(
    "reports/omg_video_availability.csv"
)

OUTPUT_JSON = Path(
    "reports/omg_unique_video_summary.json"
)

OUTPUT_CSV = Path(
    "reports/omg_unique_videos.csv"
)


# ==========================================================
# Core Logic
# ==========================================================

def summarize() -> dict:

    df = pd.read_csv(
        INPUT_CSV
    )

    total_entries = len(df)

    unique_df = (
        df.sort_values(
            "url"
        )
        .drop_duplicates(
            subset="url"
        )
        .reset_index(
            drop=True
        )
    )

    unique_videos = len(
        unique_df
    )

    counts = (
        unique_df["status"]
        .value_counts()
        .to_dict()
    )

    available = counts.get(
        "available",
        0,
    )

    private = counts.get(
        "private",
        0,
    )

    unavailable = counts.get(
        "unavailable",
        0,
    )

    age_restricted = counts.get(
        "age_restricted",
        0,
    )

    unknown = counts.get(
        "unknown",
        0,
    )

    recovery_rate = (
        100.0
        * available
        / unique_videos
        if unique_videos > 0
        else 0.0
    )

    access_rate = (
        100.0
        * (
            available
            + age_restricted
        )
        / unique_videos
        if unique_videos > 0
        else 0.0
    )

    summary = {

        "utterance_entries":
            total_entries,

        "unique_youtube_videos":
            unique_videos,

        "available":
            available,

        "private":
            private,

        "unavailable":
            unavailable,

        "age_restricted":
            age_restricted,

        "unknown":
            unknown,

        "recovery_rate_percent":
            round(
                recovery_rate,
                2,
            ),

        "potential_access_percent":
            round(
                access_rate,
                2,
            ),
    }

    unique_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    return summary


# ==========================================================
# Main
# ==========================================================

def main():

    summary = summarize()

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as fp:

        json.dump(
            summary,
            fp,
            indent=4,
        )

    print()
    print("=" * 70)
    print(
        "OMG UNIQUE VIDEO SUMMARY"
    )
    print("=" * 70)

    print()

    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )

    print()

    print(
        f"CSV  : {OUTPUT_CSV}"
    )

    print(
        f"JSON : {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()