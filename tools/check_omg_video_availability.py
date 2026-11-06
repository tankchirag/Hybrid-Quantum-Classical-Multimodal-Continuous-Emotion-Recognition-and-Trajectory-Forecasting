"""
tools/check_omg_video_availability.py

Purpose
-------
Audit YouTube availability of OMG videos
without downloading the videos.

Checks:

    available
    unavailable
    private
    age_restricted
    blocked
    unknown

Outputs
-------
reports/omg_video_availability.csv
reports/omg_video_availability_summary.json

Usage
-----
python tools/check_omg_video_availability.py
"""

from __future__ import annotations

import json
import subprocess

from pathlib import Path

import pandas as pd


# ==========================================================
# Dataset
# ==========================================================

DATASET_ROOT = Path(
    r"D:\Datasets\OMG"
)

TRAIN_CSV = (
    DATASET_ROOT
    / "omg_TrainVideos.csv"
)

VALIDATION_CSV = (
    DATASET_ROOT
    / "omg_ValidationVideos.csv"
)


# ==========================================================
# Reports
# ==========================================================

REPORTS_DIR = Path(
    "reports"
)

AVAILABILITY_CSV = (
    REPORTS_DIR
    / "omg_video_availability.csv"
)

SUMMARY_JSON = (
    REPORTS_DIR
    / "omg_video_availability_summary.json"
)


# ==========================================================
# Load Video List
# ==========================================================

def load_video_urls() -> pd.DataFrame:
    """
    Load unique video URLs.
    """

    train_df = pd.read_csv(
        TRAIN_CSV
    )

    val_df = pd.read_csv(
        VALIDATION_CSV
    )

    df = pd.concat(
        [train_df, val_df],
        ignore_index=True,
    )

    return (
        df[
            [
                "video",
                "link",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )


# ==========================================================
# Status Detection
# ==========================================================

def check_url_status(
    url: str,
) -> str:
    """
    Check video availability.

    Uses metadata extraction only.
    No downloads.
    """

    try:

        result = subprocess.run(
            [
                "yt-dlp",
                "--skip-download",
                "--dump-single-json",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode == 0:
            return "available"

        stderr = (
            result.stderr.lower()
        )

        if "private" in stderr:
            return "private"

        if "sign in to confirm your age" in stderr:
            return "age_restricted"

        if "unavailable" in stderr:
            return "unavailable"

        if "not available" in stderr:
            return "unavailable"

        if "copyright" in stderr:
            return "blocked"

        return "unknown"

    except subprocess.TimeoutExpired:

        return "timeout"

    except Exception:

        return "error"


# ==========================================================
# Main Audit
# ==========================================================

def main() -> None:

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_video_urls()

    results = []

    total = len(df)

    for idx, row in df.iterrows():

        video_id = row["video"]
        url = row["link"]

        print(
            f"[{idx+1}/{total}] "
            f"{video_id}"
        )

        status = check_url_status(
            url
        )

        results.append(
            {
                "video":
                    video_id,

                "url":
                    url,

                "status":
                    status,
            }
        )

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        AVAILABILITY_CSV,
        index=False,
    )

    summary = (
        results_df["status"]
        .value_counts()
        .to_dict()
    )

    with open(
        SUMMARY_JSON,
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
        "OMG VIDEO AVAILABILITY AUDIT"
    )
    print("=" * 70)

    print()

    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )

    print()

    print(
        f"CSV   : {AVAILABILITY_CSV}"
    )

    print(
        f"JSON  : {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()