"""
tools/inspect_omg_video_hierarchy.py

Purpose
-------
Understand OMG hierarchy.

Questions
---------
1. What is a source video?

2. What is an utterance?

3. Which column should be used
   for trajectory reconstruction?

4. How many utterances belong
   to each source video?

Outputs
-------
reports/omg_video_hierarchy.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


# ==========================================================
# CONFIG
# ==========================================================

TRAIN_CSV = Path(
    r"D:\Datasets\OMG\omg_TrainVideos.csv"
)

VALID_CSV = Path(
    r"D:\Datasets\OMG\omg_ValidationVideos.csv"
)

OUTPUT_JSON = Path(
    "reports/omg_video_hierarchy.json"
)


# ==========================================================
# LOAD
# ==========================================================

def load_data():

    train_df = pd.read_csv(TRAIN_CSV)

    valid_df = pd.read_csv(VALID_CSV)

    df = pd.concat(
        [train_df, valid_df],
        ignore_index=True
    )

    return df


# ==========================================================
# INSPECT
# ==========================================================

def inspect(df):

    print()
    print("=" * 70)
    print("COLUMN INSPECTION")
    print("=" * 70)
    print()

    for col in df.columns:

        print(f"\n{col}")

        unique_count = (
            df[col]
            .nunique(dropna=False)
        )

        print(
            f"unique values: {unique_count}"
        )

        sample = (
            df[col]
            .dropna()
            .astype(str)
            .head(5)
            .tolist()
        )

        print(
            f"sample: {sample}"
        )


# ==========================================================
# FIND CANDIDATE HIERARCHIES
# ==========================================================

def hierarchy_report(df):

    report = {}

    for col in df.columns:

        nunique = (
            df[col]
            .nunique()
        )

        report[col] = {

            "unique":
                int(nunique),

            "sample":
                (
                    df[col]
                    .dropna()
                    .astype(str)
                    .head(5)
                    .tolist()
                )
        }

    return report


# ==========================================================
# MAIN
# ==========================================================

def main():

    df = load_data()

    inspect(df)

    report = hierarchy_report(df)

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as fp:

        json.dump(
            report,
            fp,
            indent=4
        )

    print()
    print("=" * 70)
    print("DATASET SHAPE")
    print("=" * 70)

    print(df.shape)

    print()
    print(
        f"Saved: {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()