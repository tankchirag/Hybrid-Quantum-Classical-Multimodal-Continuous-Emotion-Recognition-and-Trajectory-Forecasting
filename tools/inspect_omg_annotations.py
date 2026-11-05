"""
tools/inspect_omg_annotations.py

Purpose
-------
Understand the true structure of the OMG
DetailedAnnotation directory before
implementing preprocessing.

This tool DOES NOT assume:

    - number of annotators
    - directory semantics
    - context-window structure

It simply audits the hierarchy and
shows a representative example.

Expected Usage
--------------

python tools/inspect_omg_annotations.py
"""

from __future__ import annotations

from pathlib import Path
from pprint import pprint

import pandas as pd


# ==========================================================
# Dataset Root
# ==========================================================

DATASET_ROOT = Path(
    r"D:\Datasets\OMG"
)

ANNOTATION_ROOT = (
    DATASET_ROOT
    / "DetailedAnnotation"
)


# ==========================================================
# Split Analysis
# ==========================================================

def analyze_split(
    split_name: str,
) -> dict:
    """
    Analyze train / validation structure.

    Parameters
    ----------
    split_name:
        train or validation

    Returns
    -------
    dict
    """

    split_root = (
        ANNOTATION_ROOT / split_name
    )

    if not split_root.exists():
        return {
            "exists": False,
        }

    videos = 0
    outer_utterances = 0

    sample_video = None
    sample_outer_folder = None

    inner_folder_counts = []

    for video_dir in split_root.iterdir():

        if not video_dir.is_dir():
            continue

        videos += 1

        if sample_video is None:
            sample_video = video_dir.name

        for outer_dir in video_dir.iterdir():

            if not outer_dir.is_dir():
                continue

            outer_utterances += 1

            if sample_outer_folder is None:
                sample_outer_folder = (
                    outer_dir.name
                )

            inner_count = sum(
                1
                for child in outer_dir.iterdir()
                if child.is_dir()
            )

            inner_folder_counts.append(
                inner_count
            )

    average_inner = 0.0

    if inner_folder_counts:
        average_inner = (
            sum(inner_folder_counts)
            / len(inner_folder_counts)
        )

    return {

        "exists": True,

        "videos":
            videos,

        "outer_utterance_folders":
            outer_utterances,

        "sample_video":
            sample_video,

        "sample_outer_folder":
            sample_outer_folder,

        "avg_inner_context_folders":
            average_inner,
    }


# ==========================================================
# Single Example Chain
# ==========================================================

def inspect_single_chain() -> dict:
    """
    Inspect one example path.

    Returns
    -------
    dict
    """

    train_root = (
        ANNOTATION_ROOT
        / "train"
    )

    video_dir = next(
        x
        for x in train_root.iterdir()
        if x.is_dir()
    )

    outer_dir = next(
        x
        for x in video_dir.iterdir()
        if x.is_dir()
    )

    inner_dirs = [
        x
        for x in outer_dir.iterdir()
        if x.is_dir()
    ]

    first_inner = inner_dirs[0]

    txt_files = sorted(
        first_inner.glob("*.txt")
    )

    report = {

        "video":
            video_dir.name,

        "outer_folder":
            outer_dir.name,

        "inner_folder":
            first_inner.name,

        "annotation_files":
            [x.name for x in txt_files],
    }

    if txt_files:

        try:

            df = pd.read_csv(
                txt_files[0]
            )

            report[
                "sample_annotation"
            ] = (
                df.iloc[0]
                .to_dict()
            )

        except Exception as exc:

            report[
                "sample_annotation_error"
            ] = str(exc)

    return report


# ==========================================================
# Main
# ==========================================================

def main() -> None:

    report = {

        "train":
            analyze_split(
                "train"
            ),

        "validation":
            analyze_split(
                "validation"
            ),

        "sample_chain":
            inspect_single_chain(),
    }

    print()
    print("=" * 70)
    print("OMG STRUCTURE AUDIT")
    print("=" * 70)

    pprint(report)

    print()


if __name__ == "__main__":
    main()