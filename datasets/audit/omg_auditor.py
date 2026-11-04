from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import pandas as pd

from datasets.audit.dataset_auditor import DatasetAuditor


class OmgAuditor(DatasetAuditor):
    """
    OMG Dataset Auditor

    Phase 2 Audit Scope
    -------------------
    - dataset discovery
    - utterance statistics
    - label statistics
    - transcript coverage
    - annotation coverage

    Future Scope
    ------------
    - video availability
    - trajectory reconstruction audit
    - interpolation audit
    """

    def __init__(
        self,
        dataset_root: Path,
    ) -> None:

        super().__init__(dataset_root)

        self.train_csv = (
            self.dataset_root
            / "omg_TrainVideos.csv"
        )

        self.validation_csv = (
            self.dataset_root
            / "omg_ValidationVideos.csv"
        )

        self.train_transcripts = (
            self.dataset_root
            / "omg_TrainTranscripts.csv"
        )

        self.validation_transcripts = (
            self.dataset_root
            / "omg_ValidationTranscripts.csv"
        )

        self.annotation_root = (
            self.dataset_root
            / "DetailedAnnotation"
        )

    # --------------------------------------------------
    # Discovery
    # --------------------------------------------------

    def discover(self) -> Dict[str, Any]:

        train_df = pd.read_csv(
            self.train_csv
        )

        val_df = pd.read_csv(
            self.validation_csv
        )

        all_df = pd.concat(
            [train_df, val_df],
            ignore_index=True,
        )

        unique_videos = (
            all_df["video"]
            .nunique()
        )

        unique_utterances = (
            len(all_df)
        )

        return {
            "dataset_root":
                str(self.dataset_root),

            "train_utterances":
                int(len(train_df)),

            "validation_utterances":
                int(len(val_df)),

            "total_utterances":
                int(unique_utterances),

            "unique_videos":
                int(unique_videos),
        }

    # --------------------------------------------------
    # Duration Statistics
    # --------------------------------------------------

    def inspect_utterance_durations(
        self,
    ) -> Dict[str, Any]:

        train_df = pd.read_csv(
            self.train_csv
        )

        val_df = pd.read_csv(
            self.validation_csv
        )

        df = pd.concat(
            [train_df, val_df],
            ignore_index=True,
        )

        durations = (
            df["end"]
            - df["start"]
        )

        return {
            "mean_seconds":
                float(durations.mean()),

            "median_seconds":
                float(durations.median()),

            "min_seconds":
                float(durations.min()),

            "max_seconds":
                float(durations.max()),

            "std_seconds":
                float(durations.std()),
        }

    # --------------------------------------------------
    # Gold Label Statistics
    # --------------------------------------------------

    def inspect_label_statistics(
        self,
    ) -> Dict[str, Any]:

        train_df = pd.read_csv(
            self.train_csv
        )

        val_df = pd.read_csv(
            self.validation_csv
        )

        df = pd.concat(
            [train_df, val_df],
            ignore_index=True,
        )

        return {

            "valence": {
                "mean":
                    float(df["valence"].mean()),

                "std":
                    float(df["valence"].std()),

                "min":
                    float(df["valence"].min()),

                "max":
                    float(df["valence"].max()),
            },

            "arousal": {
                "mean":
                    float(df["arousal"].mean()),

                "std":
                    float(df["arousal"].std()),

                "min":
                    float(df["arousal"].min()),

                "max":
                    float(df["arousal"].max()),
            },
        }

    # --------------------------------------------------
    # Transcript Coverage
    # --------------------------------------------------

    def inspect_transcripts(
        self,
    ) -> Dict[str, Any]:

        train_df = pd.read_csv(
            self.train_transcripts
        )

        val_df = pd.read_csv(
            self.validation_transcripts
        )

        df = pd.concat(
            [train_df, val_df],
            ignore_index=True,
        )

        transcript_lengths = (
            df["transcript"]
            .fillna("")
            .astype(str)
            .str.split()
            .str.len()
        )

        return {

            "total_transcripts":
                int(len(df)),

            "empty_transcripts":
                int(
                    (transcript_lengths == 0)
                    .sum()
                ),

            "avg_words":
                float(
                    transcript_lengths.mean()
                ),

            "max_words":
                int(
                    transcript_lengths.max()
                ),
        }

    # --------------------------------------------------
    # Detailed Annotation Audit
    # --------------------------------------------------

    def inspect_annotations(
        self,
    ) -> Dict[str, Any]:

        annotation_files = list(
            self.annotation_root.rglob(
                "*.txt"
            )
        )

        return {
            "annotation_files":
                len(annotation_files)
        }

    # --------------------------------------------------
    # Reports
    # --------------------------------------------------

    def generate_reports(
        self,
        report: Dict[str, Any],
    ) -> None:

        self.export_json(
            report,
            Path(
                "reports/omg_statistics.json"
            ),
        )

    # --------------------------------------------------
    # Main Audit
    # --------------------------------------------------

    def audit(self) -> Dict[str, Any]:

        report = self.discover()

        report[
            "utterance_duration_statistics"
        ] = (
            self.inspect_utterance_durations()
        )

        report[
            "label_statistics"
        ] = (
            self.inspect_label_statistics()
        )

        report[
            "transcript_statistics"
        ] = (
            self.inspect_transcripts()
        )

        report[
            "annotation_statistics"
        ] = (
            self.inspect_annotations()
        )

        return report