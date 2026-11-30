"""Synthetic tests; no downloaded videos needed."""
import csv
import tempfile
import unittest
from pathlib import Path

from datasets.preprocessing.omg.media_eligibility import build_eligibility


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.canonical = self.root / "canonical.csv"
        self.verification = self.root / "verification.csv"
        self.reports = self.root / "reports"

    @staticmethod
    def write(path, fields, rows):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def build(self, canonical=None, verification=None):
        canonical = canonical if canonical is not None else [
            dict(source_id="large", sequence_id="s1", partition="train", start_time="10", end_time="20", utterance_id="u1"),
            dict(source_id="large", sequence_id="s1", partition="train", start_time="100", end_time="110", utterance_id="u2"),
            dict(source_id="missing", sequence_id="s2", partition="validation", start_time="1", end_time="2", utterance_id="u3"),
        ]
        verification = verification if verification is not None else [
            dict(source_id="large", status="annotation_out_of_duration", media_path="D:/large.mkv", duration_seconds="105", has_video="True", has_audio="True", decode_first_seconds="True"),
            dict(source_id="missing", status="missing", media_path="", duration_seconds="", has_video="", has_audio="", decode_first_seconds=""),
        ]
        self.write(self.canonical, list(canonical[0]), canonical)
        self.write(self.verification, list(verification[0]), verification)
        summary = build_eligibility(self.canonical, self.verification, self.reports)
        with (self.reports / "omg_utterance_media_eligibility.csv").open(encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
        return summary, rows

    def test_partial_source_recovery_and_missing(self):
        summary, rows = self.build()
        self.assertEqual(summary["canonical_utterance_count"], 3)
        self.assertEqual(summary["eligible_basic_utterance_count"], 1)
        self.assertEqual(summary["reason_counts"], {"annotation_out_of_duration": 1, "eligible_basic": 1, "missing_media": 1})
        self.assertEqual([r["media_eligible_basic"] for r in rows], ["true", "false", "false"])
        self.assertEqual(rows[0]["temporal_alignment_verified"], "false")
        self.assertEqual(rows[1]["utterance_id"], "u2")

    def test_missing_source_in_verification_fails_closed(self):
        canonical = [dict(source_id="absent", sequence_id="s", partition="train", start_time="1", end_time="2")]
        verification = [dict(source_id="other", status="missing", media_path="", duration_seconds="", has_video="", has_audio="", decode_first_seconds="")]
        with self.assertRaisesRegex(ValueError, "missing from verification"):
            self.build(canonical, verification)

    def test_invalid_interval_fails(self):
        canonical = [dict(source_id="large", sequence_id="s", partition="train", start_time="5", end_time="5")]
        verification = [dict(source_id="large", status="basic_verified", media_path="D:/large.mkv", duration_seconds="20", has_video="True", has_audio="True", decode_first_seconds="True")]
        with self.assertRaisesRegex(ValueError, "Invalid annotation interval"):
            self.build(canonical, verification)

    def test_full_source_verified(self):
        canonical = [dict(source_id="large", sequence_id="s", partition="validation", start_time="0", end_time="10")]
        verification = [dict(source_id="large", status="basic_verified", media_path="D:/large.mkv", duration_seconds="10", has_video="True", has_audio="True", decode_first_seconds="True")]
        summary, rows = self.build(canonical, verification)
        self.assertEqual(summary["eligible_basic_utterance_count"], 1)
        self.assertEqual(rows[0]["media_eligible_basic"], "true")


if __name__ == "__main__":
    unittest.main()
