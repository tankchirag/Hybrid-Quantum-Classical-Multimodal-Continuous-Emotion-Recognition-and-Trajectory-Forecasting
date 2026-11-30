"""Unit tests using mocked multimedia tools; no downloads required."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.preprocessing.omg.media_verification import annotation_ranges, verify

HEADERS = ["partition", "source_id", "source_url", "sequence_id", "utterance_id", "start_time", "end_time"]
SID = "-0SfjYsrUjE"


class MediaVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv_path = self.root / "canonical.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=HEADERS)
            writer.writeheader()
            writer.writerow(dict(zip(HEADERS, ["train", SID,
                                                   "https://www.youtube.com/watch?v=" + SID,
                                                   "seq1", "utterance_1.mp4", "1", "20"])))
        (self.root / (SID + ".mkv")).write_bytes(b"synthetic")

    def test_good_media(self):
        with patch("datasets.preprocessing.omg.media_verification.probe", return_value={
                "ok": True, "duration_seconds": 25.0, "has_video": True,
                "has_audio": True, "video_codec": "h264", "audio_codec": "opus"}), \
             patch("datasets.preprocessing.omg.media_verification.decode_sample", return_value=True):
            result = verify(self.csv_path, self.root, self.root / "reports")
        self.assertEqual(result["basic_verified_count"], 1)
        self.assertEqual(result["verified_utterance_count"], 1)

    def test_short_media(self):
        with patch("datasets.preprocessing.omg.media_verification.probe", return_value={
                "ok": True, "duration_seconds": 10.0, "has_video": True,
                "has_audio": True, "video_codec": "h264", "audio_codec": "opus"}), \
             patch("datasets.preprocessing.omg.media_verification.decode_sample", return_value=True):
            result = verify(self.csv_path, self.root, self.root / "reports")
        self.assertEqual(result["status_counts"], {"annotation_out_of_duration": 1})

    def test_invalid_interval(self):
        raw = self.csv_path.read_text(encoding="utf-8").replace(",1,20", ",20,1")
        self.csv_path.write_text(raw, encoding="utf-8")
        with self.assertRaises(ValueError):
            annotation_ranges(self.csv_path)


if __name__ == "__main__":
    unittest.main()
