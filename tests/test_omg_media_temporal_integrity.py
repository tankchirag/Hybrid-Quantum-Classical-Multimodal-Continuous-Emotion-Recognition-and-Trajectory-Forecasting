"""Synthetic, hermetic regression checks; no ffmpeg or user data needed."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.preprocessing.omg.media_temporal_integrity import audit_media_timing

FIELDS = ['sample_id','partition','source_id','sequence_id','start_time','end_time',
          'media_path','media_eligible_basic']


class MediaTemporalIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.video = self.root / 'source.mp4'
        self.video.write_bytes(b'fake')
        self.eligibility = self.root / 'eligibility.csv'
        self.rows = [dict(sample_id='a', partition='train', source_id='source',
                          sequence_id='seq', start_time='1', end_time='3',
                          media_path=str(self.video), media_eligible_basic='true'),
                     dict(sample_id='b', partition='train', source_id='source',
                          sequence_id='seq', start_time='4', end_time='6',
                          media_path=str(self.video), media_eligible_basic='true')]
        self.write_rows()

    def write_rows(self):
        with self.eligibility.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

    def run_audit(self, offset=0.1):
        info = dict(ok=True, reason='ok', duration_seconds=10,
                    video_start_seconds=0.0, audio_start_seconds=offset,
                    start_offset_seconds=offset)
        with patch('datasets.preprocessing.omg.media_temporal_integrity.inspect_streams', return_value=info), \
             patch('datasets.preprocessing.omg.media_temporal_integrity.decode_interval', return_value=True):
            return audit_media_timing(self.eligibility, self.root / 'reports',
                                      samples_per_source=2)

    def test_records_success_without_semantic_claim(self):
        result = self.run_audit()
        self.assertEqual(result['eligible_sources'], 1)
        self.assertEqual(result['sampled_decode_pass'], 2)
        self.assertEqual(result['content_alignment_verified_count'], 0)
        self.assertEqual(result['clock_status_counts'], {'stream_clock_metadata_consistent': 1})

    def test_clock_offset_diagnostic(self):
        result = self.run_audit(offset=1.0)
        self.assertEqual(result['clock_status_counts'], {'stream_clock_offset_exceeds_tolerance': 1})

    def test_duplicate_identity_rejected(self):
        self.rows[1]['sample_id'] = 'a'
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'duplicate sample_id'):
            audit_media_timing(self.eligibility, self.root / 'reports')

    def test_missing_media_kept_as_unresolved(self):
        self.video.unlink()
        result = audit_media_timing(self.eligibility, self.root / 'reports')
        self.assertEqual(result['clock_status_counts'], {'missing_local_file': 1})

    def test_invalid_flag_rejected(self):
        self.rows[0]['media_eligible_basic'] = 'yes'
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'Invalid media_eligible_basic'):
            audit_media_timing(self.eligibility, self.root / 'reports')


if __name__ == '__main__':
    unittest.main()
