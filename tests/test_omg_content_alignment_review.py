import csv
import tempfile
import unittest
from pathlib import Path

from datasets.preprocessing.omg.content_alignment_review import build_review_queue


def write(path, records):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        common = dict(sample_id='abc', source_id='src', partition='train', sequence_id='seq')
        self.sample = self.root / 'samples.csv'
        self.enriched = self.root / 'enriched.csv'
        self.eligible = self.root / 'eligible.csv'
        write(self.sample, [dict(common, annotation_start_seconds='1.0',
                                 annotation_end_seconds='2.0', decode_returned_success='true')])
        write(self.enriched, [dict(common, transcript='some words', transcript_status='present')])
        write(self.eligible, [dict(common, media_path='/media/file.mp4', media_eligible_basic='true')])

    def run_audit(self, decisions=None):
        return build_review_queue(self.sample, self.enriched, self.eligible, self.root,
                                  decisions_csv=decisions)

    def test_queue_never_auto_verifies(self):
        s = self.run_audit()
        self.assertEqual(s['sampled_intervals'], 1)
        self.assertEqual(s['reviewed_samples'], 0)
        self.assertEqual(s['unique_sources'], 1)
        self.assertEqual(s['available_transcripts'], 1)
        self.assertTrue((self.root / 'omg_content_alignment_review_queue.csv').exists())

    def test_does_not_overwrite_decisions_template(self):
        self.run_audit()
        path = self.root / 'omg_content_alignment_decisions_template.csv'
        path.write_text('reviewer modified this', encoding='utf-8')
        self.run_audit()
        self.assertEqual(path.read_text(encoding='utf-8'), 'reviewer modified this')

    def test_reviewed_match_requires_reviewer(self):
        self.run_audit()
        p = self.root / 'decision.csv'
        write(p, [{'sample_id':'abc', 'source_identity_review':'match',
                   'audio_transcript_review':'match', 'video_timing_review':'match',
                   'reviewer':'', 'review_date':'2026-12-02', 'notes':''}])
        with self.assertRaisesRegex(ValueError, 'Missing reviewer'):
            self.run_audit(p)

    def test_review_is_sample_only(self):
        p = self.root / 'decision.csv'
        write(p, [{'sample_id':'abc', 'source_identity_review':'match',
                   'audio_transcript_review':'match', 'video_timing_review':'match',
                   'reviewer':'R1', 'review_date':'2026-12-02', 'notes':''}])
        s = self.run_audit(p)
        self.assertEqual(s['reviewed_samples'], 1)
        self.assertEqual(s['human_verdict_counts']['match'], 1)
        self.assertNotIn('source_alignment_verified', s)

    def test_mismatched_join_fails_closed(self):
        write(self.enriched, [dict(sample_id='abc', source_id='wrong', partition='train',
                                   sequence_id='seq', transcript='some words', transcript_status='present')])
        with self.assertRaisesRegex(ValueError, 'Identity mismatch'):
            self.run_audit()

    def test_decision_identity_fails_closed(self):
        p = self.root / 'decision.csv'
        write(p, [{'sample_id':'other', 'source_identity_review':'match',
                   'audio_transcript_review':'match', 'video_timing_review':'match',
                   'reviewer':'R1', 'review_date':'2026-12-02', 'notes':''}])
        with self.assertRaisesRegex(ValueError, 'must match queue'):
            self.run_audit(p)


if __name__ == '__main__':
    unittest.main()
