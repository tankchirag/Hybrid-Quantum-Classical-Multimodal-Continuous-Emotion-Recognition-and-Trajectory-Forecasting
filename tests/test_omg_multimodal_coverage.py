"""Synthetic, fail-closed regression tests for Phase 2B-6 coverage evidence."""
import csv
import tempfile
import unittest
from pathlib import Path

from datasets.audit.omg_source_media_feasibility import audit_multimodal_coverage


def write(path, records):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class MultimodalCoverageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.canonical = self.root/'canonical.csv'
        self.enriched = self.root/'enriched.csv'
        self.media = self.root/'media.csv'
        base = [
            dict(sample_id='t1', partition='train', source_id='shared', sequence_id='s1', utterance_id='1'),
            dict(sample_id='v1', partition='validation', source_id='shared', sequence_id='s2', utterance_id='1'),
            dict(sample_id='t2', partition='train', source_id='other', sequence_id='s3', utterance_id='1'),
            dict(sample_id='v2', partition='validation', source_id='v_only', sequence_id='s4', utterance_id='1'),
        ]
        write(self.canonical, base)
        self.text = [{**r, 'transcript': 'hello' if r['sample_id']!='v2' else '',
                      'transcript_status': 'present' if r['sample_id']!='v2' else 'empty'} for r in base]
        write(self.enriched, self.text)
        self.records = [{**r, 'media_eligible_basic': 'true', 'temporal_alignment_verified': 'false'} for r in base]
        write(self.media, self.records)

    def test_source_disjoint_and_sample_report(self):
        result = audit_multimodal_coverage(self.canonical, self.enriched, self.media,
                                          self.root, policies=['validation_priority','train_priority'])
        vp = result['policies']['validation_priority']
        self.assertEqual(vp['counts']['basic_three_modality_candidates'], 2)
        self.assertEqual(vp['by_partition']['train']['basic_candidate_sources'], 1)
        self.assertEqual(vp['by_partition']['validation']['basic_candidate_sources'], 1)
        tp = result['policies']['train_priority']
        self.assertEqual(tp['counts']['basic_three_modality_candidates'], 2)
        with (self.root/'omg_multimodal_availability_by_sample.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(result['inputs']['canonical']['sha256']), 64)

    def test_wrong_identity_fails_closed(self):
        self.text[0]['source_id'] = 'another'
        write(self.enriched, self.text)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            audit_multimodal_coverage(self.canonical, self.enriched, self.media, self.root,
                                      policies=['validation_priority'])

    def test_duplicate_ids_fails_closed(self):
        self.text[1]['sample_id'] = 't1'
        write(self.enriched, self.text)
        with self.assertRaisesRegex(ValueError, 'duplicate sample_id'):
            audit_multimodal_coverage(self.canonical, self.enriched, self.media, self.root,
                                      policies=['validation_priority'])

    def test_inconsistent_status_fails_closed(self):
        self.text[0]['transcript_status']='empty'
        write(self.enriched,self.text)
        with self.assertRaisesRegex(ValueError, 'inconsistent transcript'):
            audit_multimodal_coverage(self.canonical, self.enriched, self.media, self.root,
                                      policies=['validation_priority'])

    def test_invalid_media_flag_fails_closed(self):
        self.records[0]['media_eligible_basic'] = 'unknown'
        write(self.media, self.records)
        with self.assertRaisesRegex(ValueError, 'invalid media flag'):
            audit_multimodal_coverage(self.canonical, self.enriched, self.media, self.root,
                                      policies=['validation_priority'])


if __name__ == '__main__':
    unittest.main()
