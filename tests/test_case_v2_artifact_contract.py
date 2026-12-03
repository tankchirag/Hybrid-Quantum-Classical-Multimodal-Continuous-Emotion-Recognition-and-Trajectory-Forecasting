"""Small, synthetic-only tests. No real CASE participant data required."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.case_v2.inspect import audit_one, subjects_arg
from tools.case_v2.manifests import manifest_rows, write_csv_text


class CaseV2ArtifactTests(unittest.TestCase):
    def test_reject_sealed_subjects(self):
        with self.assertRaises(Exception):
            subjects_arg('26-30')
        self.assertEqual(subjects_arg('1-25'), list(range(1, 26)))

    def test_start_index_mapping(self):
        report = [{'subject_id': 6, 'video_id': 1, 'eligible_windows': 3,
                   'sequence_path': 'seq.npz', 'v1_target_path': 'v1.npz'},
                  {'subject_id': 1, 'video_id': 1, 'eligible_windows': 2,
                   'sequence_path': 'seq1.npz', 'v1_target_path': 'v11.npz'}]
        training = list(manifest_rows(report, 'train'))
        valid = list(manifest_rows(report, 'validation'))
        self.assertEqual([x['v1_window_start'] for x in training], [1, 2, 3])
        self.assertEqual([x['frame_start'] for x in training], [0, 1, 2])
        self.assertEqual([x['v1_window_start'] for x in valid], [1, 2])
        self.assertIn('frame_start', write_csv_text(training))

    def test_audit_small_synthetic_sequence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for path in ('processed/samples', 'processed_v2/sequences', 'processed_v2/reports'):
                (root / path).mkdir(parents=True)
            stem = 'sub_01_vid_01'
            # Three V1 windows => 2 eligible starts; N = 120 + 2 - 1 = 121 physical frames.
            np.savez(root / 'processed/samples' / f'{stem}.npz',
                     X=np.zeros((3, 120, 8), np.float32),
                     label_history=np.zeros((3, 120, 2), np.float32),
                     y=np.zeros((3, 20, 2), np.float32))
            np.savez(root / 'processed_v2/sequences' / f'{stem}.npz',
                     physiology=np.zeros((121, 8, 500), np.float32),
                     timestamps_ms=np.arange(121, dtype=np.int64)*500+500,
                     v1_frame_index_offset=np.int32(1), subject_id=np.int32(1),
                     video_id=np.int32(1), channel_names=np.array([
                         'ecg','bvp','gsr','rsp','skt','emg_zygo','emg_coru','emg_trap']))
            (root/'processed_v2/reports'/f'{stem}.json').write_text(json.dumps({
                'status':'PASS', 'target_equivalence':True,
                'subject_id':1, 'video_id':1,
                'physiology_shape':[121,8,500], 'eligible_window_count':2
            }))
            out = audit_one(root, 1, 1)
            self.assertEqual(out['eligible_windows'], 2)
            with self.assertRaises(ValueError):
                audit_one(root, 26, 1)


if __name__ == '__main__':
    unittest.main()
