"""Pure deterministic tests for CASE-V2 read-only preprocessing audit helpers."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.diagnostics.audit_case_v2_preprocessing import sample_indices, stats, inspect_file, CHANNELS


class CaseV2AuditTests(unittest.TestCase):
    def test_frame_sampling_bounds(self):
        np.testing.assert_array_equal(sample_indices(5, 3), [0, 2, 4])
        np.testing.assert_array_equal(sample_indices(3, 10), [0, 1, 2])

    def test_channel_stats(self):
        got = stats(np.array([1., 2., 3.]))
        self.assertAlmostEqual(got['mean'], 2.)
        self.assertEqual(got['n'], 3)
        self.assertAlmostEqual(got['std'], np.sqrt(2 / 3))
        with self.assertRaises(ValueError):
            stats([np.nan])

    def test_synthetic_alignment_and_sealed_exclusion(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'processed_v2/sequences').mkdir(parents=True)
            (root/'processed_v2/reports').mkdir(parents=True)
            (root/'processed/samples').mkdir(parents=True)
            stem='sub_01_vid_01'
            x=np.zeros((120, 8, 500), dtype=np.float32)
            t=np.arange(120, dtype=np.int64)*500+1000
            np.savez(root/'processed_v2/sequences'/f'{stem}.npz', physiology=x,
                     timestamps_ms=t, channel_names=np.array(CHANNELS),
                     v1_frame_index_offset=np.int32(1))
            h=np.zeros((2,120,2), dtype=np.float32)
            y=np.zeros((2,20,2), dtype=np.float32)
            np.savez(root/'processed/samples'/f'{stem}.npz', label_history=h,y=y)
            (root/'processed_v2/reports'/f'{stem}.json').write_text(json.dumps({
                'status':'PASS','subject_id':1,'video_id':1,
                'target_equivalence':True,'v1_waveform_endpoint_equivalence':True}))
            a, targets, meta = inspect_file(root, 1, 1, 8)
            self.assertEqual(a.shape, (8,8,500))
            self.assertEqual(targets.shape, (1,2))
            self.assertEqual(meta['frames'], 120)


if __name__ == '__main__':
    unittest.main()
