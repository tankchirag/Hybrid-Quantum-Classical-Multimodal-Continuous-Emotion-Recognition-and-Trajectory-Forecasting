"""Smoke integration contracts; no CASE data or GPU required for unit tests."""
import tempfile
import unittest
import csv
from pathlib import Path

from tools.case_v2.b2_integration import check_manifest, move


class CaseV2B2IntegrationTests(unittest.TestCase):
    def test_move_nested(self):
        import torch
        obj = {'modalities': {'ecg': torch.zeros((1, 120, 500))}, 'metadata': [{'id': 1}]}
        x = move(obj, 'cpu')
        self.assertEqual(x['modalities']['ecg'].shape, (1, 120, 500))
        self.assertEqual(x['metadata'][0]['id'], 1)

    def test_manifest_sealed_subject_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'processed_v2' / 'manifests'; p.mkdir(parents=True)
            fields = ('subject_id', 'video_id', 'v1_window_start', 'frame_start')
            for split, sub in (('train', 26), ('validation', 1)):
                with (p / f'fold1_{split}.csv').open('w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
                    w.writerow(dict(subject_id=sub, video_id=1, v1_window_start=1, frame_start=0))
            with self.assertRaisesRegex(ValueError, 'Invalid Fold-1'):
                check_manifest(Path(tmp))

    def test_waveform_encoder_registered_pre_forward(self):
        import torch
        from models.encoders.waveform_frame_encoder import WaveformFrameEncoder
        model = WaveformFrameEncoder()
        ids = {id(p) for p in model.parameters()}
        z = model(torch.randn(1, 2, 500))
        self.assertEqual(tuple(z.shape), (1, 2, 128))
        self.assertEqual(ids, {id(p) for p in model.parameters()})


if __name__ == '__main__':
    unittest.main()
