"""Synthetic, deterministic tests. No CASE recordings needed."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
from models.encoders.waveform_frame_encoder import WaveformFrameEncoder


class CaseV2LoaderEncoderTest(unittest.TestCase):
    def test_synthetic_indexed_sample(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ('processed/samples', 'processed_v2/sequences', 'processed_v2/manifests'):
                (root / directory).mkdir(parents=True)
            stem = 'sub_06_vid_01.npz'
            x = np.arange(120 * 8 * 500, dtype=np.float32).reshape(120, 8, 500) * 1e-5
            np.savez(root/'processed_v2/sequences'/stem, physiology=x,
                     v1_frame_index_offset=np.int32(1),
                     channel_names=np.array(('ecg','bvp','gsr','rsp','skt','emg_zygo','emg_coru','emg_trap')))
            history = np.zeros((2, 120, 2), dtype=np.float32)
            history[1, -1] = [0.25, 0.75]
            y = np.zeros((2, 20, 2), dtype=np.float32)
            y[1, :, 0] = 0.6
            np.savez(root/'processed/samples'/stem, label_history=history, y=y)
            fields = ('split','subject_id','video_id','sequence_path','v1_target_path',
                      'v1_window_start','frame_start','observation_steps','forecast_steps')
            row = ('train','6','1',r'D:\\Datasets\\CASE\\processed_v2\\sequences\\'+stem,
                   r'D:\\Datasets\\CASE\\processed\\samples\\'+stem,'1','0','120','20')
            with (root/'processed_v2/manifests/fold1_train.csv').open('w', newline='') as f:
                writer = csv.writer(f); writer.writerow(fields); writer.writerow(row)
            ds = CaseV2IndexedDataset(root, 'train', cache_size=1)
            self.assertEqual(len(ds), 1)
            sample = ds[0]
            self.assertEqual(tuple(sample['modalities']['ecg'].shape), (120, 500))
            self.assertAlmostEqual(sample['recognition_targets']['continuous']['valence'].item(), 0.25)
            self.assertAlmostEqual(sample['forecast_targets']['continuous']['valence'][0].item(), 0.6)
            self.assertTrue(torch.allclose(sample['modalities']['ecg'], torch.from_numpy(x[:, 0, :])))

    def test_encoder_backward(self):
        encoder = WaveformFrameEncoder()
        result = encoder(torch.randn(2, 5, 500))
        self.assertEqual(tuple(result.shape), (2, 5, 128))
        result.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters()))


if __name__ == '__main__':
    unittest.main()
