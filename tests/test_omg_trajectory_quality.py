import csv
import tempfile
import unittest
from pathlib import Path

from datasets.audit.omg_trajectory_quality import audit


def write(path, cols, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


class QualityAuditTests(unittest.TestCase):
    def setup_files(self, root, times, frame_count, *, start_idx=0):
        raw = root / 'raw.csv'
        targets = root / 'targets.csv'
        write(raw, ['partition','sequence_id','source_id','sample_id','start_time','end_time'],
              [dict(partition='train', sequence_id='s', source_id='v', sample_id=str(i), start_time=t-0.1,end_time=t+0.1) for i,t in enumerate(times)])
        write(targets, ['partition','sequence_id','source_id','frame_index','time_seconds','valence','arousal','target_origin'],
              [dict(partition='train', sequence_id='s', source_id='v', frame_index=i, time_seconds=i*0.5,
                    valence=0, arousal=0.5, target_origin='retrospective_interpolation') for i in range(start_idx, start_idx + frame_count)])
        return raw,targets

    def test_strict_gap_rejects_long_span_without_dropping_sequence(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            raw, targets = self.setup_files(root, [0.1, 1.1, 9.1], 18, start_idx=1)
            result=audit(raw,targets,root,frequency_hz=2,gap_threshold_seconds=3,
                         candidates=[dict(name='trial',observation_steps=4,forecast_steps=2,stride_steps=1)])
            self.assertEqual(result['sequence_count'],1)
            self.assertGreater(result['candidate_counts']['trial']['complete_windows'],0)
            self.assertLess(result['candidate_counts']['trial']['strict_gap_windows'], result['candidate_counts']['trial']['complete_windows'])

    def test_no_extrapolation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            raw, targets=self.setup_files(root,[1,3],8) # starts at zero outside first anchor
            with self.assertRaises(ValueError):
                audit(raw,targets,root,frequency_hz=2,gap_threshold_seconds=3,
                      candidates=[dict(name='trial',observation_steps=2,forecast_steps=1,stride_steps=1)])

    def test_invalid_candidate_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            raw, targets=self.setup_files(root,[0.1,2.1],5)
            with self.assertRaises(ValueError):
                audit(raw,targets,root,frequency_hz=2,gap_threshold_seconds=3,
                      candidates=[dict(name='trial',observation_steps=0,forecast_steps=1,stride_steps=1)])


    def test_single_central_dataset_config(self):
        from tools.audit.audit_omg_trajectories import load_config
        frequency, gap, candidates = load_config(Path(__file__).resolve().parents[1] / "configs/datasets/omg.yaml")
        self.assertEqual(frequency, 2.0)
        self.assertEqual(gap, 10.0)
        self.assertEqual([x["name"] for x in candidates], [
            "short_40_10", "medium_60_20", "case_reference_120_20", "extended_120_40"])

if __name__ == '__main__':
    unittest.main()
