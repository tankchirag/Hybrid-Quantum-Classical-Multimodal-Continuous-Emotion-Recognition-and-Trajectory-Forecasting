import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.preprocessing.omg.trajectory_reconstruction import reconstruct


FIELDS = ["partition", "source_id", "sequence_id", "sample_id", "start_time", "end_time", "valence", "arousal"]


def r(part, seq, idx, mid, v, a):
    return dict(partition=part, source_id=seq, sequence_id=seq, sample_id=f"{part}-{seq}-{idx}",
                start_time=str(mid - .1), end_time=str(mid + .1), valence=str(v), arousal=str(a))


class PchipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "canonical.csv"

    def run_rows(self, rows):
        with self.source.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        summary = reconstruct(self.source, self.root / "reports")
        with (self.root / "reports/omg_pchip_2hz_targets.csv").open(newline="", encoding="utf-8") as f:
            targets = list(csv.DictReader(f))
        return summary, targets

    def test_pchip_midpoint_anchors_and_monotonic_bounds(self):
        summary, targets = self.run_rows([r("train", "a", 1, 1, -.7, .1), r("train", "a", 2, 2, -.1, .5), r("train", "a", 3, 3, .8, .9)])
        self.assertEqual(summary["method_counts"], {"pchip": 1})
        self.assertEqual([float(x["time_seconds"]) for x in targets], [1, 1.5, 2, 2.5, 3])
        self.assertTrue(np.allclose([float(x["valence"]) for x in targets][::2], [-.7, -.1, .8]))
        self.assertTrue(all(-1 <= float(x["valence"]) <= 1 and 0 <= float(x["arousal"]) <= 1 for x in targets))

    def test_no_extrapolation_and_singleton_skip(self):
        summary, targets = self.run_rows([r("train", "a", 1, 1.1, 0, .2), r("train", "a", 2, 2.1, .4, .4), r("train", "b", 1, 10, .6, .8)])
        self.assertEqual([float(x["time_seconds"]) for x in targets], [1.5, 2])
        self.assertEqual(summary["method_counts"]["single_anchor_skipped"], 1)

    def test_no_cross_partition_or_sequence_interpolation(self):
        summary, targets = self.run_rows([r("train", "a", 1, 1, 0, .2), r("train", "a", 2, 2, .2, .4),
                                           r("validation", "a", 1, 1, -.2, .3), r("validation", "a", 2, 2, -.4, .5)])
        self.assertEqual(summary["sequence_count"], 2)
        self.assertEqual(len(targets), 6)
        self.assertEqual({x["method"] for x in targets}, {"linear_two_anchors"})

    def test_duplicate_midpoints_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "Duplicate/non-increasing"):
            self.run_rows([r("train", "a", 1, 1, .2, .3), r("train", "a", 2, 1, .3, .4)])

    def test_frequency_is_configurable_without_window_settings(self):
        rows = [r("train", "a", 1, 1, 0, .2), r("train", "a", 2, 2, .2, .4),
                r("train", "a", 3, 3, .4, .6)]
        with self.source.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        summary = reconstruct(self.source, self.root / "reports", frequency_hz=4)
        with (self.root / "reports/omg_pchip_4hz_targets.csv").open(newline="", encoding="utf-8") as f:
            targets = list(csv.DictReader(f))
        self.assertEqual(len(targets), 9)
        self.assertEqual(summary["time_step_seconds"], .25)
        with self.assertRaisesRegex(ValueError, "frequency_hz"):
            reconstruct(self.source, self.root / "reports", frequency_hz=0)

    def test_invalid_va_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "VA range"):
            self.run_rows([r("train", "a", 1, 1, 3, .3)])


    def test_single_central_dataset_config(self):
        import yaml
        from tools.preprocessing.build_omg_pchip_targets import load_config
        config_path = Path(__file__).resolve().parents[1] / "configs/datasets/omg.yaml"
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["dataset"]["name"], "omg_emotion")
        self.assertEqual(load_config(config_path), 2.0)
        self.assertIsNone(cfg["windowing"]["observation_steps"])
        self.assertIsNone(cfg["windowing"]["forecast_steps"])

if __name__ == "__main__":
    unittest.main()
