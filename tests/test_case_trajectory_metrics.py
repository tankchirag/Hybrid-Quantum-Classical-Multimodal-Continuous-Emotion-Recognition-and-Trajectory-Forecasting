"""Synthetic, data-free tests for CASE trajectory metrics."""
import unittest
import numpy as np
from evaluation.case_trajectory_metrics import summarize, concordance


class TrajectoryMetricTests(unittest.TestCase):
    def test_identical_predictions(self):
        rng = np.random.default_rng(7)
        true = rng.normal(size=(12, 20, 2))
        now = true[:, 0, :]
        result = summarize(now, now, true, true, now)
        self.assertAlmostEqual(result["combined_model_mse"], 0.0)
        self.assertAlmostEqual(result["delta"]["valence"]["ccc"], 1.0)
        self.assertAlmostEqual(result["delta"]["arousal"]["prediction_to_truth_std_ratio"], 1.0)

    def test_persistence_has_zero_change_variance(self):
        rng = np.random.default_rng(9)
        previous = rng.normal(size=(12, 2))
        future = rng.normal(size=(12, 20, 2))
        forecast = np.broadcast_to(previous[:, None, :], future.shape)
        result = summarize(previous, previous, forecast, future, previous)
        for label in ("valence", "arousal"):
            self.assertEqual(result["delta"][label]["prediction_std"], 0.0)
            self.assertEqual(result["forecast"][label]["model_minus_oracle_mse"], 0.0)

    def test_degenerate_ccc_is_null(self):
        self.assertIsNone(concordance(np.ones(5), np.ones(5)))

    def test_shape_mismatch_fails(self):
        with self.assertRaises(ValueError):
            summarize(np.zeros((2, 2)), np.zeros((2, 2)),
                      np.zeros((2, 20, 2)), np.zeros((3, 20, 2)), np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
