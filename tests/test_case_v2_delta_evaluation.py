import unittest

import numpy as np

from tools.diagnostics.evaluate_case_v2_delta_ablation import (
    adjacent_metrics,
)


class AdjacentChangeTests(unittest.TestCase):

    def setUp(self):
        t = np.linspace(-1, 1, 19)
        self.truth = np.stack([t, -t, t * 0.5])

    def test_exact_changes(self):
        result = adjacent_metrics(self.truth, self.truth)
        self.assertAlmostEqual(result["mse"], 0.0)
        self.assertAlmostEqual(result["ccc"], 1.0)
        self.assertLess(
            result["model_minus_zero_change_mse"], 0
        )

    def test_zero_change_baseline(self):
        predicted = np.zeros_like(self.truth)
        result = adjacent_metrics(self.truth, predicted)
        self.assertAlmostEqual(
            result["mse"], result["zero_change_mse"]
        )
        self.assertAlmostEqual(
            result["model_minus_zero_change_mse"], 0.0
        )

    def test_wrong_direction_worse_than_zero(self):
        result = adjacent_metrics(self.truth, -self.truth)
        self.assertGreater(
            result["model_minus_zero_change_mse"], 0
        )
        self.assertLess(result["ccc"], 0)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(RuntimeError):
            adjacent_metrics(
                np.ones((2, 19)),
                np.ones((3, 19)),
            )

    def test_wrong_horizon_rejected(self):
        with self.assertRaises(RuntimeError):
            adjacent_metrics(
                np.ones((2, 20)),
                np.ones((2, 20)),
            )


if __name__ == "__main__":
    unittest.main()
