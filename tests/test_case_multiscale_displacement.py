import unittest
import numpy as np

from tools.diagnostics.evaluate_case_multiscale_displacement import (
    displacement_metrics,
)


class DisplacementTests(unittest.TestCase):

    def setUp(self):
        self.truth = np.array([0.1, -0.2, 0.3, -0.1])

    def test_exact_prediction(self):
        result = displacement_metrics(self.truth, self.truth)
        self.assertAlmostEqual(result["mse"], 0)
        self.assertAlmostEqual(result["skill_vs_zero_change"], 1)
        self.assertAlmostEqual(result["ccc"], 1, delta=1e-6)

    def test_zero_displacement(self):
        result = displacement_metrics(
            self.truth, np.zeros_like(self.truth)
        )
        self.assertAlmostEqual(result["skill_vs_zero_change"], 0)

    def test_opposite_direction(self):
        result = displacement_metrics(self.truth, -self.truth)
        self.assertLess(result["skill_vs_zero_change"], 0)
        self.assertLess(result["ccc"], 0)

    def test_incomplete_array_rejected(self):
        with self.assertRaises(RuntimeError):
            displacement_metrics(self.truth, self.truth[:2])

    def test_all_zero_truth(self):
        zero = np.zeros(4)
        result = displacement_metrics(zero, zero)
        self.assertIsNone(result["skill_vs_zero_change"])


if __name__ == "__main__":
    unittest.main()
