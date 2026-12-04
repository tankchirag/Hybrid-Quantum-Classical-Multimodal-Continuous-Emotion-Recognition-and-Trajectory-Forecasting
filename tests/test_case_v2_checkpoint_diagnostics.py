"""Read-only metric regression checks: CASE-V1-compatible population CCC."""
import unittest
import numpy as np
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import metrics


class CaseV2DiagnosticMetricTests(unittest.TestCase):
    def test_exact_match(self):
        x = np.array([-.5, .2, .8])
        got = metrics(x, x)
        self.assertAlmostEqual(got['mse'], 0.0)
        self.assertAlmostEqual(got['ccc'], 1.0, places=6)

    def test_flat_predictions_no_change_skill(self):
        y = np.array([[0, .1, .2], [1, .8, .6]])
        p = np.array([[0, 0, 0], [1, 1, 1]])
        delta = metrics(y - y[:, :1], p - p[:, :1])
        self.assertEqual(delta['prediction_std'], 0.0)
        self.assertAlmostEqual(delta['ccc'], 0.0)

    def test_invalid_finite_check(self):
        with self.assertRaises(ValueError):
            metrics([float('nan')], [0.0])


if __name__ == '__main__':
    unittest.main()
