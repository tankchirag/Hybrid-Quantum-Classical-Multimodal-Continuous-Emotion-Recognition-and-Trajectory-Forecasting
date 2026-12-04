import unittest

from tools.diagnostics.analyze_case_v2_subject_shift import robust_z


class TestRobustShift(unittest.TestCase):
    def test_reference_median(self):
        self.assertAlmostEqual(robust_z(3, [1, 2, 3, 4, 5]), 0)

    def test_outlier_detection(self):
        self.assertGreater(robust_z(100, [1, 2, 3, 4, 5]), 10)

    def test_degenerate_reference(self):
        self.assertIsNone(robust_z(2, [1, 1, 1]))
        self.assertEqual(robust_z(1, [1, 1, 1]), 0)


if __name__ == "__main__":
    unittest.main()
