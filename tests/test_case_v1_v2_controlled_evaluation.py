import copy
import unittest

from tools.diagnostics.evaluate_case_v1_v2_controlled_b2 import (
    compare_results,
)


def fixture(mse):
    metric = {"mse": mse, "ccc": 0.3}
    tasks = {
        task: {
            label: copy.deepcopy(metric)
            for label in ("valence", "arousal")
        }
        for task in ("recognition", "forecasting", "recognition_hold")
    }

    return {
        "windows": 7100,
        "subjects": list(range(1, 6)),
        "partial": False,
        "global": copy.deepcopy(tasks),
        "per_subject": {
            str(s): copy.deepcopy(tasks) for s in range(1, 6)
        },
        "within_horizon_change": {
            label: {"ccc": 0.01, "rmse": 0.1}
            for label in ("valence", "arousal")
        },
        "per_window_trajectory_variation": {
            label: {"within_window_sd_ratio": 0.02}
            for label in ("valence", "arousal")
        },
        "per_horizon": {
            label: [
                copy.deepcopy(metric) for _ in range(20)
            ]
            for label in ("valence", "arousal")
        },
    }


class ControlledEvaluationTests(unittest.TestCase):

    def test_comparison(self):
        rows = compare_results(fixture(0.3), fixture(0.2))
        self.assertEqual(len(rows["global"]), 6)
        self.assertEqual(len(rows["by_subject"]), 30)
        self.assertEqual(len(rows["by_horizon"]), 40)
        self.assertEqual(len(rows["dynamics"]), 4)
        self.assertAlmostEqual(
            rows["global"][0]["v2_minus_v1_mse"], -0.1
        )

    def test_incomplete_windows_rejected(self):
        bad = fixture(0.2)
        bad["windows"] = 7099
        with self.assertRaises(ValueError):
            compare_results(fixture(0.3), bad)

    def test_wrong_subjects_rejected(self):
        bad = fixture(0.2)
        bad["subjects"] = [1, 2, 3, 4, 26]
        with self.assertRaises(ValueError):
            compare_results(fixture(0.3), bad)


if __name__ == "__main__":
    unittest.main()
