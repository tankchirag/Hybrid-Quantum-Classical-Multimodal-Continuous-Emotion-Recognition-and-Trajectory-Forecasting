import copy
import unittest

from tools.diagnostics.analyze_case_v1_v2_matched_subjects import analyze


def fixture():
    subject_metrics = {
        str(s): {
            task: {
                label: {"mse": 0.1, "ccc": 0.3}
                for label in ("valence", "arousal")
            }
            for task in ("recognition", "forecasting", "recognition_hold")
        }
        for s in range(1, 6)
    }
    return {
        "matched_windows": 7100,
        "sealed_test_accessed": False,
        "v1": {"windows": 7100, "per_subject": subject_metrics},
        "v2_validation": {
            "windows": 7100,
            "per_subject": copy.deepcopy(subject_metrics),
        },
    }


class PairedSubjectTests(unittest.TestCase):

    def test_matched_subjects(self):
        rows = analyze(fixture())
        self.assertEqual(len(rows), 30)
        self.assertTrue(
            all(r["v2_minus_v1_mse"] == 0 for r in rows)
        )

    def test_reject_incomplete_windows(self):
        data = fixture()
        data["v2_validation"]["windows"] = 7099
        with self.assertRaises(ValueError):
            analyze(data)

    def test_reject_sealed_test_access(self):
        data = fixture()
        data["sealed_test_accessed"] = True
        with self.assertRaises(ValueError):
            analyze(data)


if __name__ == "__main__":
    unittest.main()
