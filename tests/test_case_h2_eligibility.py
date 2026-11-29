"""Unit tests for causal CASE-V1 H2 teacher-window indexing."""

import unittest

from tools.diagnostics.plan_case_h2_eligibility import (
    eligible_indices,
    teacher_range,
)


class TestH2Eligibility(unittest.TestCase):

    def test_first_eligible_window(self):
        self.assertEqual(list(eligible_indices(120)), [119])

    def test_short_recording(self):
        self.assertEqual(list(eligible_indices(119)), [])

    def test_sample_recording(self):
        indices = list(eligible_indices(232))
        self.assertEqual(len(indices), 113)
        self.assertEqual(indices[0], 119)
        self.assertEqual(indices[-1], 231)

    def test_teacher_range(self):
        self.assertEqual(teacher_range(119), (0, 118))
        self.assertEqual(teacher_range(231), (112, 230))

    def test_no_future_context(self):
        for i in eligible_indices(500):
            start, end = teacher_range(i)
            self.assertEqual(end - start + 1, 119)
            self.assertLess(end, i)

    def test_invalid_teacher_index(self):
        with self.assertRaises(ValueError):
            teacher_range(118)


if __name__ == "__main__":
    unittest.main()
