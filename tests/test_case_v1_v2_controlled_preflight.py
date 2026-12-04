import unittest

from tools.diagnostics.preflight_case_v1_v2_controlled import (
    grouped_batch_schedule,
    key_for_filename,
    schedule_hash,
)


class ControlledPreflightTests(unittest.TestCase):

    def test_filename(self):
        self.assertEqual(
            key_for_filename("sub_01_vid_08.npz"),
            (1, 8),
        )

    def test_sealed_subject_rejected(self):
        with self.assertRaises(ValueError):
            key_for_filename("sub_26_vid_01.npz")

    def test_complete_reproducible_batches(self):
        keys = [
            (subject, video, index)
            for subject in (1, 2)
            for video in (1, 2)
            for index in range(1, 7)
        ]
        schedule = grouped_batch_schedule(keys, 4, 42)
        again = grouped_batch_schedule(keys, 4, 42)

        flattened = [key for batch in schedule for key in batch]
        self.assertEqual(set(flattened), set(keys))
        self.assertEqual(len(flattened), len(keys))
        self.assertEqual(schedule_hash(schedule), schedule_hash(again))

    def test_group_integrity(self):
        keys = [
            (1, 1, i) for i in range(1, 10)
        ] + [
            (2, 1, i) for i in range(1, 10)
        ]
        schedule = grouped_batch_schedule(keys, 8, 42)
        self.assertTrue(all(
            len({key[:2] for key in batch}) == 1
            for batch in schedule
        ))


if __name__ == "__main__":
    unittest.main()
