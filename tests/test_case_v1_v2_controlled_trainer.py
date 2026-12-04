import unittest

from tools.diagnostics.preflight_case_v1_v2_controlled import (
    grouped_batch_schedule,
    schedule_hash,
)
from training.train_case_v1_v2_controlled_b2 import (
    ControlledEpochSampler,
    sequential_batches,
)


class ControlledTrainingTests(unittest.TestCase):

    def setUp(self):
        self.keys = [
            (subject, video, window)
            for subject in (6, 7)
            for video in (1, 2)
            for window in range(1, 9)
        ]
        self.mapping = {
            key: position
            for position, key in enumerate(self.keys)
        }

    def test_schedule_matches_preflight(self):
        hashes = {}
        for epoch in range(3):
            batches = grouped_batch_schedule(
                self.keys, 8, 42 + epoch
            )
            hashes[str(epoch + 1)] = {
                "batches": len(batches),
                "sha256": schedule_hash(batches),
            }

        sampler = ControlledEpochSampler(
            self.keys, self.mapping, 8, 42, hashes
        )

        self.assertEqual(len(sampler), 4)

        for _ in range(3):
            batches = list(sampler)
            flattened = [x for batch in batches for x in batch]
            self.assertEqual(set(flattened), set(range(32)))
            self.assertEqual(len(flattened), 32)

        self.assertEqual(sampler.epoch, 3)

        with self.assertRaises(RuntimeError):
            list(sampler)

    def test_validation_order_is_canonical(self):
        reversed_keys = list(reversed(self.keys))
        batches = sequential_batches(reversed_keys, self.mapping, 8)
        self.assertEqual(
            [x for batch in batches for x in batch],
            list(range(32)),
        )


if __name__ == "__main__":
    unittest.main()
