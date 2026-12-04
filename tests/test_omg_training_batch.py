"""Tests for OMG-specific Trainer target alignment."""

import unittest
import torch

from datasets.adapters.omg_training_batch import (
    align_omg_training_batch,
)


def make_batch(B=2, T=10, H=10):
    dims = {"video": 512, "audio": 768, "text": 384}

    rec = {
        name: torch.arange(B * T, dtype=torch.float32).reshape(B, T, 1)
        for name in ("valence", "arousal")
    }

    fore = {
        name: torch.arange(B * H, dtype=torch.float32).reshape(B, H, 1)
        for name in ("valence", "arousal")
    }

    return {
        "modalities": {
            name: torch.zeros(B, T, dim)
            for name, dim in dims.items()
        },
        "modality_masks": {
            name: torch.ones(B, T, dtype=torch.bool)
            for name in dims
        },
        "continuous_labels": {},
        "discrete_labels": {},
        "recognition_targets": {
            "continuous": rec,
            "discrete": {},
        },
        "forecast_targets": {
            "continuous": fore,
            "discrete": {},
        },
    }


class OMGTrainingBatchTests(unittest.TestCase):

    def test_alignment_and_no_source_mutation(self):
        batch = make_batch()
        original_rec = batch["recognition_targets"]["continuous"]["valence"]
        original_fore = batch["forecast_targets"]["continuous"]["valence"]

        aligned = align_omg_training_batch(batch)

        for name in ("valence", "arousal"):
            rec = aligned["recognition_targets"]["continuous"][name]
            fore = aligned["forecast_targets"]["continuous"][name]

            self.assertEqual(tuple(rec.shape), (2,))
            self.assertEqual(tuple(fore.shape), (2, 10))

            torch.testing.assert_close(
                rec,
                batch["recognition_targets"]["continuous"][name][:, -1, 0]
            )
            torch.testing.assert_close(
                fore,
                batch["forecast_targets"]["continuous"][name][:, :, 0]
            )

        self.assertEqual(tuple(original_rec.shape), (2, 10, 1))
        self.assertEqual(tuple(original_fore.shape), (2, 10, 1))

    def test_reject_ground_truth_history_predictor(self):
        batch = make_batch()
        batch["continuous_labels"] = {
            "valence": torch.zeros(2, 10, 1)
        }

        with self.assertRaisesRegex(ValueError, "Ground-truth"):
            align_omg_training_batch(batch)

    def test_reject_incorrect_recognition_horizon(self):
        batch = make_batch()
        batch["recognition_targets"]["continuous"]["valence"] = (
            torch.zeros(2, 9, 1)
        )

        with self.assertRaisesRegex(ValueError, "recognition target"):
            align_omg_training_batch(batch)

    def test_reject_incorrect_forecast_horizon(self):
        batch = make_batch()
        batch["forecast_targets"]["continuous"]["arousal"] = (
            torch.zeros(2, 9, 1)
        )

        with self.assertRaisesRegex(ValueError, "forecast target"):
            align_omg_training_batch(batch)

    def test_reject_missing_observation_masks(self):
        batch = make_batch()
        del batch["modality_masks"]

        with self.assertRaisesRegex(ValueError, "observation masks"):
            align_omg_training_batch(batch)

    def test_reject_nonfinite_target(self):
        batch = make_batch()
        batch["forecast_targets"]["continuous"]["valence"][0, 0, 0] = (
            float("nan")
        )

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            align_omg_training_batch(batch)


if __name__ == "__main__":
    unittest.main()
