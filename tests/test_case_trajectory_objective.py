"""Tests for the CASE trajectory-aware training objective."""

import unittest

import torch

from training.case_trajectory_objective import TrajectoryDeltaLoss


class TestTrajectoryDeltaLoss(unittest.TestCase):

    @staticmethod
    def make_batch():
        pred_v = torch.tensor(
            [[0., 1., 2., 3.]], requires_grad=True
        )
        pred_a = torch.tensor(
            [[0., 0., 0., 0.]], requires_grad=True
        )

        outputs = {
            "recognition": {
                "continuous": {
                    "valence": torch.tensor([0.]),
                    "arousal": torch.tensor([0.]),
                }
            },
            "forecasting": {
                "continuous": {
                    "valence": pred_v,
                    "arousal": pred_a,
                }
            },
        }

        recognition = {
            "continuous": {
                "valence": torch.tensor([0.]),
                "arousal": torch.tensor([0.]),
            }
        }

        future = {
            "continuous": {
                "valence": torch.tensor([[0., 1., 2., 3.]]),
                "arousal": torch.tensor([[0., 1., 2., 3.]]),
            }
        }

        return outputs, recognition, future

    def test_zero_weight_reproduces_original_objective(self):
        outputs, recognition, future = self.make_batch()

        from training.train_case_b2_fixed_mse_safe import (
            MSEMultiTaskLoss,
        )

        base = MSEMultiTaskLoss()(
            outputs, recognition, future
        )

        augmented = TrajectoryDeltaLoss(0)(
            outputs, recognition, future
        )

        torch.testing.assert_close(
            augmented["total_loss"], base["total_loss"]
        )

    def test_perfect_trajectory_has_zero_delta_loss(self):
        outputs, recognition, future = self.make_batch()

        outputs["forecasting"]["continuous"]["arousal"] = (
            future["continuous"]["arousal"].clone()
        )

        result = TrajectoryDeltaLoss(10)(
            outputs, recognition, future
        )

        self.assertAlmostEqual(
            result["delta_loss"].item(), 0.0
        )

    def test_constant_prediction_penalizes_missing_change(self):
        outputs, recognition, future = self.make_batch()

        result = TrajectoryDeltaLoss(10)(
            outputs, recognition, future
        )

        # Valence changes perfectly; arousal remains constant.
        # Arousal's true adjacent changes are all +1.
        self.assertAlmostEqual(
            result["delta_loss"].item(), 1.0
        )

    def test_delta_term_backpropagates(self):
        outputs, recognition, future = self.make_batch()

        result = TrajectoryDeltaLoss(10)(
            outputs, recognition, future
        )
        result["total_loss"].backward()

        grad = outputs["forecasting"]["continuous"]["arousal"].grad

        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_invalid_weight_fails(self):
        with self.assertRaises(ValueError):
            TrajectoryDeltaLoss(-1)

        with self.assertRaises(ValueError):
            TrajectoryDeltaLoss(float("nan"))


if __name__ == "__main__":
    unittest.main()
