import unittest

import torch

from training.train_case_b2_fixed_mse_safe import MSEMultiTaskLoss
from training.train_case_v2_b2_delta_ablation import (
    AdjacentDeltaMultiTaskLoss,
    DeltaGlobalMSETrainer,
    GlobalMSETrainer,
)


def sample(predicted, truth):
    outputs = {
        "recognition": {
            "continuous": {
                "valence": torch.zeros(2),
                "arousal": torch.zeros(2),
            }
        },
        "forecasting": {
            "continuous": {
                "valence": predicted,
                "arousal": predicted,
            }
        },
    }

    recognition = {
        "continuous": {
            "valence": torch.zeros(2),
            "arousal": torch.zeros(2),
        }
    }

    future = {
        "continuous": {
            "valence": truth,
            "arousal": truth,
        }
    }

    return outputs, recognition, future


class DeltaLossTests(unittest.TestCase):

    def test_exact_trajectory_has_zero_delta_loss(self):
        curve = torch.arange(20).float().repeat(2, 1) / 20
        args = sample(curve.clone(), curve.clone())

        result = AdjacentDeltaMultiTaskLoss(1.0)(*args)

        self.assertAlmostEqual(
            result["trajectory_delta_loss"].item(), 0.0
        )
        self.assertAlmostEqual(result["total_loss"].item(), 0.0)

    def test_constant_forecast_penalized_for_changing_truth(self):
        prediction = torch.zeros(2, 20, requires_grad=True)
        truth = torch.arange(20).float().repeat(2, 1) / 10

        args = sample(prediction, truth)
        loss = AdjacentDeltaMultiTaskLoss(1.0)(*args)

        self.assertGreater(
            loss["trajectory_delta_loss"].item(), 0.0
        )

        base = MSEMultiTaskLoss()(*args)
        self.assertAlmostEqual(
            loss["total_loss"].item(),
            base["total_loss"].item()
            + loss["trajectory_delta_loss"].item(),
            places=5,
        )

        loss["total_loss"].backward()
        self.assertIsNotNone(prediction.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_delta_loss_is_zero_for_constant_truth_and_prediction(self):
        prediction = torch.ones(2, 20)
        truth = torch.ones(2, 20) * 2

        result = AdjacentDeltaMultiTaskLoss(1.0)(
            *sample(prediction, truth)
        )

        self.assertEqual(
            result["trajectory_delta_loss"].item(), 0.0
        )

        # Delta supervision alone cannot fix a wrong constant offset.
        self.assertGreater(
            result["forecasting_loss"].item(), 0.0
        )

    def test_zero_weight_reproduces_original_total(self):
        prediction = torch.randn(2, 20)
        truth = torch.randn(2, 20)
        args = sample(prediction, truth)

        old = MSEMultiTaskLoss()(*args)
        new = AdjacentDeltaMultiTaskLoss(0.0)(*args)

        torch.testing.assert_close(
            old["total_loss"], new["total_loss"]
        )

    def test_invalid_lambda_rejected(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                AdjacentDeltaMultiTaskLoss(value)

    def test_shape_mismatch_rejected(self):
        prediction = torch.zeros(2, 19)
        truth = torch.zeros(2, 20)

        with self.assertRaises(ValueError):
            AdjacentDeltaMultiTaskLoss(1.0)(
                *sample(prediction, truth)
            )

    def test_original_validation_is_inherited(self):
        self.assertIs(
            DeltaGlobalMSETrainer.eval_one_epoch,
            GlobalMSETrainer.eval_one_epoch,
        )


if __name__ == "__main__":
    unittest.main()
