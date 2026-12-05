"""Forecast-only objective isolation tests."""
import unittest

import torch

from training.train_case_v2_forecast_only import (
    ForecastOnlyLoss,
)


class ForecastOnlyTests(unittest.TestCase):

    def test_forecast_loss_only(self):
        rec = {
            name: torch.randn(3, requires_grad=True)
            for name in ("valence", "arousal")
        }

        fore = {
            name: torch.randn(3, 20, requires_grad=True)
            for name in ("valence", "arousal")
        }

        outputs = {
            "recognition": {"continuous": rec},
            "forecasting": {"continuous": fore},
        }

        rec_targets = {
            "continuous": {
                name: torch.zeros(3)
                for name in rec
            }
        }

        fore_targets = {
            "continuous": {
                name: torch.zeros(3, 20)
                for name in fore
            }
        }

        losses = ForecastOnlyLoss()(
            outputs, rec_targets, fore_targets
        )

        expected = sum(
            torch.mean(fore[name] ** 2)
            for name in fore
        )

        self.assertTrue(
            torch.allclose(losses["total_loss"], expected)
        )
        self.assertEqual(
            losses["recognition_loss"].item(), 0.0
        )

        losses["total_loss"].backward()

        for value in rec.values():
            self.assertIsNone(value.grad)

        for value in fore.values():
            self.assertIsNotNone(value.grad)
            self.assertTrue(
                torch.isfinite(value.grad).all().item()
            )

    def test_incorrect_forecast_horizon_rejected(self):
        outputs = {
            "forecasting": {
                "continuous": {
                    "valence": torch.zeros(2, 19),
                    "arousal": torch.zeros(2, 20),
                }
            }
        }
        targets = {
            "continuous": {
                "valence": torch.zeros(2, 19),
                "arousal": torch.zeros(2, 20),
            }
        }

        with self.assertRaises(RuntimeError):
            ForecastOnlyLoss()(outputs, {}, targets)


if __name__ == "__main__":
    unittest.main()
