"""Recognition-only gradient and target-shape tests."""

import unittest
import torch

from training.train_case_v2_recognition_only import RecognitionOnlyLoss


class RecognitionOnlyTests(unittest.TestCase):

    def test_only_recognition_receives_loss_gradients(self):
        rec = {
            name: torch.randn(4, requires_grad=True)
            for name in ("valence", "arousal")
        }
        fore = {
            name: torch.randn(4, 20, requires_grad=True)
            for name in ("valence", "arousal")
        }

        outputs = {
            "recognition": {"continuous": rec},
            "forecasting": {"continuous": fore},
        }
        rec_targets = {
            "continuous": {
                name: torch.zeros(4)
                for name in rec
            }
        }
        fore_targets = {
            "continuous": {
                name: torch.zeros(4, 20)
                for name in fore
            }
        }

        result = RecognitionOnlyLoss()(
            outputs, rec_targets, fore_targets
        )

        expected = sum(
            torch.mean(rec[name] ** 2)
            for name in rec
        )

        self.assertTrue(
            torch.allclose(result["total_loss"], expected)
        )
        self.assertEqual(
            result["forecasting_loss"].item(), 0.0
        )

        result["total_loss"].backward()

        for value in rec.values():
            self.assertIsNotNone(value.grad)
            self.assertTrue(
                torch.isfinite(value.grad).all().item()
            )

        for value in fore.values():
            self.assertIsNone(value.grad)

    def test_invalid_recognition_shape_rejected(self):
        outputs = {
            "recognition": {
                "continuous": {
                    "valence": torch.zeros(2, 1),
                    "arousal": torch.zeros(2),
                }
            }
        }
        targets = {
            "continuous": {
                "valence": torch.zeros(2, 1),
                "arousal": torch.zeros(2),
            }
        }

        with self.assertRaises(RuntimeError):
            RecognitionOnlyLoss()(outputs, targets, {})


if __name__ == "__main__":
    unittest.main()
