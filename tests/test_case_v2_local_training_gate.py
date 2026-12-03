"""Pure small-unit checks. Full real-data check is the CLI command."""
import unittest
import torch
from tools.case_v2.local_training_gate import validate_outputs


class LocalTrainingGateTests(unittest.TestCase):
    def test_valid_contract(self):
        batch = {
            'continuous_labels': {'valence': torch.tensor([[0., 1.]]), 'arousal': torch.tensor([[0., 2.]])},
            'recognition_targets': {'continuous': {'valence': torch.tensor([1.]), 'arousal': torch.tensor([2.])}},
            'forecast_targets': {'continuous': {'valence': torch.zeros(1, 20), 'arousal': torch.zeros(1, 20)}}
        }
        outputs = {
            'recognition': {'continuous': {'valence': torch.ones(1), 'arousal': torch.ones(1)}},
            'forecasting': {'continuous': {'valence': torch.zeros(1, 20), 'arousal': torch.zeros(1, 20)}}
        }
        validate_outputs(outputs, batch)

    def test_target_mismatch_rejected(self):
        batch = {
            'continuous_labels': {'valence': torch.tensor([[0., 1.]]), 'arousal': torch.tensor([[0., 2.]])},
            'recognition_targets': {'continuous': {'valence': torch.tensor([0.]), 'arousal': torch.tensor([2.])}},
            'forecast_targets': {'continuous': {'valence': torch.zeros(1, 20), 'arousal': torch.zeros(1, 20)}}
        }
        outputs = {
            'recognition': {'continuous': {'valence': torch.ones(1), 'arousal': torch.ones(1)}},
            'forecasting': {'continuous': {'valence': torch.zeros(1, 20), 'arousal': torch.zeros(1, 20)}}
        }
        with self.assertRaises(ValueError):
            validate_outputs(outputs, batch)


if __name__ == '__main__':
    unittest.main()
