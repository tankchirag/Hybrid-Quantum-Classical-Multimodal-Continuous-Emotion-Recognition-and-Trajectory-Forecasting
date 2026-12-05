"""CPU checks for the isolated CASE-V2 two-layer decoder."""
import unittest
from pathlib import Path

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from tools.diagnostics.evaluate_case_v2_delta_ablation import read
from training.train_case_v2_b2_decoder_depth import (
    TwoLayerDecoderCaseV2B2,
    EXPECTED_BASELINE_PARAMETERS,
)


BASELINE = Path(
    "runs/case_v2/controlled_b2/training/v2/fold_01/"
    "20261204_221223_151542/config_used.json"
)


class DecoderDepthTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not BASELINE.is_file():
            raise RuntimeError("Controlled baseline config missing")
        cls.cfg = to_namespace(read(BASELINE))

    def test_baseline_has_four_encoder_and_decoder_layers(self):
        model = CaseV2B2(self.cfg)
        self.assertEqual(len(model.temporal_model.encoder.layers), 4)
        self.assertEqual(len(model.temporal_model.decoder.layers), 4)
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            EXPECTED_BASELINE_PARAMETERS,
        )

    def test_ablation_only_changes_decoder_parameter_count(self):
        model = TwoLayerDecoderCaseV2B2(self.cfg)

        self.assertEqual(len(model.temporal_model.encoder.layers), 4)
        self.assertEqual(len(model.temporal_model.decoder.layers), 2)
        self.assertEqual(
            tuple(model.temporal_model.query_tokens.shape),
            (20, model.transformer_dim),
        )
        self.assertEqual(
            sum(p.numel() for p in model.parameters())
            + model.removed_parameter_count,
            EXPECTED_BASELINE_PARAMETERS,
        )

    def test_history_remains_disabled(self):
        model = TwoLayerDecoderCaseV2B2(self.cfg)
        self.assertFalse(model.history_enabled)
        self.assertIsNone(model.history_encoder)
        self.assertIsNone(model.history_injection)

    def test_decoder_layer_registration(self):
        model = TwoLayerDecoderCaseV2B2(self.cfg)
        names = dict(model.named_parameters())

        self.assertTrue(
            any(
                n.startswith("temporal_model.decoder.layers.1.")
                for n in names
            )
        )
        self.assertFalse(
            any(
                n.startswith("temporal_model.decoder.layers.2.")
                for n in names
            )
        )


if __name__ == "__main__":
    unittest.main()
