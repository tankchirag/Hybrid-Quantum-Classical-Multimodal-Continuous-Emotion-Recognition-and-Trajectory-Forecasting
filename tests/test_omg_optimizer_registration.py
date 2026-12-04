"""Regression tests for OMG optimizer parameter registration."""

import unittest

import torch

from models.fusion.unified_concat_fusion import UnifiedConcatFusion
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    optimizer_parameter_coverage,
    assert_optimizer_complete,
)


class FusionHarness(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = UnifiedConcatFusion(
            emb_dim=128,
            proj_dim=64,
            transformer_dim=256,
            dropout=0.0,
        )

    def forward(self, tokens):
        return self.fusion(tokens)


class OptimizerRegistrationTests(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(2026)
        self.tokens = torch.randn(2, 10, 3, 128)

    def test_early_optimizer_detects_lazy_parameters(self):
        model = FusionHarness()

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-4
        )

        initialize_model_parameters(model, self.tokens)

        result = optimizer_parameter_coverage(model, optimizer)

        self.assertFalse(result["complete"])
        self.assertIn(
            "fusion.to_transformer.weight",
            result["missing_parameters"],
        )
        self.assertIn(
            "fusion.to_transformer.bias",
            result["missing_parameters"],
        )

        with self.assertRaises(RuntimeError):
            assert_optimizer_complete(model, optimizer)

    def test_warmup_before_optimizer_is_complete(self):
        model = FusionHarness()
        model.train()

        initialize_model_parameters(model, self.tokens)

        self.assertTrue(model.training)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-4
        )

        result = assert_optimizer_complete(model, optimizer)

        self.assertTrue(result["complete"])
        self.assertEqual(result["missing_parameters"], [])

        optimizer.zero_grad()

        output = model(self.tokens)
        loss = output.square().mean()

        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        projection = model.fusion.to_transformer

        self.assertIsNotNone(projection.weight.grad)
        self.assertIsNotNone(projection.bias.grad)

        original = projection.weight.detach().clone()

        optimizer.step()

        self.assertFalse(
            torch.equal(original, projection.weight.detach())
        )


if __name__ == "__main__":
    unittest.main()
