import pytest
import torch

from training.omg_final_generalization_gate import model_digest, paired_effect


def row(treatment, group, mse):
    return {"treatment": treatment, "source_group": group, "channel": "valence",
            "task": "forecast", "mse": mse}


def test_paired_effect_pairs_sources_regardless_of_order():
    rows = [row("ccc", "S02", 4.), row("mse", "S01", 2.),
            row("ccc", "S01", 1.), row("mse", "S02", 1.)]
    result = paired_effect(rows, "ccc", "mse", "valence", "forecast")
    assert result["source_macro_mse_delta"] == 1.
    assert result["improved_sources"] == 1
    assert result["sources"] == 2


@pytest.mark.parametrize("invalid", [
    [row("ccc", "S01", 0.), row("mse", "S02", 0.)],
    [row("ccc", "S01", 0.), row("ccc", "S01", 1.), row("mse", "S01", 1.)],
])
def test_unmatched_or_duplicate_sources_are_rejected(invalid):
    with pytest.raises(ValueError):
        paired_effect(invalid, "ccc", "mse", "valence", "forecast")


def test_weight_digest_changes_when_a_parameter_changes():
    model = torch.nn.Linear(2, 1)
    original = model_digest(model)
    with torch.no_grad():
        model.bias.add_(1.)
    assert model_digest(model) != original
