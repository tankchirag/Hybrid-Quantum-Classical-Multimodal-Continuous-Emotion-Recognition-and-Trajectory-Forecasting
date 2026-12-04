"""Record B2 fusion optimizer initialization behavior."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from models.fusion.unified_concat_fusion import UnifiedConcatFusion
from training.omg_optimizer_safety import (
    initialize_model_parameters,
    optimizer_parameter_coverage,
    assert_optimizer_complete,
)


def make_model():
    return UnifiedConcatFusion(
        emb_dim=128,
        proj_dim=64,
        transformer_dim=256,
        dropout=0.0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/omg_b2_optimizer_registration.json"),
    )
    args = parser.parse_args()

    torch.manual_seed(2026)
    tokens = torch.randn(2, 10, 3, 128)

    early_model = make_model()
    early_optimizer = torch.optim.AdamW(
        early_model.parameters(), lr=3e-4
    )

    initialize_model_parameters(early_model, tokens)

    early = optimizer_parameter_coverage(
        early_model, early_optimizer
    )

    corrected_model = make_model()
    initialize_model_parameters(corrected_model, tokens)

    corrected_optimizer = torch.optim.AdamW(
        corrected_model.parameters(), lr=3e-4
    )

    corrected = assert_optimizer_complete(
        corrected_model, corrected_optimizer
    )

    assert not early["complete"]
    assert corrected["complete"]

    output = corrected_model(tokens)
    loss = output.square().mean()

    corrected_optimizer.zero_grad()
    loss.backward()

    weight = corrected_model.to_transformer.weight
    assert weight.grad is not None

    before = weight.detach().clone()
    corrected_optimizer.step()

    updated = not torch.equal(before, weight.detach())
    assert updated

    report = {
        "audit": "omg_b2_optimizer_registration",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "seed": 2026,
        "scope": "B2 concatenation fusion submodule",
        "early_optimizer": early,
        "corrected_optimizer": corrected,
        "fusion_weight_updated": updated,
        "status": "SUBMODULE_TEST_PASS",
        "full_model_verified": False,
        "training_approved": False,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
