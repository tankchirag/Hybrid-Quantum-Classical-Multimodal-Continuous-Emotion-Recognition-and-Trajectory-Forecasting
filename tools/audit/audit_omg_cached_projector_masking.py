"""Audit cached-feature projector mask semantics for OMG Phase 2.

Tests missing-feature invariance and representation behavior.
Does NOT certify downstream tokenizer/fusion/attention masking.
No model training is performed.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from models.encoders.feature_input_factory import CachedFeatureProjector

DIMS = {"video": 512, "audio": 768, "text": 384}


def find_missing_sample(dataset):
    for index in range(len(dataset)):
        sample = dataset[index]
        if any(
            not bool(sample["inputs"][f"{m}_mask"].all())
            for m in DIMS
        ):
            return index, sample
    raise AssertionError("No missing observations found in dataset")


def audit_mode(sample, mode):
    torch.manual_seed(2026)

    projector = CachedFeatureProjector(
        feature_dims=DIMS,
        embedding_dim=32,
        modalities={m: True for m in DIMS},
        missing_observation_encoding=mode,
    )

    projector.eval()

    if mode == "learned":
        with torch.no_grad():
            for parameter in projector.missing_embeddings.values():
                parameter.fill_(0.125)

    original = {
        m: sample["inputs"][m].unsqueeze(0).clone()
        for m in DIMS
    }

    masks = {
        m: sample["inputs"][f"{m}_mask"].unsqueeze(0).clone()
        for m in DIMS
    }

    modified = {m: x.clone() for m, x in original.items()}

    # Simulate arbitrary hidden values at missing positions.
    for modality in DIMS:
        modified[modality][~masks[modality]] = 1000.0

    with torch.no_grad():
        first = projector(original, masks)
        second = projector(modified, masks)

    missing_counts = {}

    for modality in DIMS:
        missing = ~masks[modality]
        missing_counts[modality] = int(missing.sum().item())

        assert first[modality].shape == (1, 10, 32)
        assert torch.isfinite(first[modality]).all()

        # Changing a missing raw feature must not change its output.
        assert torch.allclose(
            first[modality], second[modality],
            atol=1e-6, rtol=0
        ), f"{mode}: hidden-value leakage in {modality}"

        if missing.any():
            actual = first[modality][missing]

            if mode == "zero":
                assert torch.all(actual == 0), (
                    f"Zero encoding failed: {modality}"
                )
            else:
                assert torch.allclose(
                    actual,
                    torch.full_like(actual, 0.125),
                    atol=1e-6,
                    rtol=0,
                ), f"Learned encoding failed: {modality}"

    return {
        "mode": mode,
        "status": "PASS",
        "missing_positions_in_sample": missing_counts,
        "hidden_feature_invariance": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    dataset = OMGNativeVAWindowDataset(
        args.window_dir, "train", verify_hashes=True
    )

    index, sample = find_missing_sample(dataset)

    results = [
        audit_mode(sample, mode)
        for mode in ("zero", "learned")
    ]

    report = {
        "audit": "omg_cached_feature_projector_masking",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "window_dir": str(args.window_dir.resolve()),
        "partition": "train",
        "sample_index": index,
        "seed": 2026,
        "status": "PASS",
        "results": results,
        "verified_scope": [
            "Projector consumes boolean observation masks",
            "Missing raw feature values cannot alter projected output",
            "Zero missing-observation encoding",
            "Learned missing-observation embedding replacement",
        ],
        "not_verified": [
            "B1/B2/B3/QSAL end-to-end mask semantics",
            "Structural fusion or attention masking",
            "Trainer loss and gradient integration",
            "Benchmark readiness",
        ],
        "benchmark_approval": False,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
