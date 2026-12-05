"""Frozen CASE-V2 B2 layer-level decoder variation diagnostic.

Reuses the validated full-split evaluation and VariationStats.
No model modification, optimization or sealed-test access.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from tools.diagnostics.audit_case_v2_decoder_collapse import (
    VariationStats,
)
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import (
    evaluate_split,
)
from tools.diagnostics.evaluate_case_v2_delta_ablation import verify


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class LayerCapture(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.handles = []
        self.stats = {}
        self.calls = {}
        self.windows = 0

        temporal = model.temporal_model
        decoder = temporal.decoder

        require(
            isinstance(decoder, nn.TransformerDecoder),
            "Unexpected decoder class",
        )
        require(len(decoder.layers) > 0, "Decoder has no layers")
        require(
            temporal.query_tokens.shape[0] == 20,
            "Expected 20 forecast queries",
        )

        query_stats = VariationStats()
        query_stats.add(
            temporal.query_tokens.detach().unsqueeze(0)
        )
        self.query_metrics = query_stats.result()

        for index, layer in enumerate(decoder.layers):
            require(
                isinstance(layer, nn.TransformerDecoderLayer),
                "Unexpected decoder layer class",
            )

            for suffix, module in (
                ("self_attention", layer.self_attn),
                ("cross_attention", layer.multihead_attn),
                ("layer_output", layer),
            ):
                name = f"layer_{index + 1}_{suffix}"

                self.stats[name] = VariationStats()
                self.calls[name] = 0

                def hook(module, inputs, output, key=name):
                    tensor = (
                        output[0]
                        if isinstance(output, tuple)
                        else output
                    )
                    require(
                        isinstance(tensor, torch.Tensor),
                        f"{key}: non-tensor module output",
                    )
                    self.stats[key].add(tensor)
                    self.calls[key] += 1

                self.handles.append(
                    module.register_forward_hook(hook)
                )

    @torch.no_grad()
    def forward(self, batch):
        outputs = self.model(batch)
        self.windows += outputs["decoder_outputs"].shape[0]
        return outputs

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def summary(self):
        return {
            "windows": self.windows,
            "query_tokens": self.query_metrics,
            "stages": {
                key: value.result()
                for key, value in self.stats.items()
            },
            "calls": dict(self.calls),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in (
        "baseline-run",
        "delta-run",
        "dataset-root",
        "preflight",
        "output-dir",
    ):
        parser.add_argument(
            "--" + name, required=True, type=Path
        )

    args = parser.parse_args()

    require(
        not args.output_dir.exists(),
        "Refusing to overwrite an existing report",
    )
    require(torch.cuda.is_available(), "CUDA allocation required")

    runs = verify(
        args.baseline_run,
        args.delta_run,
        args.preflight,
        args.dataset_root,
    )

    results = {}

    for name, run_dir in (
        ("baseline", args.baseline_run),
        ("delta", args.delta_run),
    ):
        entry = runs[name]

        # Load trusted checkpoints created by this project.
        checkpoint = torch.load(
            run_dir / "best.pt",
            map_location="cpu",
            weights_only=False,
        )

        require(
            int(checkpoint["epoch"]) ==
            int(entry["summary"]["best_epoch"]),
            f"{name}: checkpoint epoch mismatch",
        )

        model = CaseV2B2(to_namespace(entry["config"]))
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        model.to("cuda").eval()

        capture = LayerCapture(model).to("cuda")

        try:
            evaluation = evaluate_split(
                capture,
                args.dataset_root,
                "validation",
                torch.device("cuda"),
                batch_size=8,
                max_batches=0,
            )
        finally:
            capture.close()

        require(
            evaluation["windows"] == 7100
            and not evaluation["partial"]
            and capture.windows == 7100,
            f"{name}: incomplete validation",
        )

        actual = evaluation["checkpoint_objective_mse"]
        expected = entry["summary"][
            "best_validation_combined_mse"
        ]

        require(
            math.isclose(
                actual, expected,
                rel_tol=1e-4,
                abs_tol=1e-5,
            ),
            f"{name}: checkpoint score mismatch",
        )

        summary = capture.summary()
        require(
            all(count == 888 for count in summary["calls"].values()),
            f"{name}: expected 888 hook invocations per stage",
        )

        results[name] = {
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "best_epoch": entry["summary"]["best_epoch"],
            "validation_combined_mse": actual,
            **summary,
        }

        print(
            f"{name.upper()} VERIFIED: "
            f"MSE={actual:.6f}",
            flush=True,
        )

        del capture, model, checkpoint
        torch.cuda.empty_cache()

    report = {
        "status": "DECODER_LAYER_AUDIT_COMPLETE",
        "scope": "CASE Fold-1 validation subjects 1-5",
        "validation_windows": 7100,
        "results": results,
        "sealed_test_accessed": False,
        "interpretation_limits": [
            "Stage variation is descriptive, not causal",
            "Attention output is measured before residual addition",
            "Activation scales differ across modules",
            "Attention weights are not measured",
            "Single development fold and seed",
            "No independent final-test evaluation",
            "Physiological normalization remains noncausal",
        ],
    }

    args.output_dir.mkdir(
        parents=True, exist_ok=False
    )

    (args.output_dir / "decoder_layers.json").write_text(
        json.dumps(
            report, indent=2, allow_nan=False
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CASE-V2 B2 — Decoder layer-level variation",
        "",
        "7,100 matched validation windows, subjects 1–5.",
        "",
        "| Model | Stage | RMS horizon SD | Adjacent RMS | Relative variation |",
        "|---|---|---:|---:|---:|",
    ]

    for name, result in results.items():
        stages = {
            "learned_queries": result["query_tokens"],
            **result["stages"],
        }

        for stage, stats in stages.items():
            lines.append(
                f"| {name} | {stage} | "
                f"{stats['rms_within_horizon_sd']:.8f} | "
                f"{stats['rms_adjacent_change']:.8f} | "
                f"{stats['relative_horizon_variation']:.8f} |"
            )

    lines.extend([
        "",
        "Self/cross-attention outputs precede residual connections.",
        "Different stages have different activation scales.",
        "Do not interpret these metrics as causal attribution.",
        "No retraining or sealed-test evaluation performed.",
        "",
    ])

    markdown = "\n".join(lines)

    (args.output_dir / "decoder_layers.md").write_text(
        markdown, encoding="utf-8"
    )

    print(markdown, flush=True)
    print("DECODER_LAYER_AUDIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
