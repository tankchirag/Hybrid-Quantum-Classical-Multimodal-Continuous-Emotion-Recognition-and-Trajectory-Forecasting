"""Read-only V2 B2 decoder/head trajectory-variation audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from tools.diagnostics.evaluate_case_v2_b2_checkpoint import evaluate_split
from tools.diagnostics.evaluate_case_v2_delta_ablation import verify


LABELS = ("valence", "arousal")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class VariationStats:
    """Streaming RMS summaries, avoiding accumulation of model tensors."""

    def __init__(self):
        self.elements = 0
        self.adjacent_elements = 0
        self.endpoint_elements = 0
        self.channel_elements = 0
        self.square_sum = 0.0
        self.adjacent_square_sum = 0.0
        self.endpoint_square_sum = 0.0
        self.time_variance_sum = 0.0
        self.max_absolute = 0.0

    @torch.no_grad()
    def add(self, tensor):
        x = tensor.detach().double()

        if x.ndim == 2:
            x = x.unsqueeze(-1)

        require(x.ndim == 3, "Expected (B,H,D)")
        require(x.shape[1] == 20, "Expected 20 forecast steps")
        require(bool(torch.isfinite(x).all()), "Nonfinite tensor")

        adjacent = x[:, 1:] - x[:, :-1]
        endpoints = x[:, -1] - x[:, 0]
        time_var = x.var(dim=1, unbiased=False)

        self.elements += x.numel()
        self.adjacent_elements += adjacent.numel()
        self.endpoint_elements += endpoints.numel()
        self.channel_elements += time_var.numel()

        self.square_sum += float(x.square().sum().item())
        self.adjacent_square_sum += float(
            adjacent.square().sum().item()
        )
        self.endpoint_square_sum += float(
            endpoints.square().sum().item()
        )
        self.time_variance_sum += float(time_var.sum().item())
        self.max_absolute = max(
            self.max_absolute, float(x.abs().max().item())
        )

    def result(self):
        require(self.elements > 0, "Empty stage accumulator")

        rms = math.sqrt(self.square_sum / self.elements)
        time_sd = math.sqrt(
            self.time_variance_sum / self.channel_elements
        )
        adjacent = math.sqrt(
            self.adjacent_square_sum / self.adjacent_elements
        )
        endpoint = math.sqrt(
            self.endpoint_square_sum / self.endpoint_elements
        )

        return {
            "rms_activation": rms,
            "rms_within_horizon_sd": time_sd,
            "rms_adjacent_change": adjacent,
            "rms_first_last_change": endpoint,
            "relative_horizon_variation":
                time_sd / rms if rms > 0 else None,
            "max_absolute_activation": self.max_absolute,
        }


class CaptureDecoder(nn.Module):
    """Observe intermediate outputs without changing model predictions."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.stage_stats = {
            "decoder": VariationStats(),
            **{
                f"{label}_{stage}": VariationStats()
                for label in LABELS
                for stage in (
                    "linear_hidden",
                    "gelu_hidden",
                    "prediction",
                )
            },
        }
        self.windows = 0

    @torch.no_grad()
    def forward(self, batch):
        outputs = self.model(batch)
        decoder = outputs["decoder_outputs"]

        require(
            decoder.ndim == 3 and decoder.shape[1] == 20,
            "Unexpected decoder output shape",
        )

        self.stage_stats["decoder"].add(decoder)

        for label in LABELS:
            head = self.model.forecasting_head.continuous_heads[label]

            require(
                isinstance(head, nn.Sequential)
                and len(head) == 4
                and isinstance(head[0], nn.Linear)
                and isinstance(head[1], nn.GELU)
                and isinstance(head[2], nn.Dropout)
                and isinstance(head[3], nn.Linear),
                f"Unexpected forecasting head for {label}",
            )

            hidden_linear = head[0](decoder)
            hidden_gelu = head[1](hidden_linear)
            reconstructed = head[3](hidden_gelu).squeeze(-1)
            prediction = outputs["forecasting"]["continuous"][label]

            # Dropout is identity in eval mode.
            require(
                torch.allclose(
                    reconstructed, prediction,
                    rtol=1e-5, atol=1e-6,
                ),
                f"Head reconstruction differs for {label}",
            )

            self.stage_stats[f"{label}_linear_hidden"].add(
                hidden_linear
            )
            self.stage_stats[f"{label}_gelu_hidden"].add(
                hidden_gelu
            )
            self.stage_stats[f"{label}_prediction"].add(
                prediction
            )

        self.windows += decoder.shape[0]
        return outputs

    def summary(self):
        return {
            "windows": self.windows,
            "stages": {
                key: value.result()
                for key, value in self.stage_stats.items()
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "baseline-run", "delta-run", "dataset-root",
        "preflight", "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)

    args = parser.parse_args()

    require(not args.output_dir.exists(),
            "Refusing to overwrite an existing report")
    require(torch.cuda.is_available(), "CUDA allocation required")

    runs = verify(
        args.baseline_run,
        args.delta_run,
        args.preflight,
        args.dataset_root,
    )

    results = {}

    for name, run in (
        ("baseline", args.baseline_run),
        ("delta", args.delta_run),
    ):
        entry = runs[name]

        # Trusted, project-generated checkpoints only.
        checkpoint = torch.load(
            run / "best.pt",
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
            checkpoint["model_state_dict"], strict=True
        )
        model.to("cuda").eval()

        require(
            model.temporal_model.query_tokens.shape[0] == 20,
            "Expected 20 learned future queries",
        )

        queries = VariationStats()
        queries.add(
            model.temporal_model.query_tokens.unsqueeze(0)
        )

        wrapped = CaptureDecoder(model).to("cuda")
        evaluation = evaluate_split(
            wrapped,
            args.dataset_root,
            "validation",
            torch.device("cuda"),
            batch_size=8,
            max_batches=0,
        )

        require(
            evaluation["windows"] == 7100
            and not evaluation["partial"]
            and wrapped.windows == 7100,
            f"{name}: incomplete validation",
        )

        actual = evaluation["checkpoint_objective_mse"]
        expected = entry["summary"]["best_validation_combined_mse"]

        require(
            math.isclose(
                actual, expected, rel_tol=1e-4, abs_tol=1e-5
            ),
            f"{name}: checkpoint score mismatch",
        )

        results[name] = {
            "checkpoint_sha256": digest(run / "best.pt"),
            "checkpoint_best_epoch": int(
                entry["summary"]["best_epoch"]
            ),
            "validation_combined_mse": actual,
            "query_tokens": queries.result(),
            **wrapped.summary(),
        }

        print(
            f"{name.upper()} VERIFIED: "
            f"validation_MSE={actual:.6f}",
            flush=True,
        )

        del wrapped, model, checkpoint
        torch.cuda.empty_cache()

    output = {
        "status": "DECODER_COLLAPSE_AUDIT_COMPLETE",
        "scope": "CASE Fold-1 validation subjects 1-5",
        "windows": 7100,
        "results": results,
        "sealed_test_accessed": False,
        "limitations": [
            "Single fold and seed",
            "Variation magnitude is not forecasting accuracy",
            "Feature activation scales differ between layers",
            "Validation data used for checkpoint selection",
            "Full-recording physiological normalization is noncausal",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "decoder_collapse.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )

    lines = [
        "# CASE-V2 B2 — Decoder and forecasting-head variation",
        "",
        "7,100 validation windows; subjects 1–5.",
        "",
        "| Model | Stage | RMS horizon SD | RMS adjacent difference | Relative variation |",
        "|---|---|---:|---:|---:|",
    ]

    for name, report in results.items():
        stages = {
            "learned_queries": report["query_tokens"],
            **report["stages"],
        }
        for stage, stats in stages.items():
            ratio = stats["relative_horizon_variation"]
            lines.append(
                f"| {name} | {stage} | "
                f"{stats['rms_within_horizon_sd']:.8f} | "
                f"{stats['rms_adjacent_change']:.8f} | "
                f"{ratio:.8f} |"
            )

    lines.extend([
        "",
        "Values across layers have different units and scales.",
        "They describe representation variation, not predictive skill.",
        "Interpret alongside the earlier frozen-checkpoint change metrics.",
        "",
    ])

    markdown = "\n".join(lines)

    (args.output_dir / "decoder_collapse.md").write_text(
        markdown, encoding="utf-8"
    )

    print(markdown, flush=True)
    print("DECODER_COLLAPSE_AUDIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
