"""Controlled CASE-V2 B2 decoder-depth ablation.

Only structural change: Transformer decoder layers 4 -> 2.
Transformer encoder stays at 4. Original MSE-only training
objective and full-validation checkpoint selection are reused.

Default: read-only CPU preflight.
--smoke: one GPU training batch and one validation batch; no checkpoint.
--train: three complete matched-schedule epochs, independent run.
No sealed CASE subjects are accessed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
from training.train_case_v1_v2_controlled_b2 import (
    build_loaders,
    construct_config,
)
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.train_case_four_method_cv import (
    check_model_no_history,
    check_registration,
)
from utils.seed import set_seed


EXPECTED_BASELINE_PARAMETERS = 8123204


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TwoLayerDecoderCaseV2B2(CaseV2B2):
    """Prune decoder layers 3-4 before constructing the optimizer."""

    def __init__(self, config):
        super().__init__(config)

        temporal = self.temporal_model
        decoder = temporal.decoder

        require(
            isinstance(decoder, nn.TransformerDecoder),
            "Unexpected temporal decoder class",
        )
        require(
            len(decoder.layers) == 4,
            "Expected original four-layer decoder",
        )
        require(
            len(temporal.encoder.layers) == 4,
            "Transformer encoder depth must remain four",
        )
        require(
            tuple(temporal.query_tokens.shape) ==
            (20, int(self.transformer_dim)),
            "Forecast query shape changed",
        )

        removed_layers = list(decoder.layers)[2:]
        self.removed_parameter_count = sum(
            p.numel()
            for layer in removed_layers
            for p in layer.parameters()
        )

        # Only the first two decoder layers remain registered.
        decoder.layers = nn.ModuleList(list(decoder.layers)[:2])

        require(
            len(decoder.layers) == 2,
            "Failed to isolate the two-layer decoder",
        )
        require(
            len(temporal.encoder.layers) == 4,
            "Encoder unexpectedly modified",
        )

        actual = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        require(
            actual + self.removed_parameter_count ==
            EXPECTED_BASELINE_PARAMETERS,
            "Parameter-count accounting failed",
        )


def verify_contract(args):
    require(
        args.batch_size == 8 and args.seed == 42,
        "Expected batch size 8 and seed 42",
    )
    require(
        args.preflight.is_file()
        and args.baseline_run.is_dir(),
        "Missing Gate A or baseline run",
    )

    gate = read(args.preflight)
    baseline = read(args.baseline_run / "summary.json")
    protocol = read(args.baseline_run / "protocol.json")
    baseline_cfg = read(args.baseline_run / "config_used.json")

    require(gate["status"] == "PASS", "Gate A did not pass")
    require(
        gate["sealed_test_accessed"] is False,
        "Gate A sealed-test isolation not verified",
    )
    require(
        (gate["epochs"], gate["batch_size"], gate["seed"])
        == (3, 8, 42),
        "Gate A training contract changed",
    )
    require(
        gate["splits"]["train"]["matched_windows"] == 28400
        and gate["splits"]["validation"]["matched_windows"] == 7100,
        "Matched-window contract changed",
    )

    for split in ("train", "validation"):
        for prefix, manifest in (
            (
                "v1",
                args.v1_fold / "manifests"
                / f"{split}_manifest.csv",
            ),
            (
                "v2",
                args.v2_root / "processed_v2" / "manifests"
                / f"fold1_{split}.csv",
            ),
        ):
            require(
                sha(manifest) ==
                gate["splits"][split][
                    f"{prefix}_manifest_sha256"
                ],
                f"{prefix}/{split}: manifest identity changed",
            )

    require(
        baseline["status"] == "CONTROLLED_TRAINING_COMPLETE",
        "Controlled V2 baseline is not complete",
    )
    require(
        baseline["model"] == protocol["model"] == "v2",
        "Incorrect comparison baseline",
    )
    require(
        baseline["fold"] == protocol["fold"] == 1
        and baseline["completed_epochs"] == 3,
        "Incorrect baseline fold or epochs",
    )
    require(
        baseline["trainable_parameters"] ==
        protocol["trainable_parameters"] ==
        EXPECTED_BASELINE_PARAMETERS,
        "Baseline model size changed",
    )
    require(
        baseline["sealed_test_accessed"] is False
        and protocol["sealed_test_accessed"] is False,
        "Baseline test isolation not verified",
    )
    require(
        protocol["preflight_sha256"] == sha(args.preflight),
        "Baseline used a different Gate A",
    )
    require(
        protocol["data_identity"]["train_schedule_sha256"] == {
            k: v["sha256"]
            for k, v in gate["batch_schedules"].items()
            if k.isdigit()
        },
        "Controlled training schedules changed",
    )
    require(
        (args.baseline_run / "best.pt").is_file(),
        "Missing baseline checkpoint",
    )

    args.model = "v2"
    cfg = construct_config(args)

    # Before declaring the depth ablation, reproduce the
    # original complete controlled V2 configuration.
    require(
        cfg == baseline_cfg,
        "Constructed baseline config differs from actual baseline",
    )
    require(
        cfg["loss"]["method"] == "mse_only",
        "Original MSE objective was changed",
    )
    require(
        cfg["history"]["enabled"] is False
        and cfg["history_encoder"]["enabled"] is False,
        "Ground-truth emotion history must remain disabled",
    )

    cfg = copy.deepcopy(cfg)
    cfg["experiment"]["name"] = (
        "case_v2_b2_decoder_depth_2_fold01"
    )
    cfg["experiment"]["description"] = (
        "Four-layer encoder, two-layer decoder, "
        "original controlled MSE-only objective"
    )
    cfg["decoder_depth_ablation"] = {
        "encoder_layers": 4,
        "decoder_layers_baseline": 4,
        "decoder_layers_intervention": 2,
        "loss": "mse_only",
        "baseline_checkpoint_sha256":
            sha(args.baseline_run / "best.pt"),
    }

    return cfg, gate, baseline


def build_experiment(args, cfg, gate):
    set_seed(seed=args.seed, deterministic=True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    train_loader, val_loader, identity = build_loaders(
        "v2", args, gate
    )
    require(
        identity["train"]["windows"] == 28400
        and identity["validation"]["windows"] == 7100,
        "Incorrect matched-window coverage",
    )
    require(
        len(train_loader) ==
        gate["batch_schedules"]["1"]["batches"],
        "Training batch count mismatch",
    )
    require(
        len(val_loader) == 888,
        "Validation must use all 888 batches",
    )

    ns = to_namespace(cfg)
    model = TwoLayerDecoderCaseV2B2(ns).to("cuda")
    check_model_no_history(model)

    optimizer = build_optimizer(model, ns)
    check_registration(model, optimizer)
    scheduler = build_scheduler(optimizer, ns)

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    return (
        model, optimizer, scheduler,
        train_loader, val_loader,
        identity, parameter_count,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--train", action="store_true")

    parser.add_argument("--v1-fold", type=Path, required=True)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg, gate, baseline = verify_contract(args)

    print(
        "DEPTH CONTRACT PASS: baseline MSE="
        f"{baseline['best_validation_combined_mse']:.6f}",
        flush=True,
    )

    if not args.smoke and not args.train:
        # A CPU construction confirms registration and counts.
        model = TwoLayerDecoderCaseV2B2(to_namespace(cfg))
        count = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        print(json.dumps({
            "status": "DECODER_DEPTH_PREFLIGHT_PASS",
            "encoder_layers": len(
                model.temporal_model.encoder.layers
            ),
            "decoder_layers": len(
                model.temporal_model.decoder.layers
            ),
            "baseline_parameters": EXPECTED_BASELINE_PARAMETERS,
            "removed_parameters":
                model.removed_parameter_count,
            "new_parameters": count,
            "training_started": False,
            "checkpoints_created": False,
            "sealed_test_accessed": False,
        }, indent=2), flush=True)
        return

    require(torch.cuda.is_available(), "CUDA allocation required")

    (
        model, optimizer, scheduler,
        train_loader, val_loader, identity, parameters,
    ) = build_experiment(args, cfg, gate)

    ns = to_namespace(cfg)

    if args.smoke:
        trainer = GlobalMSETrainer(
            model=model,
            optimizer=optimizer,
            scheduler=None,
            device=torch.device("cuda"),
            patience=3,
            save_path=None,
            use_tqdm=False,
            gradient_clip=0.5,
            max_train_batches=1,
            max_val_batches=1,
        )

        train_metrics = trainer.train_one_epoch(
            train_loader, 1, 1
        )
        val_metrics = trainer.eval_one_epoch(
            val_loader, 1, 1
        )

        require(
            val_metrics["validation_batches"] == 1,
            "GPU smoke validation count changed",
        )

        print(json.dumps({
            "status": "DECODER_DEPTH_SMOKE_PASS",
            "train": train_metrics,
            "validation_combined_mse": val_metrics["loss"],
            "trainable_parameters": parameters,
            "scientific_evaluation": False,
            "checkpoints_created": False,
            "sealed_test_accessed": False,
        }, indent=2, allow_nan=False), flush=True)
        return

    run = (
        args.output_root / "fold_01" /
        datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )
    run.mkdir(parents=True, exist_ok=False)

    provenance = {
        "status": "DECODER_DEPTH_TRAINING_STARTED",
        "fold": 1,
        "seed": args.seed,
        "epochs": 3,
        "batch_size": args.batch_size,
        "encoder_layers": 4,
        "decoder_layers": 2,
        "trainable_parameters": parameters,
        "baseline_trainable_parameters":
            EXPECTED_BASELINE_PARAMETERS,
        "removed_decoder_parameters":
            model.removed_parameter_count,
        "training_subjects": list(range(6, 26)),
        "validation_subjects": list(range(1, 6)),
        "train_windows": 28400,
        "validation_windows": 7100,
        "data_identity": identity,
        "gate_a_sha256": sha(args.preflight),
        "baseline_checkpoint_sha256":
            sha(args.baseline_run / "best.pt"),
        "baseline_validation_combined_mse":
            baseline["best_validation_combined_mse"],
        "loss": "original_MSE_only",
        "checkpoint_selection":
            "minimum original four-channel full-validation MSE",
        "source_sha256": {
            name: sha(name)
            for name in (
                "training/train_case_v2_b2_decoder_depth.py",
                "training/train_case_v1_v2_controlled_b2.py",
                "training/train_case_b2_fixed_mse_safe.py",
                "models/wrappers/case_v2_b2.py",
                "models/temporal/transformer_ed.py",
            )
        },
        "sealed_test_accessed": False,
    }

    (run / "config_used.json").write_text(
        json.dumps(cfg, indent=2) + "\n"
    )
    (run / "protocol.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    trainer = GlobalMSETrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cuda"),
        patience=ns.training.patience,
        save_path=str(run / "best.pt"),
        use_tqdm=False,
        gradient_clip=0.5,
        max_train_batches=None,
        max_val_batches=None,
    )

    print(
        f"START DEPTH TRAINING: parameters={parameters} "
        f"run={run}",
        flush=True,
    )

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=3,
    )

    require(
        len(history) == 3
        and train_loader.batch_sampler.epoch == 3,
        "Incomplete three-epoch training schedule",
    )
    require((run / "best.pt").is_file(),
            "No selected checkpoint created")

    for item in history:
        require(
            item["val"]["validation_batches"] == len(val_loader),
            "Truncated validation",
        )
        require(
            math.isfinite(item["val"]["loss"]),
            "Nonfinite validation MSE",
        )

    best = min(history, key=lambda x: x["val"]["loss"])

    summary = {
        "status": "DECODER_DEPTH_TRAINING_COMPLETE",
        "fold": 1,
        "completed_epochs": 3,
        "best_epoch": best["epoch"],
        "best_validation_combined_mse": best["val"]["loss"],
        "best_validation_metrics": best["val"]["metrics"],
        "baseline_validation_combined_mse":
            baseline["best_validation_combined_mse"],
        "encoder_layers": 4,
        "decoder_layers": 2,
        "trainable_parameters": parameters,
        "train_windows": 28400,
        "validation_windows": 7100,
        "history_label_input_enabled": False,
        "test_set_accessed": False,
    }

    (run / "history_final.json").write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n"
    )
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )

    print(json.dumps(summary, indent=2), flush=True)
    print("DECODER_DEPTH_TRAINING_COMPLETE", run, flush=True)


if __name__ == "__main__":
    main()
