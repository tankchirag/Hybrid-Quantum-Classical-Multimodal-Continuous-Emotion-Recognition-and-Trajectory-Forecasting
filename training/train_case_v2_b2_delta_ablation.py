"""CASE-V2 B2 Fold-1: absolute-MSE plus adjacent-step delta-loss ablation.

Reuses the original B2 model and GlobalMSETrainer. Checkpoint selection,
validation metrics and all non-loss training settings remain unchanged.

Default is read-only preflight. --smoke performs one optimizer step without
checkpoint. --train performs full three-epoch training with new checkpoints.
Never accesses CASE subjects 26-30.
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
import torch.nn.functional as F

from training.train_case_b2_fixed_mse_safe import (
    MSEMultiTaskLoss,
    GlobalMSETrainer,
)
from training.train_case_v1_v2_controlled_b2 import (
    build_loaders,
    construct_config,
)

LABELS = ("valence", "arousal")
EXPECTED_PARAMS = 8123204


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class AdjacentDeltaMultiTaskLoss(MSEMultiTaskLoss):
    """Existing absolute-VA loss + weighted adjacent-step difference MSE."""

    def __init__(self, lambda_delta=1.0):
        super().__init__(rec_weight=1.0, fore_weight=1.0)
        if not math.isfinite(lambda_delta) or lambda_delta < 0:
            raise ValueError("lambda_delta must be finite and >= 0")
        self.lambda_delta = float(lambda_delta)
        self.reset_epoch()

    def reset_epoch(self):
        self.delta_sum = 0.0
        self.delta_calls = 0

    def forward(self, outputs, recognition_targets, forecast_targets):
        base = super().forward(
            outputs, recognition_targets, forecast_targets
        )

        delta = torch.zeros_like(base["total_loss"])

        for label in LABELS:
            pred = outputs["forecasting"]["continuous"][label]
            target = forecast_targets["continuous"][label]

            if pred.shape != target.shape or pred.ndim != 2:
                raise ValueError(
                    f"{label}: expected matching [batch,horizon] tensors"
                )
            if pred.shape[1] != 20:
                raise ValueError(
                    f"{label}: CASE forecast horizon must equal 20"
                )
            if not torch.isfinite(pred).all():
                raise FloatingPointError(f"Nonfinite {label} forecast")
            if not torch.isfinite(target).all():
                raise FloatingPointError(f"Nonfinite {label} target")

            pred_change = pred[:, 1:] - pred[:, :-1]
            true_change = target[:, 1:] - target[:, :-1]

            delta = delta + F.mse_loss(pred_change, true_change)

        total = base["total_loss"] + self.lambda_delta * delta
        if not torch.isfinite(total).all():
            raise FloatingPointError("Nonfinite trajectory-aware objective")

        # Diagnostic only, never retains a computation graph.
        self.delta_sum += float(delta.detach().item())
        self.delta_calls += 1

        return {
            **base,
            "total_loss": total,
            "trajectory_delta_loss": delta,
            "weighted_trajectory_delta_loss":
                self.lambda_delta * delta,
        }


class DeltaGlobalMSETrainer(GlobalMSETrainer):
    """Keep GlobalMSETrainer's stability checks and validation unchanged."""

    def __init__(self, *args, lambda_delta=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = AdjacentDeltaMultiTaskLoss(lambda_delta)

    def train_one_epoch(self, train_loader, epoch, total_epochs):
        self.loss_fn.reset_epoch()
        result = super().train_one_epoch(
            train_loader, epoch, total_epochs
        )
        count = self.loss_fn.delta_calls
        require(count > 0, "No delta-loss evaluations during training")
        mean_delta = self.loss_fn.delta_sum / count
        result["trajectory_delta_loss"] = mean_delta
        result["weighted_trajectory_delta_loss"] = (
            mean_delta * self.loss_fn.lambda_delta
        )
        print(
            f"DELTA EPOCH {epoch}: raw={mean_delta:.8f} "
            f"weighted={result['weighted_trajectory_delta_loss']:.8f}",
            flush=True,
        )
        return result


def verify_contract(args, baseline, gate):
    require(gate["status"] == "PASS", "Gate A did not pass")
    require(gate["sealed_test_accessed"] is False,
            "Gate A test isolation unverified")

    require(
        (gate["epochs"], gate["batch_size"], gate["seed"])
        == (3, 8, 42),
        "Incorrect fixed training protocol",
    )
    require(
        gate["splits"]["train"]["matched_windows"] == 28400
        and gate["splits"]["validation"]["matched_windows"] == 7100,
        "Incorrect dataset coverage",
    )

    for split in ("train", "validation"):
        for prefix, path in (
            ("v1", args.v1_fold / "manifests"
             / f"{split}_manifest.csv"),
            ("v2", args.v2_root / "processed_v2" / "manifests"
             / f"fold1_{split}.csv"),
        ):
            require(
                sha(path) ==
                gate["splits"][split][f"{prefix}_manifest_sha256"],
                f"{prefix} {split} manifest changed",
            )

    summary = read(baseline / "summary.json")
    protocol = read(baseline / "protocol.json")
    baseline_cfg = read(baseline / "config_used.json")

    require(summary["status"] == "CONTROLLED_TRAINING_COMPLETE",
            "Baseline training not complete")
    require(summary["model"] == protocol["model"] == "v2",
            "Baseline is not the controlled V2 model")
    require(summary["fold"] == protocol["fold"] == 1,
            "Wrong baseline fold")
    require(summary["completed_epochs"] == 3,
            "Baseline did not complete three epochs")
    require(summary["trainable_parameters"] ==
            protocol["trainable_parameters"] == EXPECTED_PARAMS,
            "Baseline parameter-count mismatch")
    require(
        summary["sealed_test_accessed"] is False and
        protocol["sealed_test_accessed"] is False,
        "Baseline test isolation unverified",
    )
    require(
        protocol["preflight_sha256"] == sha(args.preflight),
        "Baseline was trained using a different preflight",
    )
    require(
        protocol["data_identity"]["train_schedule_sha256"] ==
        {
            k: v["sha256"]
            for k, v in gate["batch_schedules"].items()
            if k.isdigit()
        },
        "Baseline training schedules differ",
    )

    cfg = construct_config(args)

    # Everything except experiment name and the additional
    # trajectory loss must match the completed controlled baseline.
    controlled_fields = (
        "dataset", "modalities", "model", "recognition",
        "forecasting", "history", "history_encoder",
        "recognition_head", "forecast_head", "training",
        "optimizer", "scheduler", "runtime",
        "validation_selection",
    )

    for field in controlled_fields:
        require(
            cfg[field] == baseline_cfg[field],
            f"Baseline configuration differs: {field}",
        )

    require(
        baseline_cfg["loss"]["method"] == "mse_only",
        "Baseline did not use absolute-MSE-only loss",
    )
    require(
        baseline_cfg["history"]["enabled"] is False,
        "Ground-truth emotion history was enabled",
    )
    require(
        (baseline / "best.pt").is_file(),
        "Missing controlled baseline checkpoint",
    )

    cfg["experiment"]["name"] = "case_v2_b2_delta_loss_fold1"
    cfg["experiment"]["description"] = (
        "Controlled V2 B2 adjacent-step delta supervision, "
        "absolute-MSE validation checkpoint selection"
    )
    cfg["loss"]["method"] = "mse_plus_adjacent_delta"
    cfg["loss"]["lambda_delta"] = args.lambda_delta

    return cfg, summary


def build_experiment(args, cfg, gate):
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.base_training_script import to_namespace
    from training.optimizer import build_optimizer
    from training.scheduler import build_scheduler
    from training.train_case_four_method_cv import (
        check_model_no_history,
        check_registration,
    )
    from utils.seed import set_seed

    set_seed(seed=args.seed, deterministic=True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    train, val, identity = build_loaders("v2", args, gate)
    require(
        identity["train"]["windows"] == 28400
        and identity["validation"]["windows"] == 7100,
        "Incomplete matched dataset",
    )
    require(
        len(train.batch_sampler) ==
        gate["batch_schedules"]["1"]["batches"],
        "Training batch count mismatch",
    )
    require(len(val) == 888,
            "Validation batch count mismatch")

    ns = to_namespace(cfg)
    model = CaseV2B2(ns).to("cuda")
    check_model_no_history(model)

    parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    require(
        parameters == EXPECTED_PARAMS,
        "Model architecture/parameter count changed",
    )

    optimizer = build_optimizer(model, ns)
    check_registration(model, optimizer)
    scheduler = build_scheduler(optimizer, ns)

    return model, optimizer, scheduler, train, val, identity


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
    parser.add_argument("--lambda-delta", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.model = "v2"  # Required by the shared config builder.

    require(args.lambda_delta == 1.0,
            "This pilot is preregistered for lambda_delta=1.0")
    require(args.batch_size == 8 and args.seed == 42,
            "Incorrect batch size or seed")
    require(args.baseline_run.is_dir(), "Baseline run missing")
    require(args.preflight.is_file(), "Gate A report missing")

    gate = read(args.preflight)
    cfg, baseline_summary = verify_contract(
        args, args.baseline_run, gate
    )

    print(
        "DELTA CONTRACT PASS: baseline combined MSE="
        f"{baseline_summary['best_validation_combined_mse']:.6f}",
        flush=True,
    )

    if not args.smoke and not args.train:
        print("PREFLIGHT PASS: no GPU, no training, no writes")
        return

    require(torch.cuda.is_available(), "CUDA allocation required")

    model, optimizer, scheduler, train, val, identity = (
        build_experiment(args, cfg, gate)
    )

    if args.smoke:
        trainer = DeltaGlobalMSETrainer(
            model=model,
            optimizer=optimizer,
            scheduler=None,
            lambda_delta=args.lambda_delta,
            device=torch.device("cuda"),
            patience=3,
            save_path=None,
            use_tqdm=False,
            gradient_clip=0.5,
            max_train_batches=1,
            max_val_batches=1,
        )
        train_result = trainer.train_one_epoch(train, 1, 1)
        val_result = trainer.eval_one_epoch(val, 1, 1)

        print(json.dumps({
            "status": "DELTA_SMOKE_PASS",
            "train": train_result,
            "validation": val_result,
            "checkpoints_created": False,
            "scientific_evaluation": False,
            "sealed_test_accessed": False,
        }, indent=2, allow_nan=False), flush=True)
        return

    run = (
        args.output_root / "fold_01" /
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    )
    run.mkdir(parents=True, exist_ok=False)

    provenance = {
        "status": "DELTA_TRAINING_STARTED",
        "fold": 1,
        "training_subjects": list(range(6, 26)),
        "validation_subjects": list(range(1, 6)),
        "train_windows": 28400,
        "validation_windows": 7100,
        "source_baseline_run": str(args.baseline_run.resolve()),
        "baseline_checkpoint_sha256":
            sha(args.baseline_run / "best.pt"),
        "gate_a_sha256": sha(args.preflight),
        "lambda_delta": args.lambda_delta,
        "loss_definition":
            "absolute 4-channel MSE + lambda times summed "
            "valence/arousal adjacent-step delta MSE",
        "checkpoint_selection":
            "minimum original four-channel global validation MSE",
        "same_batch_schedule_as_baseline": True,
        "data_identity": identity,
        "trainable_parameters": EXPECTED_PARAMS,
        "test_set_accessed": False,
        "source_sha256": {
            path: sha(path)
            for path in (
                "training/train_case_v2_b2_delta_ablation.py",
                "training/train_case_v1_v2_controlled_b2.py",
                "training/train_case_b2_fixed_mse_safe.py",
                "models/wrappers/case_v2_b2.py",
                "tools/diagnostics/preflight_case_v1_v2_controlled.py",
            )
        },
    }

    (run / "config_used.json").write_text(
        json.dumps(cfg, indent=2) + "\n"
    )
    (run / "protocol.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    from training.base_training_script import to_namespace
    ns = to_namespace(cfg)

    trainer = DeltaGlobalMSETrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        lambda_delta=args.lambda_delta,
        device=torch.device("cuda"),
        patience=ns.training.patience,
        save_path=str(run / "best.pt"),
        use_tqdm=False,
        gradient_clip=0.5,
        max_train_batches=None,
        max_val_batches=None,
    )

    print(f"START DELTA TRAINING: {run}", flush=True)

    history = trainer.fit(
        train_loader=train,
        val_loader=val,
        epochs=3,
    )

    require(len(history) == 3, "Incomplete three-epoch training")
    require(train.batch_sampler.epoch == 3,
            "Incorrect number of training schedules used")
    require((run / "best.pt").is_file(),
            "No selected checkpoint created")

    for item in history:
        require(
            item["val"]["validation_batches"] == len(val),
            "Truncated validation",
        )
        require(
            math.isfinite(item["train"]["trajectory_delta_loss"]),
            "Nonfinite delta-loss history",
        )

    best = min(history, key=lambda x: x["val"]["loss"])
    summary = {
        "status": "DELTA_TRAINING_COMPLETE",
        "fold": 1,
        "completed_epochs": 3,
        "best_epoch": best["epoch"],
        "best_validation_combined_mse": best["val"]["loss"],
        "best_validation_metrics": best["val"]["metrics"],
        "baseline_validation_combined_mse":
            baseline_summary["best_validation_combined_mse"],
        "lambda_delta": args.lambda_delta,
        "trainable_parameters": EXPECTED_PARAMS,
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
    print("DELTA_TRAINING_COMPLETE", run, flush=True)


if __name__ == "__main__":
    main()
