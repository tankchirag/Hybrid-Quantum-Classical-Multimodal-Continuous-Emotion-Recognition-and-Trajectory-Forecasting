"""CASE-V2 B2 recognition-only multitask ablation.

Original four-layer B2 model. No forecasting-loss gradients.
Recognition-only MSE for training and checkpoint selection.
Default: read-only preflight.
--smoke: one GPU train batch and one validation batch.
--train: three complete epochs with original schedules.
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
from torch import nn

from models.wrappers.case_v2_b2 import CaseV2B2
from training.base_training_script import to_namespace
from training.train_case_b2_fixed_mse_safe import (
    GlobalMSETrainer,
    RegressionMoments,
)
from training.train_case_v1_v2_controlled_b2 import (
    build_loaders,
    construct_config,
)
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler, step_scheduler
from training.train_case_four_method_cv import (
    check_model_no_history,
    check_registration,
)
from utils.seed import set_seed


EXPECTED_PARAMS = 8123204
LABELS = ("valence", "arousal")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class RecognitionOnlyLoss(nn.Module):
    """Only current valence/arousal MSE contributes gradients."""

    def forward(self, outputs, recognition_targets, forecast_targets):
        predictions = outputs["recognition"]["continuous"]
        targets = recognition_targets["continuous"]

        losses = []
        for label in LABELS:
            p = predictions[label]
            y = targets[label]

            require(
                p.shape == y.shape and p.ndim == 1,
                f"{label}: incorrect recognition shape",
            )
            require(
                bool(torch.isfinite(p).all())
                and bool(torch.isfinite(y).all()),
                f"{label}: nonfinite recognition/target",
            )
            losses.append(F.mse_loss(p, y))

        recognition = sum(losses)
        forecasting = torch.zeros_like(recognition)

        return {
            "total_loss": recognition,
            "recognition_loss": recognition,
            "forecasting_loss": forecasting,
        }


class RecognitionOnlyTrainer(GlobalMSETrainer):
    """Original train loop; select by full recognition validation MSE."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = RecognitionOnlyLoss()

    @torch.no_grad()
    def eval_one_epoch(self, val_loader, epoch, total_epochs):
        self.model.eval()

        stats = {
            task: {name: RegressionMoments() for name in LABELS}
            for task in ("recognition", "forecasting")
        }
        batches = 0

        for idx, batch in enumerate(val_loader):
            if (
                self.max_val_batches is not None
                and idx >= self.max_val_batches
            ):
                break

            batch = self._to_device(batch)
            outputs = self.model(batch)

            for task, target_key in (
                ("recognition", "recognition_targets"),
                ("forecasting", "forecast_targets"),
            ):
                for name in LABELS:
                    p = outputs[task]["continuous"][name]
                    y = batch[target_key]["continuous"][name]

                    require(
                        p.shape == y.shape,
                        f"{task}/{name}: shape mismatch",
                    )
                    require(
                        bool(torch.isfinite(p).all())
                        and bool(torch.isfinite(y).all()),
                        f"{task}/{name}: nonfinite validation",
                    )
                    stats[task][name].add(p, y)

            batches += 1

        require(batches > 0, "Empty validation")

        metrics = {
            task: {
                name: entry.metrics()
                for name, entry in targets.items()
            }
            for task, targets in stats.items()
        }

        rec_mse = sum(
            metrics["recognition"][name]["mse"]
            for name in LABELS
        )
        fore_mse = sum(
            metrics["forecasting"][name]["mse"]
            for name in LABELS
        )

        require(
            math.isfinite(rec_mse),
            "Nonfinite validation recognition MSE",
        )

        # Only recognition MSE controls scheduler and best checkpoint.
        step_scheduler(
            self.scheduler, validation_loss=rec_mse
        )

        if rec_mse < self.best_val_loss:
            self.best_val_loss = rec_mse
            self.wait = 0

            if self.save_path:
                self.save_checkpoint(
                    path=self.save_path,
                    epoch=epoch,
                    train_loss=None,
                    val_loss=rec_mse,
                )
        else:
            self.wait += 1

        print(
            f"RECOGNITION-ONLY VALIDATION epoch={epoch}: "
            f"batches={batches} "
            f"recognition_MSE={rec_mse:.8f} "
            f"forecast_diagnostic_MSE={fore_mse:.8f}",
            flush=True,
        )

        for name in LABELS:
            m = metrics["recognition"][name]
            print(
                f" recognition/{name}: "
                f"MSE={m['mse']:.8f} CCC={m['ccc']:.6f}",
                flush=True,
            )

        return {
            "loss": rec_mse,
            "recognition_loss": rec_mse,
            "forecasting_loss": fore_mse,
            "combined_diagnostic_mse": rec_mse + fore_mse,
            "metrics": metrics,
            "validation_batches": batches,
            "checkpoint_objective": "recognition_only_mse",
            "recognition_head_trained": True,
            "forecasting_head_supervised": False,
        }


def verify_contract(args):
    require(
        args.batch_size == 8 and args.seed == 42,
        "Expected batch size 8, seed 42",
    )
    require(
        args.preflight.is_file()
        and args.baseline_run.is_dir(),
        "Missing preflight or controlled baseline",
    )

    gate = read(args.preflight)
    baseline = read(args.baseline_run / "summary.json")
    protocol = read(args.baseline_run / "protocol.json")
    baseline_cfg = read(args.baseline_run / "config_used.json")

    require(gate["status"] == "PASS", "Gate A failure")
    require(
        gate["sealed_test_accessed"] is False,
        "Sealed-test isolation not verified",
    )
    require(
        (gate["epochs"], gate["batch_size"], gate["seed"])
        == (3, 8, 42),
        "Preflight protocol mismatch",
    )

    for split, expected_count in (
        ("train", 28400),
        ("validation", 7100),
    ):
        require(
            gate["splits"][split]["matched_windows"]
            == expected_count,
            "Incorrect matched windows",
        )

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
                f"{prefix}/{split}: manifest changed",
            )

    require(
        baseline["status"] == "CONTROLLED_TRAINING_COMPLETE"
        and baseline["model"] == "v2"
        and baseline["fold"] == 1
        and baseline["completed_epochs"] == 3,
        "Incorrect controlled baseline",
    )
    require(
        baseline["trainable_parameters"] == EXPECTED_PARAMS,
        "Baseline parameter count mismatch",
    )
    require(
        baseline["sealed_test_accessed"] is False
        and protocol["sealed_test_accessed"] is False,
        "Baseline test isolation violated",
    )
    require(
        protocol["preflight_sha256"] == sha(args.preflight),
        "Baseline preflight mismatch",
    )
    require(
        protocol["data_identity"]["train_schedule_sha256"]
        == {
            k: v["sha256"]
            for k, v in gate["batch_schedules"].items()
            if k.isdigit()
        },
        "Training schedules changed",
    )
    require(
        (args.baseline_run / "best.pt").is_file(),
        "Baseline checkpoint missing",
    )

    args.model = "v2"
    cfg = construct_config(args)

    require(
        cfg == baseline_cfg,
        "Original baseline config changed",
    )
    require(
        cfg["loss"]["method"] == "mse_only",
        "Unexpected original loss",
    )
    require(
        cfg["history"]["enabled"] is False
        and cfg["history_encoder"]["enabled"] is False,
        "History labels must remain disabled",
    )

    cfg = copy.deepcopy(cfg)
    cfg["experiment"]["name"] = "case_v2_recognition_only_fold01"
    cfg["experiment"]["description"] = (
        "Original four-layer V2 B2, recognition-only MSE "
        "training and recognition-only checkpoint selection"
    )
    cfg["loss"]["method"] = "recognition_only_mse"

    return cfg, gate, baseline


def build_experiment(args, cfg, gate):
    set_seed(seed=args.seed, deterministic=True)
    torch.use_deterministic_algorithms(
        True, warn_only=True
    )

    train, val, identity = build_loaders(
        "v2", args, gate
    )

    require(
        identity["train"]["windows"] == 28400
        and identity["validation"]["windows"] == 7100,
        "Incomplete Fold-1 data",
    )
    require(
        len(train) == 3620 and len(val) == 888,
        "Incorrect batch count",
    )

    ns = to_namespace(cfg)
    model = CaseV2B2(ns).to("cuda")
    check_model_no_history(model)

    count = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    require(
        count == EXPECTED_PARAMS,
        "Four-layer architecture unexpectedly changed",
    )

    optimizer = build_optimizer(model, ns)
    check_registration(model, optimizer)
    scheduler = build_scheduler(optimizer, ns)

    return model, optimizer, scheduler, train, val, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--train", action="store_true")

    for name in (
        "v1-fold", "v2-root", "preflight",
        "baseline-run", "output-root",
    ):
        parser.add_argument(
            "--" + name, type=Path, required=True
        )

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg, gate, baseline = verify_contract(args)

    print(
        "FORECAST-ONLY CONTRACT PASS: "
        f"baseline_combined_MSE="
        f"{baseline['best_validation_combined_mse']:.6f}",
        flush=True,
    )

    if not args.smoke and not args.train:
        # CPU-only structural validation; no data training.
        model = CaseV2B2(to_namespace(cfg))

        require(
            len(model.temporal_model.encoder.layers) == 4
            and len(model.temporal_model.decoder.layers) == 4,
            "Unexpected Transformer architecture",
        )

        require(
            sum(p.numel() for p in model.parameters())
            == EXPECTED_PARAMS,
            "Unexpected model parameter count",
        )

        print(json.dumps({
            "status": "RECOGNITION_ONLY_PREFLIGHT_PASS",
            "model_parameters": EXPECTED_PARAMS,
            "encoder_layers": 4,
            "decoder_layers": 4,
            "recognition_loss_weight": 1.0,
            "forecasting_loss_weight": 0.0,
            "checkpoint_selection": "recognition_mse",
            "training_started": False,
            "sealed_test_accessed": False,
        }, indent=2), flush=True)
        return

    require(
        torch.cuda.is_available(),
        "GPU required for smoke/train",
    )

    (
        model, optimizer, scheduler,
        train, val, identity,
    ) = build_experiment(args, cfg, gate)

    ns = to_namespace(cfg)

    trainer = RecognitionOnlyTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler if args.train else None,
        device=torch.device("cuda"),
        patience=ns.training.patience,
        save_path=None,
        use_tqdm=False,
        gradient_clip=0.5,
        max_train_batches=None if args.train else 1,
        max_val_batches=None if args.train else 1,
    )

    if args.smoke:
        training = trainer.train_one_epoch(
            train, 1, 1
        )
        validation = trainer.eval_one_epoch(
            val, 1, 1
        )

        require(
            validation["validation_batches"] == 1,
            "Smoke batch count mismatch",
        )

        print(json.dumps({
            "status": "RECOGNITION_ONLY_SMOKE_PASS",
            "training_loss": training["loss"],
            "validation_recognition_mse": validation["loss"],
            "recognition_trained": True,
            "checkpoint_created": False,
            "scientific_evaluation": False,
            "sealed_test_accessed": False,
        }, indent=2, allow_nan=False), flush=True)
        return

    run = (
        args.output_root / "fold_01"
        / datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )
    run.mkdir(parents=True, exist_ok=False)
    trainer.save_path = str(run / "best.pt")

    provenance = {
        "status": "RECOGNITION_ONLY_TRAINING_STARTED",
        "fold": 1,
        "seed": 42,
        "epochs": 3,
        "batch_size": 8,
        "trainable_parameters": EXPECTED_PARAMS,
        "training_subjects": list(range(6, 26)),
        "validation_subjects": list(range(1, 6)),
        "train_windows": 28400,
        "validation_windows": 7100,
        "data_identity": identity,
        "loss": "recognition_valence_mse_plus_arousal_mse",
        "recognition_loss_contributes_gradients": True,
        "recognition_head_supervised": True,
        "forecasting_head_supervised": False,
        "checkpoint_selection": "minimum_full_validation_recognition_mse",
        "baseline_checkpoint_sha256":
            sha(args.baseline_run / "best.pt"),
        "gate_a_sha256": sha(args.preflight),
        "source_sha256": {
            filename: sha(filename)
            for filename in (
                "training/train_case_v2_recognition_only.py",
                "training/train_case_v1_v2_controlled_b2.py",
                "training/train_case_b2_fixed_mse_safe.py",
                "models/wrappers/case_v2_b2.py",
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

    history = trainer.fit(
        train_loader=train,
        val_loader=val,
        epochs=3,
    )

    require(
        len(history) == 3
        and train.batch_sampler.epoch == 3,
        "Incomplete controlled training",
    )
    require(
        (run / "best.pt").is_file(),
        "Missing selected checkpoint",
    )
    require(
        all(
            item["val"]["validation_batches"] == 888
            for item in history
        ),
        "Incomplete validation coverage",
    )

    best = min(
        history, key=lambda x: x["val"]["loss"]
    )

    summary = {
        "status": "RECOGNITION_ONLY_TRAINING_COMPLETE",
        "fold": 1,
        "completed_epochs": 3,
        "best_epoch": best["epoch"],
        "best_validation_recognition_mse":
            best["val"]["recognition_loss"],
        "best_validation_metrics":
            best["val"]["metrics"]["recognition"],
        "trainable_parameters": EXPECTED_PARAMS,
        "matched_training_windows": 28400,
        "matched_validation_windows": 7100,
        "recognition_head_supervised": True,
        "forecasting_head_supervised": False,
        "sealed_test_accessed": False,
    }

    (run / "history_final.json").write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n"
    )
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )

    print(json.dumps(summary, indent=2), flush=True)
    print("RECOGNITION_ONLY_TRAINING_COMPLETE", run, flush=True)


if __name__ == "__main__":
    main()
