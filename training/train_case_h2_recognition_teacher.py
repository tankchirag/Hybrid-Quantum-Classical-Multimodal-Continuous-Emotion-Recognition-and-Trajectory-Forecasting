"""CASE H2: budget-limited, recognition-only B2 teacher.

Fresh FixedNoHistoryB2 initialization. Seven-epoch maximum.
Subject-disjoint CASE Fold 1. No historical VA inputs.
Validation checkpoint selection is recognition MSE only.

Does not modify prior checkpoints or touch sealed test data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from training.base_training_script import (
    build_dataloaders, to_namespace,
)
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler, step_scheduler
from training.train_case_b2_fixed_mse_safe import (
    GlobalMSETrainer, MSEMultiTaskLoss, RegressionMoments,
)
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.train_case_b2_grouped_cv import verify_fold
from utils.seed import set_seed


MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)
REFERENCE = Path(
    "runs/case_four_method_cv/b2/fold_01/"
    "20261128_121138_003033"
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RecognitionTeacherTrainer(GlobalMSETrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = MSEMultiTaskLoss(
            rec_weight=1.0,
            fore_weight=0.0,
        )

    @torch.no_grad()
    def eval_one_epoch(self, loader, epoch, total_epochs):
        self.model.eval()

        stats = {
            task: {
                label: RegressionMoments()
                for label in ("valence", "arousal")
            }
            for task in ("recognition", "forecasting")
        }

        batches = 0

        for batch in loader:
            batch = self._to_device(batch)
            outputs = self.model(batch)

            for task, target_key in (
                ("recognition", "recognition_targets"),
                ("forecasting", "forecast_targets"),
            ):
                for label in ("valence", "arousal"):
                    pred = outputs[task]["continuous"][label]
                    target = batch[target_key]["continuous"][label]

                    if pred.shape != target.shape:
                        raise RuntimeError(
                            f"{task}/{label} shape mismatch"
                        )

                    if not torch.isfinite(pred).all():
                        raise FloatingPointError(
                            f"Nonfinite {task}/{label} output"
                        )

                    if not torch.isfinite(target).all():
                        raise FloatingPointError(
                            f"Nonfinite {task}/{label} target"
                        )

                    stats[task][label].add(pred, target)

            batches += 1

        if batches == 0:
            raise RuntimeError("Empty validation loader")

        metrics = {
            task: {
                label: moments.metrics()
                for label, moments in entries.items()
            }
            for task, entries in stats.items()
        }

        rec_mse = sum(
            metrics["recognition"][label]["mse"]
            for label in ("valence", "arousal")
        )

        fore_mse = sum(
            metrics["forecasting"][label]["mse"]
            for label in ("valence", "arousal")
        )

        if not math.isfinite(rec_mse):
            raise FloatingPointError("Nonfinite recognition MSE")

        # The scheduler and checkpoint must both use
        # the recognition-only objective.
        step_scheduler(
            self.scheduler,
            validation_loss=rec_mse,
        )

        improved = rec_mse < self.best_val_loss - 1e-8

        if improved:
            self.best_val_loss = rec_mse
            self.wait = 0

            self.save_checkpoint(
                path=self.save_path,
                epoch=epoch,
                train_loss=None,
                val_loss=rec_mse,
            )
        else:
            self.wait += 1

        print(
            f"VALIDATION epoch={epoch} "
            f"recognition_MSE={rec_mse:.8f} "
            f"forecast_MSE_diagnostic={fore_mse:.8f} "
            f"best={self.best_val_loss:.8f} "
            f"wait={self.wait}",
            flush=True,
        )

        for label in ("valence", "arousal"):
            item = metrics["recognition"][label]
            print(
                f"  {label}: "
                f"MSE={item['mse']:.6f} "
                f"CCC={item['ccc']:.4f} "
                f"pred_std={item['prediction_std']:.4f}",
                flush=True,
            )

        return {
            "loss": rec_mse,
            "recognition_loss": rec_mse,
            "forecasting_loss": fore_mse,
            "metrics": metrics,
            "validation_batches": batches,
            "improved": improved,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--reference-run", type=Path, default=REFERENCE
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_h2_recognition_teacher"),
    )
    args = parser.parse_args()

    if not 3 <= args.min_epochs <= args.epochs <= 7:
        parser.error("Expected 3 <= min-epochs <= epochs <= 7")

    if args.patience < 1 or args.batch_size < 1:
        parser.error("Invalid patience or batch size")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; use GPU SLURM")

    info = verify_fold(MANIFEST, 1)

    reference = args.reference_run.resolve(strict=True)
    config_path = reference / "config_used.json"
    protocol_path = reference / "protocol.json"

    cfg = json.loads(config_path.read_text())
    protocol = json.loads(protocol_path.read_text())

    if protocol.get("model_class") != "FixedNoHistoryB2":
        raise RuntimeError("Reference is not FixedNoHistoryB2")

    if protocol.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid reference provenance")

    if protocol.get("fold_info", {}).get(
        "training_subject_ids"
    ) != info["training_subject_ids"]:
        raise RuntimeError("Reference training subjects differ")

    if protocol.get("fold_info", {}).get(
        "validation_subject_ids"
    ) != info["validation_subject_ids"]:
        raise RuntimeError("Reference validation subjects differ")

    if Path(cfg["dataset"]["root_dir"]).resolve() != (
        Path(info["fold_root"]).resolve()
    ):
        raise RuntimeError("Reference dataset root differs")

    if cfg["history"]["enabled"] is not False:
        raise RuntimeError("Historical labels must be disabled")

    if cfg["history_encoder"]["enabled"] is not False:
        raise RuntimeError("History encoder must be disabled")

    if cfg["loss"]["method"] != "mse_only":
        raise RuntimeError("Unexpected reference objective")

    cfg["training"]["epochs"] = args.epochs
    cfg["training"]["batch_size"] = args.batch_size
    cfg["training"]["patience"] = args.patience
    cfg["training"]["max_train_batches"] = None
    cfg["training"]["max_val_batches"] = None

    cfg["loss"]["method"] = "recognition_mse_only"
    cfg["validation_selection"] = (
        "global_sum_of_recognition_channel_mse"
    )
    cfg["experiment"]["name"] = (
        "case_h2_recognition_teacher_fold01"
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    run = args.output_base / f"fold_01_{timestamp}"
    run.mkdir(parents=True, exist_ok=False)

    (run / "config_used.json").write_text(
        json.dumps(cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    source_files = [
        Path(__file__),
        Path("training/train_case_b2_fixed_mse_safe.py"),
        Path("training/train_case_b2_fixed_no_history.py"),
        Path("training/trainer.py"),
        Path("datasets/adapters/case_training_adapter.py"),
        Path("datasets/wrappers/case_training_dataset.py"),
    ]

    provenance = {
        "experiment": "H2 recognition-only teacher pilot",
        "fold": 1,
        "model_class": "FixedNoHistoryB2",
        "history_enabled": False,
        "objective": "recognition_mse_only",
        "checkpoint_selection": "recognition_mse_only",
        "fresh_initialization": True,
        "reference_config_sha256": sha256(config_path),
        "reference_protocol_sha256": sha256(protocol_path),
        "fold_manifest_sha256": sha256(MANIFEST),
        "training_subject_ids": info["training_subject_ids"],
        "validation_subject_ids": info["validation_subject_ids"],
        "max_epochs": args.epochs,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "source_hashes": {
            str(path): sha256(path)
            for path in source_files
        },
        "test_set_accessed": False,
    }

    (run / "protocol.json").write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )

    ns = to_namespace(cfg)

    set_seed(
        seed=ns.runtime.seed,
        deterministic=ns.runtime.deterministic,
    )

    device = torch.device("cuda")

    train_loader, val_loader = build_dataloaders(
        ns, device
    )

    if len(train_loader.dataset) != 28560:
        raise RuntimeError("Unexpected training count")

    if len(val_loader.dataset) != 7140:
        raise RuntimeError("Unexpected validation count")

    model = FixedNoHistoryB2(ns).to(device)

    if model.history_enabled is not False:
        raise RuntimeError("Model history unexpectedly enabled")

    if model.history_encoder is not None:
        raise RuntimeError("Unexpected history encoder")

    if model.history_injection is not None:
        raise RuntimeError("Unexpected history injection")

    optimizer = build_optimizer(model, ns)

    registered = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }

    missing = [
        name for name, param in model.named_parameters()
        if param.requires_grad and id(param) not in registered
    ]

    if missing:
        raise RuntimeError(
            f"Optimizer is missing parameters: {missing}"
        )

    trainer = RecognitionTeacherTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=build_scheduler(optimizer, ns),
        device=device,
        patience=args.patience,
        save_path=str(run / "best.pt"),
        use_tqdm=False,
        gradient_clip=ns.training.gradient_clip,
        max_train_batches=None,
        max_val_batches=None,
    )

    # Controlled gradient audit: forecasting loss must not
    # contribute to the optimization objective.
    if trainer.loss_fn.rec_weight != 1.0:
        raise RuntimeError("Incorrect recognition loss weight")

    if trainer.loss_fn.fore_weight != 0.0:
        raise RuntimeError("Forecast loss must have zero weight")

    history = []

    for epoch in range(1, args.epochs + 1):
        train_stats = trainer.train_one_epoch(
            train_loader, epoch, args.epochs
        )

        val_stats = trainer.eval_one_epoch(
            val_loader, epoch, args.epochs
        )

        trainer.save_checkpoint(
            path=str(run / "last.pt"),
            epoch=epoch,
            train_loss=train_stats["loss"],
            val_loss=val_stats["loss"],
        )

        history.append({
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats,
        })

        (run / "history.json").write_text(
            json.dumps(history, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        print(
            f"EPOCH {epoch}/{args.epochs} "
            f"train={train_stats['loss']:.6f} "
            f"val_rec={val_stats['loss']:.6f}",
            flush=True,
        )

        if epoch >= args.min_epochs and trainer.should_stop:
            print(
                f"EARLY STOP after epoch {epoch}",
                flush=True,
            )
            break

    if not (run / "best.pt").is_file():
        raise RuntimeError("No best checkpoint generated")

    best = min(
        history,
        key=lambda x: x["val"]["recognition_loss"],
    )

    if abs(
        best["val"]["recognition_loss"]
        - trainer.best_val_loss
    ) > 1e-8:
        raise RuntimeError("Best-checkpoint score disagreement")

    checkpoint = torch.load(
        run / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    if int(checkpoint["epoch"]) != int(best["epoch"]):
        raise RuntimeError("Best-checkpoint epoch mismatch")

    summary = {
        "experiment": "CASE H2 recognition-only teacher",
        "fold": 1,
        "best_epoch": best["epoch"],
        "epochs_completed": len(history),
        "best_val_recognition_mse": (
            best["val"]["recognition_loss"]
        ),
        "best_val_metrics": best["val"]["metrics"],
        "stopped_early": len(history) < args.epochs,
        "convergence_confirmed": False,
        "best_checkpoint_sha256": sha256(run / "best.pt"),
        "test_set_accessed": False,
    }

    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("RECOGNITION TEACHER PILOT PASS")
    print("Run:", run)
    print("Best epoch:", best["epoch"])
    print(
        "Best recognition MSE:",
        summary["best_val_recognition_mse"],
    )
    print("Epochs completed:", len(history))
    print("Convergence not assumed")
    print("Sealed test untouched")


if __name__ == "__main__":
    main()
