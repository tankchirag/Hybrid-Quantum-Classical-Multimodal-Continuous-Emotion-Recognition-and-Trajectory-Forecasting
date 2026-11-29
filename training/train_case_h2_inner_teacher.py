"""CASE H2: participant-disjoint inner recognition teachers.

Four inner folds within outer CASE development Fold 1.
Each teacher uses FixedNoHistoryB2 and joint MSE, as in Teacher A.

Default: at most 3 epochs, patience 2.
Never trains on the participants it will later predict.
No sealed test data, no H2 student training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from training.base_training_script import (
    build_dataloaders,
    to_namespace,
)
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.train_case_b2_grouped_cv import verify_fold
from utils.seed import set_seed


OUTER_MANIFEST = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)
INNER_MANIFEST = Path(
    "runs/case_h2_inner_folds/20261128/inner_fold_manifest.json"
)
REFERENCE = Path(
    "runs/case_four_method_cv/b2/fold_01/"
    "20261128_121138_003033"
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    value = json.loads(
        Path(path).read_text(encoding="utf-8")
    )
    if not isinstance(value, dict):
        raise RuntimeError(f"Invalid JSON object: {path}")
    return value


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"Empty manifest: {path}")

    for row in rows:
        if "file_name" not in row or "subject_id" not in row:
            raise RuntimeError("Manifest schema mismatch")

    return rows


def verify_inner(inner_number):
    outer = verify_fold(OUTER_MANIFEST, 1)
    document = read_json(INNER_MANIFEST)

    if document.get("outer_fold") != 1:
        raise RuntimeError("Wrong outer fold")

    if document.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid test-set provenance")

    if document.get("outer_manifest_sha256") != sha256(
        OUTER_MANIFEST
    ):
        raise RuntimeError("Outer manifest checksum mismatch")

    outer_root = Path(outer["fold_root"]).resolve()
    source_manifest = (
        outer_root / "manifests/train_manifest.csv"
    )

    if document.get("source_manifest_sha256") != sha256(
        source_manifest
    ):
        raise RuntimeError("Outer-training manifest changed")

    if document.get("outer_training_subject_ids") != list(
        range(6, 26)
    ):
        raise RuntimeError("Unexpected outer training subjects")

    if document.get("outer_validation_subject_ids") != list(
        range(1, 6)
    ):
        raise RuntimeError("Unexpected outer validation subjects")

    folds = document.get("folds")

    if not isinstance(folds, list) or len(folds) != 4:
        raise RuntimeError("Expected four inner folds")

    root_base = INNER_MANIFEST.resolve().parent
    original_samples = (
        outer_root / "samples"
    ).resolve(strict=True)

    source_rows = read_csv(source_manifest)
    source_names = {r["file_name"] for r in source_rows}

    if len(source_rows) != 160 or len(source_names) != 160:
        raise RuntimeError("Invalid outer-training recordings")

    expected_all = set(range(6, 26))
    expected_groups = [
        set(range(6, 11)),
        set(range(11, 16)),
        set(range(16, 21)),
        set(range(21, 26)),
    ]

    covered = set()
    selected = None

    for j, record in enumerate(folds, 1):
        if int(record["inner_fold"]) != j:
            raise RuntimeError("Unexpected inner fold order")

        expected_val = expected_groups[j - 1]
        expected_train = expected_all - expected_val

        train_ids = set(record["training_subject_ids"])
        prediction_ids = set(record["prediction_subject_ids"])

        if train_ids != expected_train:
            raise RuntimeError("Inner training subjects mismatch")

        if prediction_ids != expected_val:
            raise RuntimeError("Inner prediction subjects mismatch")

        if train_ids & prediction_ids:
            raise RuntimeError("Participant leakage")

        covered |= prediction_ids

        root = (
            root_base / f"inner_{j:02d}"
        ).resolve(strict=True)

        if Path(record["dataset_root"]).resolve() != root:
            raise RuntimeError("Inner dataset root mismatch")

        sample_link = root / "samples"

        if not sample_link.is_symlink():
            raise RuntimeError("Missing dataset symlink")

        if sample_link.resolve(strict=True) != original_samples:
            raise RuntimeError("Dataset symlink changed")

        train_path = root / "manifests/train_manifest.csv"
        val_path = root / "manifests/validation_manifest.csv"

        if sha256(train_path) != record[
            "train_manifest_sha256"
        ]:
            raise RuntimeError("Inner train manifest changed")

        if sha256(val_path) != record[
            "validation_manifest_sha256"
        ]:
            raise RuntimeError("Inner validation manifest changed")

        train_rows = read_csv(train_path)
        val_rows = read_csv(val_path)

        if len(train_rows) != 120 or len(val_rows) != 40:
            raise RuntimeError("Incorrect recording counts")

        train_names = {r["file_name"] for r in train_rows}
        val_names = {r["file_name"] for r in val_rows}

        if len(train_names) != 120 or len(val_names) != 40:
            raise RuntimeError("Duplicate recordings")

        if train_names & val_names:
            raise RuntimeError("Train/prediction recording overlap")

        if train_names | val_names != source_names:
            raise RuntimeError("Inner recordings do not cover outer train")

        if {int(r["subject_id"]) for r in train_rows} != train_ids:
            raise RuntimeError("Inner training row subjects mismatch")

        if {int(r["subject_id"]) for r in val_rows} != prediction_ids:
            raise RuntimeError("Inner prediction row subjects mismatch")

        if j == inner_number:
            selected = {
                "inner_fold": j,
                "root": root,
                "training_subject_ids": sorted(train_ids),
                "prediction_subject_ids": sorted(prediction_ids),
                "train_manifest_sha256": sha256(train_path),
                "validation_manifest_sha256": sha256(val_path),
            }

    if covered != expected_all:
        raise RuntimeError("Incomplete cross-fitting coverage")

    if selected is None:
        raise RuntimeError("Requested inner fold missing")

    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inner-fold", type=int, required=True,
        choices=(1, 2, 3, 4),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("runs/case_h2_inner_teachers"),
    )
    args = parser.parse_args()

    if not 1 <= args.epochs <= 3:
        parser.error("Inner teacher budget must be 1–3 epochs")

    if args.patience < 1 or args.batch_size < 1:
        parser.error("Invalid patience or batch size")

    info = verify_inner(args.inner_fold)

    cfg_path = REFERENCE / "config_used.json"
    protocol_path = REFERENCE / "protocol.json"

    reference_cfg = read_json(cfg_path)
    reference_protocol = read_json(protocol_path)

    if reference_protocol.get("model_class") != "FixedNoHistoryB2":
        raise RuntimeError("Invalid reference model class")

    if reference_protocol.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid reference provenance")

    if reference_cfg["history"]["enabled"] is not False:
        raise RuntimeError("Reference history must be disabled")

    if reference_cfg["history_encoder"]["enabled"] is not False:
        raise RuntimeError("Reference history encoder enabled")

    if reference_cfg["loss"]["method"] != "mse_only":
        raise RuntimeError("Reference does not use MSE")

    if reference_cfg["validation_selection"] != (
        "global_sum_of_channel_mse_all_windows"
    ):
        raise RuntimeError("Unexpected reference selection policy")

    cfg = json.loads(json.dumps(reference_cfg))

    cfg["dataset"]["root_dir"] = str(info["root"])
    cfg["training"]["epochs"] = args.epochs
    cfg["training"]["patience"] = args.patience
    cfg["training"]["batch_size"] = args.batch_size
    cfg["training"]["max_train_batches"] = None
    cfg["training"]["max_val_batches"] = None
    cfg["experiment"]["name"] = (
        f"case_h2_inner_teacher_{args.inner_fold:02d}"
    )

    # The teacher retains both recognition and forecasting losses.
    cfg["loss"]["method"] = "mse_only"
    cfg["validation_selection"] = (
        "global_sum_of_channel_mse_all_windows"
    )

    print(
        f"INNER {args.inner_fold} PREFLIGHT PASS",
        flush=True,
    )
    print(
        "Teacher training subjects:",
        info["training_subject_ids"],
        flush=True,
    )
    print(
        "Teacher prediction subjects:",
        info["prediction_subject_ids"],
        flush=True,
    )

    if args.preflight:
        print("READ-ONLY: no dataset loaded or training started")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for training")

    ns = to_namespace(cfg)

    set_seed(
        seed=ns.runtime.seed,
        deterministic=ns.runtime.deterministic,
    )

    device = torch.device("cuda")

    train_loader, val_loader = build_dataloaders(
        ns, device
    )

    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("Empty inner-fold dataset")

    def check_files(dataset, expected_ids):
        actual_files = {
            Path(path).name
            for path in dataset.base_dataset.files
        }

        if len(actual_files) != len(dataset.base_dataset.files):
            raise RuntimeError("Duplicate loaded recordings")

        actual_ids = {
            int(name.split("_")[1])
            for name in actual_files
        }

        if actual_ids != set(expected_ids):
            raise RuntimeError(
                "Loaded dataset does not match participant split"
            )

        return len(actual_files)

    if check_files(
        train_dataset, info["training_subject_ids"]
    ) != 120:
        raise RuntimeError("Expected 120 training recordings")

    if check_files(
        val_dataset, info["prediction_subject_ids"]
    ) != 40:
        raise RuntimeError("Expected 40 prediction recordings")

    model = FixedNoHistoryB2(ns).to(device)

    if (
        model.history_enabled is not False
        or model.history_encoder is not None
        or model.history_injection is not None
    ):
        raise RuntimeError("Historical VA inputs unexpectedly enabled")

    optimizer = build_optimizer(model, ns)

    registered = {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    }

    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and id(p) not in registered
    ]

    if missing:
        raise RuntimeError(
            f"Optimizer missing parameters: {missing}"
        )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    run = (
        args.output_base
        / f"inner_{args.inner_fold:02d}"
        / timestamp
    )
    run.mkdir(parents=True, exist_ok=False)

    (run / "config_used.json").write_text(
        json.dumps(cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    source_files = [
        Path(__file__),
        Path("training/train_case_b2_fixed_no_history.py"),
        Path("training/train_case_b2_fixed_mse_safe.py"),
        Path("training/trainer.py"),
        Path("training/base_training_script.py"),
        Path("datasets/adapters/case_training_adapter.py"),
        Path("datasets/wrappers/case_training_dataset.py"),
    ]

    provenance = {
        "experiment": "CASE H2 inner cross-fitted teacher",
        "inner_fold": args.inner_fold,
        "outer_fold": 1,
        "model_class": "FixedNoHistoryB2",
        "objective": "joint_recognition_forecasting_mse",
        "history_enabled": False,
        "fresh_initialization": True,
        "checkpoint_selection": "fixed_final_epoch_no_heldout_selection",
        "heldout_evaluation": "post_freeze_diagnostic_only",
        "training_subject_ids": info[
            "training_subject_ids"
        ],
        "prediction_subject_ids": info[
            "prediction_subject_ids"
        ],
        "inner_manifest_sha256": sha256(INNER_MANIFEST),
        "outer_manifest_sha256": sha256(OUTER_MANIFEST),
        "train_manifest_sha256": info[
            "train_manifest_sha256"
        ],
        "prediction_manifest_sha256": info[
            "validation_manifest_sha256"
        ],
        "reference_config_sha256": sha256(cfg_path),
        "reference_protocol_sha256": sha256(protocol_path),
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

    trainer = GlobalMSETrainer(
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

    # Strict OOF policy: held-out participant labels cannot select
    # a teacher checkpoint. Train for a fixed three epochs first.
    history = []

    for epoch in range(1, args.epochs + 1):
        train_stats = trainer.train_one_epoch(
            train_loader, epoch, args.epochs
        )

        # Fixed final-epoch checkpoint; no held-out validation
        # evaluation or checkpoint selection during training.
        trainer.save_checkpoint(
            path=str(run / "last.pt"),
            epoch=epoch,
            train_loss=train_stats["loss"],
            val_loss=None,
        )

        history.append({
            "epoch": epoch,
            "train": train_stats,
        })

        print(
            f"INNER {args.inner_fold} "
            f"EPOCH {epoch}/{args.epochs} "
            f"train={train_stats['loss']:.6f}",
            flush=True,
        )

    checkpoint_path = run / "best.pt"

    # Name is retained for compatibility with downstream loaders.
    # This is the fixed final checkpoint, NOT validation-selected.
    trainer.save_checkpoint(
        path=str(checkpoint_path),
        epoch=args.epochs,
        train_loss=history[-1]["train"]["loss"],
        val_loss=None,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if int(checkpoint["epoch"]) != args.epochs:
        raise RuntimeError("Fixed checkpoint epoch mismatch")

    frozen_hash = sha256(checkpoint_path)

    # Post-freeze held-out evaluation is diagnostic only.
    # Disable checkpoint writes before accessing held-out labels.
    trainer.save_path = None

    diagnostic = trainer.eval_one_epoch(
        val_loader, args.epochs, args.epochs
    )

    if sha256(checkpoint_path) != frozen_hash:
        raise RuntimeError(
            "Held-out evaluation altered frozen checkpoint"
        )

    history[-1]["post_freeze_validation"] = diagnostic

    (run / "history.json").write_text(
        json.dumps(
            history, indent=2, allow_nan=False
        ) + "\n",
        encoding="utf-8",
    )

    best = {
        "epoch": args.epochs,
        "val": diagnostic,
    }

    result = {
        "experiment": "CASE H2 inner teacher",
        "inner_fold": args.inner_fold,
        "outer_fold": 1,
        "best_epoch": best["epoch"],
        "epochs_completed": len(history),
        "best_val_combined_mse": best["val"]["loss"],
        "best_val_metrics": best["val"]["metrics"],
        "training_subject_ids": info[
            "training_subject_ids"
        ],
        "prediction_subject_ids": info[
            "prediction_subject_ids"
        ],
        "best_checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_selection": "fixed_final_epoch_no_heldout_selection",
        "heldout_evaluation": "post_freeze_diagnostic_only",
        "convergence_confirmed": False,
        "test_set_accessed": False,
    }

    (run / "summary.json").write_text(
        json.dumps(
            result, indent=2, allow_nan=False
        ) + "\n",
        encoding="utf-8",
    )

    print("H2 INNER TEACHER TRAINING PASS", flush=True)
    print("Inner fold:", args.inner_fold, flush=True)
    print("Run:", run, flush=True)
    print("Best epoch:", best["epoch"], flush=True)
    print(
        "Best validation combined MSE:",
        best["val"]["loss"],
        flush=True,
    )
    print("Test set untouched", flush=True)


if __name__ == "__main__":
    main()
