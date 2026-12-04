"""Controlled paired CASE-V1/V2 Fold-1 B2 training.

Two independent models, same development-only window identities,
batch schedule, hyperparameters, validation and checkpoint objective.

This is a protocol-controlled representation comparison, not a
parameter-matched or single-variable architectural ablation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler

from tools.diagnostics.preflight_case_v1_v2_controlled import (
    grouped_batch_schedule,
    schedule_hash,
)
from tools.diagnostics.smoke_case_v1_v2_controlled import (
    compare_targets,
    v1_key_index,
    v2_key_index,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ControlledEpochSampler(Sampler):
    """Same ordered window-key batches in both model runs."""

    def __init__(self, keys, mapping, batch_size, seed, hashes):
        self.keys = sorted(keys)
        self.mapping = mapping
        self.batch_size = batch_size
        self.seed = seed
        self.hashes = hashes
        self.epoch = 0

    def __iter__(self):
        epoch = self.epoch + 1
        require(str(epoch) in self.hashes,
                f"Unexpected sampler epoch {epoch}")

        batches = grouped_batch_schedule(
            self.keys, self.batch_size, self.seed + self.epoch
        )
        observed = schedule_hash(batches)
        expected = self.hashes[str(epoch)]["sha256"]
        require(observed == expected,
                f"Epoch {epoch}: schedule hash mismatch")

        self.epoch += 1
        print(
            f"CONTROLLED EPOCH {epoch}: "
            f"{len(batches)} batches hash={observed}",
            flush=True,
        )
        for batch in batches:
            yield [self.mapping[k] for k in batch]

    def __len__(self):
        return self.hashes["1"]["batches"]


def sequential_batches(keys, mapping, size):
    ordered = sorted(keys)
    return [
        [mapping[k] for k in ordered[i:i + size]]
        for i in range(0, len(ordered), size)
    ]


def build_loaders(model_name, args, preflight):
    from datasets.wrappers.case_training_dataset import CaseTrainingDataset
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
    from datasets.loaders.collate import collate
    from tools.diagnostics.smoke_case_v1_v2_controlled import (
        FixedBatches,
    )

    result = {}
    identity = {}

    for split in ("train", "validation"):
        if model_name == "v1":
            actual_split = "train" if split == "train" else "val"
            dataset = CaseTrainingDataset(
                args.v1_fold, split=actual_split
            )
            mapping = v1_key_index(dataset)
            collate_fn = collate
        else:
            dataset = CaseV2IndexedDataset(
                args.v2_root, split, cache_size=1
            )
            manifest = (
                args.v2_root / "processed_v2" / "manifests"
                / f"fold1_{split}.csv"
            )
            mapping = v2_key_index(dataset, manifest)
            collate_fn = None

        # The V2 manifest is the common set of eligible V1 window IDs.
        from tools.diagnostics.preflight_case_v1_v2_controlled import read_csv
        manifest = (
            args.v2_root / "processed_v2" / "manifests"
            / f"fold1_{split}.csv"
        )
        keys = {
            (
                int(r["subject_id"]),
                int(r["video_id"]),
                int(r["v1_window_start"]),
            )
            for r in read_csv(manifest)
        }

        expected = preflight["splits"][split]["matched_windows"]
        require(len(keys) == expected,
                f"{split}: incorrect key count")
        require(all(k in mapping for k in keys),
                f"{split}: required V1/V2 keys missing")

        if model_name == "v1":
            excluded = set(mapping) - keys
            expected_excluded = {
                (s, v, 0) for s, v, _ in keys
            }
            require(
                excluded == expected_excluded,
                f"{split}: unexpected V1 exclusions"
            )
        else:
            require(set(mapping) == keys,
                    f"{split}: unexpected V2 windows")

        if split == "train":
            batch_sampler = ControlledEpochSampler(
                keys, mapping, args.batch_size, args.seed,
                preflight["batch_schedules"],
            )
            identity["train_schedule_sha256"] = {
                k: v["sha256"]
                for k, v in preflight["batch_schedules"].items()
                if k.isdigit()
            }
        else:
            batch_sampler = FixedBatches(
                sequential_batches(keys, mapping, args.batch_size)
            )

        result[split] = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=0,
            collate_fn=collate_fn,
            pin_memory=False,
        )

        identity[split] = {
            "windows": len(keys),
            "batches": len(batch_sampler),
            "first_key": list(min(keys)),
            "last_key": list(max(keys)),
        }

    return result["train"], result["validation"], identity


def construct_config(args):
    from training.train_case_b2_fixed_no_history import (
        build_ablation_config,
    )

    config = copy.deepcopy(build_ablation_config())

    config["experiment"]["name"] = (
        f"case_controlled_b2_{args.model}"
    )
    config["dataset"]["root_dir"] = str(
        args.v1_fold if args.model == "v1" else args.v2_root
    )

    config["history"]["enabled"] = False
    config["history_encoder"]["enabled"] = False
    config["model"]["dropout"] = 0.15

    config["training"].update({
        "epochs": 3,
        "batch_size": 8,
        "max_train_batches": None,
        "max_val_batches": None,
        "gradient_clip": 0.5,
    })

    config["optimizer"].update({
        "name": "adamw",
        "lr": 1e-4,
        "weight_decay": 1e-4,
    })

    config["scheduler"].update({
        "name": "reduce_on_plateau",
        "factor": 0.5,
        "patience": 4,
        "min_lr": 1e-6,
    })

    config["loss"]["method"] = "mse_only"
    config["runtime"]["seed"] = args.seed
    config["runtime"]["device"] = "cuda"
    config["runtime"]["deterministic"] = True
    config["runtime"]["cuda_determinism_policy"] = (
        "warn_only_unsupported_ops"
    )
    config["validation_selection"] = (
        "global_sum_of_channel_mse_all_windows"
    )

    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("v1", "v2"), required=True)
    parser.add_argument("--v1-fold", type=Path, required=True)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    require(args.batch_size == 8 and args.seed == 42,
            "This pilot is preregistered for batch 8, seed 42")
    require(torch.cuda.is_available(), "CUDA allocation required")
    require(args.preflight.is_file(), "Missing Gate A preflight")

    preflight = json.loads(args.preflight.read_text())
    require(preflight["status"] == "PASS", "Gate A did not pass")
    require(preflight["sealed_test_accessed"] is False,
            "Sealed-test isolation not verified")
    require(
        (preflight["batch_size"], preflight["seed"],
         preflight["epochs"]) == (8, 42, 3),
        "Preflight training protocol mismatch",
    )

    # Verify both manifest hashes against the earlier Gate A report.
    for split in ("train", "validation"):
        manifest = (
            args.v2_root / "processed_v2" / "manifests"
            / f"fold1_{split}.csv"
        )
        require(
            sha(manifest) ==
            preflight["splits"][split]["v2_manifest_sha256"],
            f"{split}: V2 manifest changed after Gate A",
        )
        v1_manifest = (
            args.v1_fold / "manifests"
            / f"{split}_manifest.csv"
        )
        require(
            sha(v1_manifest) ==
            preflight["splits"][split]["v1_manifest_sha256"],
            f"{split}: V1 manifest changed after Gate A",
        )

    from utils.seed import set_seed
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.optimizer import build_optimizer
    from training.scheduler import build_scheduler
    from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
    from training.train_case_four_method_cv import (
        check_model_no_history,
        check_registration,
    )

    set_seed(seed=args.seed, deterministic=True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    cfg = construct_config(args)
    ns = to_namespace(cfg)

    train_loader, val_loader, identity = build_loaders(
        args.model, args, preflight
    )

    require(
        (len(train_loader.dataset), len(val_loader.dataset)) ==
        ((28560, 7140) if args.model == "v1" else (28400, 7100)),
        "Unexpected underlying dataset length",
    )
    require(
        identity["train"]["windows"] == 28400
        and identity["validation"]["windows"] == 7100,
        "Not all matched windows were indexed",
    )

    constructor = FixedNoHistoryB2 if args.model == "v1" else CaseV2B2
    model = constructor(ns).to("cuda")
    check_model_no_history(model)

    optimizer = build_optimizer(model, ns)
    check_registration(model, optimizer)
    scheduler = build_scheduler(optimizer, ns)

    params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    expected_params = 8215876 if args.model == "v1" else 8123204
    require(params == expected_params,
            "Trainable parameter count changed since Gate B")

    # New, unique output for each controlled training run.
    run = (
        args.output_root / args.model / "fold_01" /
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    )
    run.mkdir(parents=True, exist_ok=False)

    (run / "config_used.json").write_text(
        json.dumps(cfg, indent=2) + "\n"
    )

    provenance = {
        "status": "CONTROLLED_TRAINING_STARTED",
        "model": args.model,
        "fold": 1,
        "seed": args.seed,
        "epochs": 3,
        "batch_size": args.batch_size,
        "trainable_parameters": params,
        "train_subjects": list(range(6, 26)),
        "validation_subjects": list(range(1, 6)),
        "matched_windows": {"train": 28400, "validation": 7100},
        "data_identity": identity,
        "preflight_sha256": sha(args.preflight),
        "common_training_objective": (
            "sum of global recognition/forecasting valence/arousal MSE"
        ),
        "checkpoint_selection": "minimum full-validation combined MSE",
        "encoder_capacity_controlled": False,
        "sealed_test_accessed": False,
        "source_sha256": {
            name: sha(name)
            for name in (
                "training/train_case_v1_v2_controlled_b2.py",
                "tools/diagnostics/preflight_case_v1_v2_controlled.py",
                "tools/diagnostics/smoke_case_v1_v2_controlled.py",
                "training/train_case_b2_fixed_mse_safe.py",
                "training/train_case_b2_fixed_no_history.py",
                "models/wrappers/case_v2_b2.py",
                "models/encoders/waveform_frame_encoder.py",
            )
        },
    }

    (run / "protocol.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    print(
        f"START CONTROLLED {args.model.upper()}: "
        f"parameters={params} run={run}",
        flush=True,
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

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=3,
    )

    require(len(history) == 3, "Incomplete three-epoch experiment")
    require((run / "best.pt").is_file(),
            "No selected checkpoint saved")
    require(
        train_loader.batch_sampler.epoch == 3,
        "Sampler did not execute exactly three epochs",
    )

    for item in history:
        val = item["val"]
        require(
            val.get("validation_batches") == len(val_loader),
            "Incomplete validation coverage",
        )

    best = min(history, key=lambda x: x["val"]["loss"])

    summary = {
        "status": "CONTROLLED_TRAINING_COMPLETE",
        "model": args.model,
        "fold": 1,
        "completed_epochs": len(history),
        "best_epoch": best["epoch"],
        "best_validation_combined_mse": best["val"]["loss"],
        "best_validation_metrics": best["val"]["metrics"],
        "trainable_parameters": params,
        "matched_training_windows": 28400,
        "matched_validation_windows": 7100,
        "history_label_input_enabled": False,
        "sealed_test_accessed": False,
    }

    (run / "history_final.json").write_text(
        json.dumps(history, indent=2) + "\n"
    )
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print(json.dumps(summary, indent=2), flush=True)
    print("CONTROLLED_TRAINING_COMPLETE", run, flush=True)


if __name__ == "__main__":
    main()
