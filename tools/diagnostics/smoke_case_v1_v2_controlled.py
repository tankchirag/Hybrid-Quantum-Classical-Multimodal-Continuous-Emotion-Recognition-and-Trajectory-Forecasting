"""One-batch GPU gate for controlled CASE-V1/V2 B2 training.

Uses matched, deterministic window-key batches.
Writes only a smoke report, never a model checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

from tools.diagnostics.preflight_case_v1_v2_controlled import (
    grouped_batch_schedule,
    schedule_hash,
)

LABELS = ("valence", "arousal")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def v1_key_index(dataset):
    mapping = {}
    for position, (file_id, window_id) in enumerate(dataset.window_index):
        name = Path(dataset.base_dataset.files[file_id]).name
        pieces = name.removesuffix(".npz").split("_")
        require(
            len(pieces) == 4 and pieces[0] == "sub"
            and pieces[2] == "vid",
            f"Unexpected V1 filename {name}",
        )
        key = (int(pieces[1]), int(pieces[3]), int(window_id))
        require(key not in mapping, f"Duplicate V1 identity {key}")
        mapping[key] = position
    return mapping


def v2_key_index(dataset, manifest):
    rows = read_rows(manifest)
    require(len(dataset) == len(rows), "V2 row count differs from manifest")
    mapping = {}

    for i, row in enumerate(rows):
        subject = int(row["subject_id"])
        video = int(row["video_id"])
        start = int(row["v1_window_start"])
        frame = int(row["frame_start"])

        require(frame == start - 1, "V2 frame offset mismatch")
        require(
            int(dataset.rows[i][4]) == subject
            and int(dataset.rows[i][5]) == video,
            f"V2 internal row order differs from manifest at {i}",
        )

        key = (subject, video, start)
        require(key not in mapping, f"Duplicate V2 identity {key}")
        mapping[key] = i

    return mapping


def indexed_schedule(keys, mapping, batch_size, seed):
    schedule = grouped_batch_schedule(keys, batch_size, seed)
    require(
        all(key in mapping for batch in schedule for key in batch),
        "Some keys are not in dataset mapping",
    )
    return schedule, [
        [mapping[key] for key in batch]
        for batch in schedule
    ]


def compare_targets(batch1, batch2):
    # Both variants are supervised using the original V1 labels.
    for task in ("recognition_targets", "forecast_targets"):
        for label in LABELS:
            a = batch1[task]["continuous"][label]
            b = batch2[task]["continuous"][label]
            require(
                a.shape == b.shape,
                f"{task}/{label}: target shapes differ",
            )
            require(
                torch.allclose(a, b, atol=1e-6, rtol=1e-6),
                f"{task}/{label}: target values differ",
            )


def train_one_batch(model, batch, optimizer, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    batch = move_batch(batch, device)
    prediction = model(batch)

    losses = {}

    for task, target in (
        ("recognition", "recognition_targets"),
        ("forecasting", "forecast_targets"),
    ):
        for label in LABELS:
            pred = prediction[task]["continuous"][label]
            truth = batch[target]["continuous"][label]

            require(
                pred.shape == truth.shape,
                f"{task}/{label}: prediction shape mismatch "
                f"{tuple(pred.shape)} versus {tuple(truth.shape)}",
            )

            losses[f"{task}_{label}"] = F.mse_loss(pred, truth)

    loss = sum(losses.values())
    require(torch.isfinite(loss).item(), "Nonfinite loss")

    loss.backward()

    params = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad
    ]

    registered = {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    }

    require(
        all(id(p) in registered for _, p in params),
        "Missing parameters in optimizer",
    )

    gradients = [
        p.grad for _, p in params
        if p.grad is not None
    ]

    require(gradients, "No gradients were produced")
    require(
        all(torch.isfinite(g).all().item() for g in gradients),
        "Nonfinite model gradients",
    )

    torch.nn.utils.clip_grad_norm_(
        [p for _, p in params], max_norm=0.5
    )
    optimizer.step()

    return {
        "batch_size": int(
            batch["recognition_targets"]["continuous"]["valence"].shape[0]
        ),
        "total_loss": float(loss.detach().item()),
        "component_losses": {
            name: float(value.detach().item())
            for name, value in losses.items()
        },
        "trainable_parameters": sum(
            p.numel() for _, p in params
        ),
        "parameters_with_gradients": sum(
            p.numel() for _, p in params
            if p.grad is not None
        ),
        "optimizer_step_completed": True,
    }


def move_batch(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_batch(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_batch(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_batch(v, device) for v in value)
    return value


class FixedBatches(Sampler):
    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        yield from self.batches

    def __len__(self):
        return len(self.batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-fold", type=Path, required=True)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    require(not args.output.exists(), "Refusing to overwrite report")
    require(torch.cuda.is_available(), "CUDA allocation required")

    from datasets.wrappers.case_training_dataset import CaseTrainingDataset
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
    from datasets.loaders.collate import collate
    from training.train_case_b2_fixed_no_history import (
        build_ablation_config, FixedNoHistoryB2,
    )
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.base_training_script import to_namespace
    from training.optimizer import build_optimizer
    from utils.seed import set_seed

    preflight = json.loads(args.preflight.read_text())
    require(preflight["status"] == "PASS", "Invalid Gate A report")
    require(preflight["sealed_test_accessed"] is False, "Test isolation unverified")

    batch_size = int(preflight["batch_size"])
    seed = int(preflight["seed"])
    require(batch_size == 8 and seed == 42, "Unexpected pilot protocol")

    results = {
        "status": "GATE_B_PASS",
        "seed": seed,
        "batch_size": batch_size,
        "device": torch.cuda.get_device_name(0),
        "splits": {},
        "models": {},
        "full_training_started": False,
        "checkpoints_created": False,
        "sealed_test_accessed": False,
    }

    train_batches = {}

    for split in ("train", "validation"):
        v1_split = "train" if split == "train" else "val"
        v1 = CaseTrainingDataset(args.v1_fold, split=v1_split)
        v2 = CaseV2IndexedDataset(args.v2_root, split, cache_size=1)

        v1_map = v1_key_index(v1)
        manifest = (
            args.v2_root / "processed_v2" / "manifests"
            / f"fold1_{split}.csv"
        )
        v2_map = v2_key_index(v2, manifest)
        keys = sorted(v2_map)

        require(
            len(keys) == preflight["splits"][split]["matched_windows"],
            f"{split}: unexpected V2 key count",
        )
        require(
            all(key in v1_map for key in keys),
            f"{split}: V1 keys missing",
        )

        if split == "train":
            schedule, batches1 = indexed_schedule(
                keys, v1_map, batch_size, seed
            )
            _, batches2 = indexed_schedule(
                keys, v2_map, batch_size, seed
            )
            digest = schedule_hash(schedule)
            require(
                digest == preflight["batch_schedules"]["1"]["sha256"],
                "Training schedule hash mismatch",
            )
        else:
            schedule = [
                keys[i:i+batch_size]
                for i in range(0, len(keys), batch_size)
            ]
            batches1 = [
                [v1_map[k] for k in chunk] for chunk in schedule
            ]
            batches2 = [
                [v2_map[k] for k in chunk] for chunk in schedule
            ]
            digest = schedule_hash(schedule)

        loader1 = DataLoader(
            v1, batch_sampler=FixedBatches(batches1[:1]),
            num_workers=0, collate_fn=collate,
        )
        loader2 = DataLoader(
            v2, batch_sampler=FixedBatches(batches2[:1]),
            num_workers=0,
        )

        batch1 = next(iter(loader1))
        batch2 = next(iter(loader2))
        compare_targets(batch1, batch2)

        results["splits"][split] = {
            "windows": len(keys),
            "total_batches": len(schedule),
            "schedule_sha256": digest,
            "first_batch_keys": schedule[0],
            "first_batch_targets_match": True,
        }

        if split == "train":
            train_batches["v1"] = batch1
            train_batches["v2"] = batch2

        del loader1, loader2, v1, v2

    config = build_ablation_config()
    config["history"]["enabled"] = False
    config["history_encoder"]["enabled"] = False
    config["model"]["dropout"] = 0.15
    config["training"]["epochs"] = 3
    config["training"]["batch_size"] = batch_size
    config["optimizer"].update({
        "name": "adamw",
        "lr": 1e-4,
        "weight_decay": 1e-4,
    })
    config["loss"]["method"] = "mse_only"

    for label, constructor in (
        ("v1", FixedNoHistoryB2),
        ("v2", CaseV2B2),
    ):
        set_seed(seed=seed, deterministic=True)
        torch.use_deterministic_algorithms(True, warn_only=True)

        cfg = copy.deepcopy(config)
        ns = to_namespace(cfg)

        model = constructor(ns).to("cuda")
        require(
            getattr(model, "history_enabled", True) is False,
            f"{label}: ground-truth history enabled",
        )

        optimizer = build_optimizer(model, ns)

        train_result = train_one_batch(
            model, train_batches[label],
            optimizer, torch.device("cuda"),
        )

        results["models"][label] = train_result

        print(
            f"{label.upper()}: parameters="
            f"{train_result['trainable_parameters']} "
            f"one_batch_loss={train_result['total_loss']:.6f}",
            flush=True,
        )

        del model, optimizer
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")

    print("GATE_B_PASS", flush=True)
    print("Saved:", args.output, flush=True)


if __name__ == "__main__":
    main()
