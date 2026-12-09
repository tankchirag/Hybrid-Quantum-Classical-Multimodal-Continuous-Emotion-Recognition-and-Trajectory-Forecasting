"""Preflight or run one arm of the matched prospective/offline CASE-B2 comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from datasets.loaders.collate import collate
from datasets.wrappers.case_causal_dataset import CaseCausalDataset
from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
from models.wrappers.case_v2_b2 import CaseV2B2
from tools.case_causal.information import (
    LABELS, SUBJECTS, Observations, digest, evaluate, hold, manifest_groups, write_csv, write_json,
)
from tools.case_causal.replay_information import HistoricalScalar
from tools.diagnostics.preflight_case_v1_v2_controlled import grouped_batch_schedule, schedule_hash
from tools.diagnostics.smoke_case_v1_v2_controlled import compare_targets, v2_key_index
from training.base_training_script import to_namespace
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.train_case_b2_fixed_mse_safe import GlobalMSETrainer
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2, build_ablation_config
from training.train_case_four_method_cv import check_registration
from training.train_case_v1_v2_controlled_b2 import ControlledEpochSampler
from utils.seed import set_seed


ARMS = ("offline_v1", "offline_v2", "causal_v1", "causal_v2")


def common_keys(offline, causal):
    if not causal or not set(causal) <= set(offline):
        raise ValueError("Causal keys must be a nonempty subset of the historical alignment")
    return sorted(causal)


def build_split(v1_fold, v2_root, split, causal_root=None, manifest_digest=None):
    path, groups = manifest_groups(v2_root, split)
    old_keys = sorted((s, v, k) for (s, v), starts in groups.items() for k in starts)
    scalar = HistoricalScalar(v1_fold, old_keys)
    wave = CaseV2IndexedDataset(v2_root, split, cache_size=1)
    sources = {"offline_v1": (scalar, {k: i for i, k in enumerate(old_keys)}),
               "offline_v2": (wave, v2_key_index(wave, path))}
    retained = old_keys
    subject_coverage = {s: [0, 0] for s in SUBJECTS[split]}
    if causal_root is not None:
        causal = CaseCausalDataset(causal_root, split, "v2", expected_manifest_sha256=manifest_digest)
        manifest = json.loads((causal_root / "manifest.json").read_text())
        config = manifest["config"]
        if (set(config["train_subjects"]) != SUBJECTS["train"]
                or set(config["validation_subjects"]) != SUBJECTS["validation"]
                or config["normalization"] != "train_fitted_fixed"):
            raise ValueError("Expected fixed-scaler Fold 1 causal manifest")
        causal_keys = {}
        for file_index, entry in enumerate(causal.entries):
            s, v = entry["subject_id"], entry["video_id"]
            _, ticks, starts, history, future = causal._load(file_index)
            _, original_history, original_y = scalar._arrays(s, v)
            name = entry["file"]
            linked_path = v2_root / "processed" / "samples" / name
            timing_path = v2_root / "processed_v2" / "sequences" / name
            if (linked_path.resolve().name != name or timing_path.resolve().name != name
                    or digest(linked_path) != entry["legacy_targets_sha256"]
                    or digest(timing_path) != entry["legacy_timing_sha256"]):
                raise ValueError("Causal export is not tied to supplied historical payloads")
            with np.load(timing_path, allow_pickle=False) as original:
                np.testing.assert_array_equal(ticks, original["timestamps_ms"])
            np.testing.assert_array_equal(history, original_history[starts])
            np.testing.assert_array_equal(future, original_y[starts])
            base = causal.ends[file_index-1] if file_index else 0
            causal_keys.update({(s, v, int(k)): base+i for i, k in enumerate(starts)})
        retained = common_keys(old_keys, causal_keys)
        sources.update({
            "causal_v1": (CaseCausalDataset(causal_root, split, "v1", expected_manifest_sha256=manifest_digest), causal_keys),
            "causal_v2": (causal, causal_keys),
        })
    for s, _, _ in old_keys:
        subject_coverage[s][0] += 1
    for s, _, _ in retained:
        subject_coverage[s][1] += 1
    if {s for s, _, _ in retained} != SUBJECTS[split]:
        raise ValueError("At least one Fold 1 participant has no matched causal windows")
    return sources, retained, {
        "historical_windows": len(old_keys), "matched_windows": len(retained),
        "retention_fractions_sorted": sorted(kept / candidate for candidate, kept in subject_coverage.values()),
        "matched_key_sha256": hashlib.sha256(json.dumps(retained).encode()).hexdigest(),
        "legacy_scalar_manifest_sha256": digest(v1_fold / "manifests" / f"{split}_manifest.csv"),
        "legacy_waveform_manifest_sha256": digest(path),
    }


def configure(spec, seed):
    if seed not in spec["seeds"]:
        raise ValueError("Seed absent from declared matrix")
    cfg = build_ablation_config()
    cfg["dataset"]["test_split"] = None
    cfg["forecasting"]["allow_target_prefix_slicing"] = False
    cfg["model"]["dropout"] = spec["dropout"]
    cfg["runtime"].update(seed=seed, deterministic=True)
    cfg["training"].update(epochs=spec["epochs"], batch_size=spec["batch_size"],
                           max_train_batches=None, max_val_batches=None)
    cfg["optimizer"].update(name="adamw", lr=spec["lr"], weight_decay=spec["weight_decay"])
    cfg["scheduler"].update(name="reduce_on_plateau", factor=.5, patience=4, min_lr=1e-6)
    return cfg


def make_model(arm, ns):
    model = (FixedNoHistoryB2 if arm.endswith("v1") else CaseV2B2)(ns)
    if model.history_enabled:
        raise ValueError("Expected physiology-only model")
    return model


def preflight(args):
    spec = yaml.safe_load(args.config.read_text())
    cfg = configure(spec, args.seed)
    ns = to_namespace(cfg)
    causal_digest = digest(args.causal_root / "manifest.json") if args.causal_root else None
    split_data = {split: build_split(args.v1_fold, args.v2_root, split, args.causal_root, causal_digest)
                  for split in SUBJECTS}
    schedule = {}
    train_keys = split_data["train"][1]
    for epoch in range(spec["epochs"]):
        batches = grouped_batch_schedule(train_keys, spec["batch_size"], args.seed + epoch)
        schedule[str(epoch+1)] = {"sha256": schedule_hash(batches), "batches": len(batches)}
    set_seed(seed=args.seed, deterministic=True)
    torch.set_num_threads(1)
    models = {}
    validation_sources, keys, _ = split_data["validation"]
    selected = [keys[0], keys[len(keys)//2], keys[-1]]
    reference = None
    for arm, (dataset, mapping) in validation_sources.items():
        batch = collate([dataset[mapping[k]] for k in selected])
        batch["continuous_labels"] = {}
        if reference is None:
            reference = batch
        else:
            compare_targets(reference, batch)
        model = make_model(arm, ns).eval()
        optimizer = build_optimizer(model, ns)
        check_registration(model, optimizer)
        with torch.inference_mode():
            output = model(batch)
        for task, shape in (("recognition", (3,)), ("forecasting", (3, 20))):
            for value in output[task]["continuous"].values():
                if tuple(value.shape) != shape or not torch.isfinite(value).all():
                    raise ValueError("Invalid B2 CPU output contract")
        models[arm] = {"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "cpu_examples": len(selected), "optimizer_registration": "pass"}
    source = {
        str(path): digest(path) for path in (
            Path(__file__).relative_to(Path.cwd()), Path("training/train_case_b2_fixed_mse_safe.py"),
            Path("models/wrappers/case_v2_b2.py"), Path("training/train_case_b2_fixed_no_history.py"),
        )
    }
    summary = {
        "status": "four_arm_preflight_pass" if causal_digest else "historical_only_preflight_pass",
        "seed": args.seed, "config_sha256": digest(args.config), "causal_manifest_sha256": causal_digest,
        "arms": models, "splits": {k: v[2] for k, v in split_data.items()}, "schedule": schedule,
        "source_sha256": source, "device": "cpu",
    }
    return cfg, spec, split_data, summary


def physiology_only_collate(items):
    batch = collate(items)
    batch["continuous_labels"] = {}
    return batch


def evaluate_selected(model, loader, keys, v2_root, output):
    """Report global and horizon metrics on the same validation keys after training."""
    device = next(model.parameters()).device
    state = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    cols = {k: [] for k in ("now", "future", "pred_now", "pred_future")}
    with torch.inference_mode():
        for batch in loader:
            model_input = {"modalities": {k: v.to(device) for k, v in batch["modalities"].items()},
                           "continuous_labels": {}}
            pred = model(model_input)
            for name, pack, task in (("now", batch, "recognition_targets"),
                                     ("future", batch, "forecast_targets"),
                                     ("pred_now", pred, "recognition"),
                                     ("pred_future", pred, "forecasting")):
                cols[name].append(np.stack([pack[task]["continuous"][label].cpu().numpy()
                                            for label in LABELS], axis=-1))
    values = {k: np.concatenate(v) for k, v in cols.items()}
    stops = []
    last_pair = None
    for subject, video, start in keys:
        pair = subject, video
        if pair != last_pair:
            path = v2_root / "processed_v2" / "sequences" / f"sub_{subject:02d}_vid_{video:02d}.npz"
            with np.load(path, allow_pickle=False) as data:
                ticks = data["timestamps_ms"]
            last_pair = pair
        stops.append(int(ticks[start + 118]))
    keyed = np.column_stack([keys, stops])
    data = Observations(keyed, np.zeros((len(keys), 0)), np.zeros(len(keys)),
                        values["now"], values["future"], "matched_b2")
    rec, pred = values["pred_now"], values["pred_future"]
    rows, horizons, _ = evaluate(data, {"b2_selected": (rec, pred), "recognition_hold": (rec, hold(rec)),
                                      "oracle_true_current_persistence": (None, hold(data.current))})
    write_csv(output / "selected_metrics.csv", rows)
    write_csv(output / "selected_horizon_metrics.csv", horizons)
    write_json(output / "selected_checkpoint.json", {
        "epoch": int(state["epoch"]), "sha256": digest(output / "best.pt"), "validation_windows": len(keys),
    })


def train(args):
    if not args.causal_root or not args.approved_preflight:
        raise ValueError("Training requires the completed four-arm preflight and causal data")
    cfg, spec, data, report = preflight(args)
    if json.loads(args.approved_preflight.read_text()) != report:
        raise ValueError("Source, split, schedule, or scaler changed since approved preflight")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires approved GPU allocation")
    ns = to_namespace(cfg)
    set_seed(seed=args.seed, deterministic=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = make_model(args.arm, ns).to("cuda")
    optimizer = build_optimizer(model, ns)
    check_registration(model, optimizer)
    scheduler = build_scheduler(optimizer, ns)
    sources, keys, _ = data["train"]
    dataset, mapping = sources[args.arm]
    sampler = ControlledEpochSampler(keys, mapping, spec["batch_size"], args.seed, report["schedule"])
    train_loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=physiology_only_collate)
    validation_sources, validation_keys, _ = data["validation"]
    dataset, mapping = validation_sources[args.arm]
    val_loader = DataLoader(Subset(dataset, [mapping[k] for k in validation_keys]),
                            batch_size=spec["batch_size"], collate_fn=physiology_only_collate)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {**report, "arm": args.arm,
               "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})
    write_json(args.output / "config_used.json", cfg)
    trainer = GlobalMSETrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, device=torch.device("cuda"),
        patience=ns.training.patience, save_path=str(args.output / "best.pt"),
        use_tqdm=False, gradient_clip=spec["gradient_clip"], max_train_batches=None, max_val_batches=None,
    )
    history = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=spec["epochs"])
    write_json(args.output / "history.json", history)
    evaluate_selected(model, val_loader, validation_keys, args.v2_root, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "train"))
    for name in ("config", "v1-fold", "v2-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--causal-root", type=Path)
    parser.add_argument("--approved-preflight", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output already exists")
    if args.action == "train":
        if args.arm is None:
            parser.error("--arm is required to train")
        train(args)
    else:
        _, _, _, report = preflight(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)


if __name__ == "__main__":
    main()
