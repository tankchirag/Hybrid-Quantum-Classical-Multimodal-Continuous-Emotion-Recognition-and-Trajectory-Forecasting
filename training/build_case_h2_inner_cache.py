"""Generate strict out-of-fold CASE H2 training histories.

Each inner teacher predicts only its held-out participants.
Teacher checkpoint = fixed epoch 3, not validation-selected.

Outputs causal predicted VA histories [N,119,2].
Read-only inference; no student or teacher training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from training.base_training_script import build_dataloaders, to_namespace
from training.evaluate_case_b2_h1 import move
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.train_case_b2_grouped_cv import verify_fold


OUTER = Path(
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)
INNER = Path(
    "runs/case_h2_inner_folds/20261128/inner_fold_manifest.json"
)
ELIGIBILITY = Path(
    "runs/case_h2_eligibility/"
    "fold_01_20261128T205337_933407Z/"
    "eligible_window_index.csv"
)

RUNS = {
    1: Path(
        "runs/case_h2_inner_teachers/inner_01/"
        "20261128T224930_815533Z"
    ),
    2: Path(
        "runs/case_h2_inner_teachers/inner_02/"
        "20261128T224930_201672Z"
    ),
    3: Path(
        "runs/case_h2_inner_teachers/inner_03/"
        "20261128T230053_024291Z"
    ),
    4: Path(
        "runs/case_h2_inner_teachers/inner_04/"
        "20261128T230109_492137Z"
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def json_file(path):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return result


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_setup(fold):
    outer = verify_fold(OUTER, 1)
    document = json_file(INNER)

    if document.get("outer_fold") != 1:
        raise RuntimeError("Wrong outer fold")

    if document.get("test_set_accessed") is not False:
        raise RuntimeError("Invalid inner-fold provenance")

    if document.get("outer_manifest_sha256") != sha256(OUTER):
        raise RuntimeError("Outer fold manifest changed")

    original = (
        Path(outer["fold_root"])
        / "manifests/train_manifest.csv"
    )

    if document.get("source_manifest_sha256") != sha256(original):
        raise RuntimeError("Original training manifest changed")

    if len(document.get("folds", [])) != 4:
        raise RuntimeError("Four inner folds required")

    record = document["folds"][fold - 1]

    if record["inner_fold"] != fold:
        raise RuntimeError("Wrong inner fold entry")

    training = set(record["training_subject_ids"])
    predicted = set(record["prediction_subject_ids"])

    expected = set(range(6, 26))
    expected_prediction = set(
        range(6 + 5 * (fold - 1), 11 + 5 * (fold - 1))
    )

    if predicted != expected_prediction:
        raise RuntimeError("Prediction subjects mismatch")

    if training != expected - predicted:
        raise RuntimeError("Training subjects mismatch")

    if training & predicted:
        raise RuntimeError("Participant leakage")

    root = (
        INNER.parent / f"inner_{fold:02d}"
    ).resolve(strict=True)

    if Path(record["dataset_root"]).resolve() != root:
        raise RuntimeError("Inner dataset root mismatch")

    if not (root / "samples").is_symlink():
        raise RuntimeError("Missing samples symlink")

    if (
        (root / "samples").resolve(strict=True)
        != (Path(outer["fold_root"]) / "samples").resolve(strict=True)
    ):
        raise RuntimeError("Samples symlink mismatch")

    for split, key in (
        ("train", "train_manifest_sha256"),
        ("validation", "validation_manifest_sha256"),
    ):
        path = root / "manifests" / f"{split}_manifest.csv"
        if sha256(path) != record[key]:
            raise RuntimeError(f"{split} manifest changed")

    # Independently ensure every source file belongs to the
    # intended subject partition.
    train_rows = csv_rows(root / "manifests/train_manifest.csv")
    val_rows = csv_rows(root / "manifests/validation_manifest.csv")

    if len(train_rows) != 120 or len(val_rows) != 40:
        raise RuntimeError("Unexpected inner recording count")

    for rows, allowed in ((train_rows, training), (val_rows, predicted)):
        names = [r["file_name"] for r in rows]

        if len(names) != len(set(names)):
            raise RuntimeError("Duplicate manifest recordings")

        if {int(r["subject_id"]) for r in rows} != allowed:
            raise RuntimeError("Manifest participant mismatch")

    if (
        {r["file_name"] for r in train_rows}
        & {r["file_name"] for r in val_rows}
    ):
        raise RuntimeError("Recording overlap")

    return record, root


def load_eligibility(fold):
    rows = csv_rows(ELIGIBILITY)
    eligible = defaultdict(list)
    expected_subjects = set(
        range(6 + 5 * (fold - 1), 11 + 5 * (fold - 1))
    )

    seen = set()

    for r in rows:
        if r["split"] != "train":
            continue

        subject = int(r["subject_id"])
        if subject not in expected_subjects:
            continue

        filename = Path(r["file_name"]).name
        current = int(r["current_window_index"])
        first = int(r["teacher_first_index"])
        last = int(r["teacher_last_index"])

        if first != current - 119 or last != current - 1:
            raise RuntimeError("Noncausal eligibility record")

        if current < 119:
            raise RuntimeError("Incomplete teacher history")

        key = (filename, current)

        if key in seen:
            raise RuntimeError("Duplicate eligibility key")

        seen.add(key)
        eligible[filename].append(current)

    if not eligible:
        raise RuntimeError("No eligible training recordings")

    return {
        name: sorted(indices)
        for name, indices in eligible.items()
    }


def predict(model, loader, device):
    dataset = loader.dataset

    if not isinstance(loader.sampler, SequentialSampler):
        raise RuntimeError("Expected sequential inference loader")

    if loader.drop_last:
        raise RuntimeError("Inference loader drops windows")

    files = dataset.base_dataset.files

    if len(files) != 40 or len(dataset) != 7140:
        raise RuntimeError("Unexpected inner prediction dataset")

    if len(dataset.window_index) != len(dataset):
        raise RuntimeError("Window-index length mismatch")

    timeline = defaultdict(dict)
    model.eval()

    with torch.inference_mode():
        offset = 0

        for batch in loader:
            batch = move(batch, device)
            output = model(batch)

            pred = torch.stack([
                output["recognition"]["continuous"][name]
                for name in ("valence", "arousal")
            ], dim=-1)

            if pred.ndim != 2 or pred.shape[1] != 2:
                raise RuntimeError("Invalid recognition output shape")

            if not torch.isfinite(pred).all():
                raise RuntimeError("Nonfinite teacher predictions")

            values = pred.cpu().numpy().astype(np.float32)

            for local, value in enumerate(values):
                file_idx, window_idx = dataset.window_index[
                    offset + local
                ]
                name = Path(files[file_idx]).name
                index = int(window_idx)

                if index in timeline[name]:
                    raise RuntimeError("Duplicate predicted window")

                timeline[name][index] = value

            offset += len(values)

    if offset != len(dataset):
        raise RuntimeError("Incomplete teacher inference")

    result = {}

    for name, points in timeline.items():
        indices = sorted(points)

        if indices != list(range(len(indices))):
            raise RuntimeError(
                f"Noncontiguous timeline: {name}"
            )

        result[name] = np.stack(
            [points[j] for j in indices]
        )

    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--inner-fold", type=int, required=True,
        choices=(1, 2, 3, 4),
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda"
    )
    p.add_argument(
        "--output-base", type=Path,
        default=Path("runs/case_h2_oof_training_cache"),
    )
    args = p.parse_args()

    if args.batch_size < 1:
        p.error("Batch size must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    record, root = verify_setup(args.inner_fold)
    eligible = load_eligibility(args.inner_fold)

    run = RUNS[args.inner_fold].resolve(strict=True)
    cfg_path = run / "config_used.json"
    protocol_path = run / "protocol.json"
    summary_path = run / "summary.json"
    checkpoint_path = run / "best.pt"

    cfg = json_file(cfg_path)
    protocol = json_file(protocol_path)
    summary = json_file(summary_path)

    for label, metadata in (("protocol", protocol), ("summary", summary)):
        if metadata.get("test_set_accessed") is not False:
            raise RuntimeError(f"{label}: invalid test provenance")

        if metadata.get("inner_fold") != args.inner_fold:
            raise RuntimeError(f"{label}: wrong inner fold")

        if metadata.get("training_subject_ids") != (
            record["training_subject_ids"]
        ):
            raise RuntimeError(f"{label}: training participants differ")

        if metadata.get("prediction_subject_ids") != (
            record["prediction_subject_ids"]
        ):
            raise RuntimeError(f"{label}: prediction participants differ")

    if protocol.get("model_class") != "FixedNoHistoryB2":
        raise RuntimeError("Wrong teacher model")

    if protocol.get("checkpoint_selection") != (
        "fixed_final_epoch_no_heldout_selection"
    ):
        raise RuntimeError("Teacher checkpoint selected on held-out labels")

    if protocol.get("heldout_evaluation") != (
        "post_freeze_diagnostic_only"
    ):
        raise RuntimeError("Unexpected teacher evaluation policy")

    if protocol.get("inner_manifest_sha256") != sha256(INNER):
        raise RuntimeError("Inner manifest hash mismatch")

    if protocol.get("outer_manifest_sha256") != sha256(OUTER):
        raise RuntimeError("Outer manifest hash mismatch")

    for filename, expected in protocol["source_hashes"].items():
        path = Path(filename)

        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(
                f"Training source hash mismatch: {filename}"
            )

    if sha256(checkpoint_path) != summary["best_checkpoint_sha256"]:
        raise RuntimeError("Teacher checkpoint hash mismatch")

    if summary["best_epoch"] != 3:
        raise RuntimeError("Expected fixed epoch-3 teacher")

    if summary["epochs_completed"] != 3:
        raise RuntimeError("Incomplete teacher training")

    if cfg["history"]["enabled"] is not False:
        raise RuntimeError("Teacher uses historical emotion labels")

    if cfg["history_encoder"]["enabled"] is not False:
        raise RuntimeError("Unexpected teacher history encoder")

    if Path(cfg["dataset"]["root_dir"]).resolve() != root:
        raise RuntimeError("Teacher dataset root mismatch")

    device = torch.device(args.device)
    cfg["training"]["batch_size"] = args.batch_size

    _, loader = build_dataloaders(to_namespace(cfg), device)

    actual_subjects = {
        int(Path(name).name.split("_")[1])
        for name in loader.dataset.base_dataset.files
    }

    if actual_subjects != set(record["prediction_subject_ids"]):
        raise RuntimeError("Prediction loader participant mismatch")

    model = FixedNoHistoryB2(to_namespace(cfg)).to(device)

    if (
        model.history_enabled is not False
        or model.history_encoder is not None
        or model.history_injection is not None
    ):
        raise RuntimeError("Teacher unexpectedly consumes VA labels")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if int(checkpoint["epoch"]) != 3:
        raise RuntimeError("Checkpoint is not the fixed epoch-3 model")

    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )

    # Verify the physiology-only model is independent of
    # annotation tensors, not merely that history is disabled.
    first_batch = move(next(iter(loader)), device)
    model.eval()

    with torch.inference_mode():
        baseline = model(first_batch)["recognition"]["continuous"]

        modified = dict(first_batch)
        modified["continuous_labels"] = {
            name: torch.full_like(value, 123.0)
            for name, value in first_batch["continuous_labels"].items()
        }

        for key in ("recognition_targets", "forecast_targets"):
            copied = dict(first_batch[key])
            copied["continuous"] = {
                name: torch.full_like(value, -123.0)
                for name, value in first_batch[key]["continuous"].items()
            }
            modified[key] = copied

        altered = model(modified)["recognition"]["continuous"]

        for label in ("valence", "arousal"):
            torch.testing.assert_close(
                baseline[label], altered[label],
                rtol=1e-6, atol=1e-6,
            )

    print("PASS: teacher recognition is label-independent", flush=True)

    timelines = predict(model, loader, device)
    del model

    if not set(eligible).issubset(set(timelines)):
        raise RuntimeError("Missing eligible recording predictions")

    results = {}
    count = 0

    for filename, indices in sorted(eligible.items()):
        timeline = timelines[filename]
        n = len(timeline)

        histories = []

        for current in indices:
            if not 119 <= current < n:
                raise RuntimeError("Invalid eligible current index")

            history = timeline[current - 119:current]

            if history.shape != (119, 2):
                raise RuntimeError("History shape mismatch")

            histories.append(history)

        history_array = np.stack(histories).astype(np.float32)

        if not np.isfinite(history_array).all():
            raise RuntimeError("Nonfinite predicted history")

        results[filename] = {
            "window_index": np.asarray(indices, dtype=np.int32),
            "predicted_history": history_array,
            "teacher_timeline": timeline,
        }

        count += len(indices)

    if count <= 0:
        raise RuntimeError("No histories generated")

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output = (
        args.output_base
        / f"inner_{args.inner_fold:02d}_{timestamp}"
    )
    output.mkdir(parents=True, exist_ok=False)
    predictions_dir = output / "predictions"
    predictions_dir.mkdir()

    entries = []

    for filename, values in sorted(results.items()):
        path = predictions_dir / filename
        np.savez_compressed(path, **values)

        entries.append({
            "file_name": filename,
            "n_eligible": len(values["window_index"]),
            "cache_sha256": sha256(path),
        })

    manifest = {
        "experiment": "CASE H2 out-of-fold training histories",
        "outer_fold": 1,
        "inner_fold": args.inner_fold,
        "split": "train",
        "checkpoint_policy": (
            "fixed_final_epoch_no_heldout_selection"
        ),
        "training_subject_ids": record["training_subject_ids"],
        "prediction_subject_ids": record["prediction_subject_ids"],
        "n_eligible": count,
        "history_shape_per_sample": [119, 2],
        "teacher_checkpoint_sha256": sha256(checkpoint_path),
        "teacher_config_sha256": sha256(cfg_path),
        "teacher_protocol_sha256": sha256(protocol_path),
        "inner_manifest_sha256": sha256(INNER),
        "outer_manifest_sha256": sha256(OUTER),
        "eligibility_index_sha256": sha256(ELIGIBILITY),
        "source_sha256": sha256(Path(__file__)),
        "test_set_accessed": False,
        "recordings": entries,
    }

    (output / "cache_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("H2 INNER OOF CACHE PASS", flush=True)
    print("Inner fold:", args.inner_fold, flush=True)
    print("Predicted histories:", count, flush=True)
    print("Recordings with eligible histories:", len(entries), flush=True)
    print("Output:", output, flush=True)
    print("Checkpoint:", sha256(checkpoint_path), flush=True)
    print("No H2 student training performed", flush=True)


if __name__ == "__main__":
    main()
