"""Read-only CASE-V1/V2 B2 comparison on identical Fold-1 validation windows.

Historical checkpoint comparison, NOT a controlled training-budget experiment.
Never accesses sealed participants 26-30.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.diagnostics.evaluate_case_v2_b2_checkpoint import metrics, move

LABELS = ("valence", "arousal")
TASKS = ("recognition", "forecasting", "recognition_hold")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matching_keys(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    keys = set()
    for row in rows:
        subject = int(row["subject_id"])
        video = int(row["video_id"])
        index = int(row["v1_window_start"])
        offset = int(row["frame_start"])

        require(1 <= subject <= 5, "Invalid validation participant")
        require(1 <= video <= 8, "Invalid video")
        require(index >= 1 and offset == index - 1,
                "Nonmatching V1/V2 window index")

        key = subject, video, index
        require(key not in keys, f"Duplicate window: {key}")
        keys.add(key)

    require(len(keys) == 7100, f"Expected 7100 windows, found {len(keys)}")
    require(len({(s, v) for s, v, _ in keys}) == 40,
            "Expected 40 subject-video files")
    return keys


def select_v1_windows(dataset, required):
    selected, found = [], set()

    for position, (file_id, window_id) in enumerate(dataset.window_index):
        filename = dataset.base_dataset.files[file_id].name
        fields = filename.removesuffix(".npz").split("_")

        require(len(fields) == 4 and fields[0] == "sub"
                and fields[2] == "vid",
                f"Unexpected V1 filename: {filename}")

        subject, video = int(fields[1]), int(fields[3])
        key = subject, video, window_id

        if key in required:
            require(key not in found, f"Duplicate V1 window {key}")
            found.add(key)
            selected.append((position, subject))

    require(found == required,
            f"V1-V2 matching failed: {len(required-found)} missing windows")
    return selected


def make_records():
    return {
        task: {
            label: {"truth": [], "prediction": []}
            for label in LABELS
        }
        for task in TASKS
    }


def append(records, task, label, y, p):
    records[task][label]["truth"].append(np.asarray(y))
    records[task][label]["prediction"].append(np.asarray(p))


def summarize(records):
    return {
        task: {
            label: metrics(
                np.concatenate(record["truth"]),
                np.concatenate(record["prediction"]),
            )
            for label, record in channels.items()
        }
        for task, channels in records.items()
    }


def evaluate_v1(model, dataset, selected, batch_size, device):
    import torch
    from torch.utils.data import DataLoader, Subset
    from datasets.loaders.collate import collate

    loader = DataLoader(
        Subset(dataset, [position for position, _ in selected]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    overall = make_records()
    per_subject = defaultdict(make_records)
    changes = {
        label: {"truth": [], "prediction": []}
        for label in LABELS
    }
    variations = {
        label: {"truth": [], "prediction": []}
        for label in LABELS
    }
    horizons = {
        label: [
            {"truth": [], "prediction": []} for _ in range(20)
        ]
        for label in LABELS
    }

    completed = 0
    model.eval()

    with torch.inference_mode():
        for batch_id, batch in enumerate(loader, 1):
            n = len(batch["recognition_targets"]["continuous"]["valence"])
            subjects = [
                subject for _, subject
                in selected[completed:completed+n]
            ]
            require(len(subjects) == n, "Batch-index mismatch")

            batch = move(batch, device)
            predictions = model(batch)

            for label in LABELS:
                rec = predictions["recognition"]["continuous"][label]
                ry = batch["recognition_targets"]["continuous"][label]
                fore = predictions["forecasting"]["continuous"][label]
                fy = batch["forecast_targets"]["continuous"][label]

                rec = rec.detach().cpu().numpy()
                ry = ry.detach().cpu().numpy()
                fore = fore.detach().cpu().numpy()
                fy = fy.detach().cpu().numpy()

                require(rec.shape == ry.shape == (n,),
                        f"Recognition shape mismatch: {label}")
                require(fore.shape == fy.shape == (n, 20),
                        f"Forecast shape mismatch: {label}")

                hold = np.repeat(rec[:, None], 20, axis=1)

                for task, truth, pred in (
                    ("recognition", ry, rec),
                    ("forecasting", fy, fore),
                    ("recognition_hold", fy, hold),
                ):
                    append(overall, task, label, truth, pred)

                    for i, subject in enumerate(subjects):
                        append(
                            per_subject[subject],
                            task, label,
                            truth[i:i+1], pred[i:i+1],
                        )

                changes[label]["truth"].append(fy - fy[:, :1])
                changes[label]["prediction"].append(fore - fore[:, :1])
                variations[label]["truth"].append(fy.std(axis=1))
                variations[label]["prediction"].append(fore.std(axis=1))

                for h in range(20):
                    horizons[label][h]["truth"].append(fy[:, h])
                    horizons[label][h]["prediction"].append(fore[:, h])

            completed += n

            if batch_id <= 2 or batch_id % 250 == 0:
                print(
                    f"V1 MATCHED: batches={batch_id} windows={completed}",
                    flush=True,
                )

    require(completed == 7100, "Incomplete V1 matched evaluation")

    global_metrics = summarize(overall)

    change_metrics = {
        label: metrics(
            np.concatenate(records["truth"]),
            np.concatenate(records["prediction"]),
        )
        for label, records in changes.items()
    }

    variation_metrics = {}

    for label, records in variations.items():
        truth_std = float(np.concatenate(records["truth"]).mean())
        pred_std = float(np.concatenate(records["prediction"]).mean())
        variation_metrics[label] = {
            "mean_true_within_window_sd": truth_std,
            "mean_pred_within_window_sd": pred_std,
            "within_window_sd_ratio": (
                pred_std / truth_std if truth_std > 0 else None
            ),
        }

    objective = sum(
        global_metrics[task][label]["mse"]
        for task in ("recognition", "forecasting")
        for label in LABELS
    )

    return {
        "windows": completed,
        "subjects": sorted(per_subject),
        "checkpoint_objective_mse": objective,
        "global": global_metrics,
        "per_subject": {
            str(subject): summarize(records)
            for subject, records in sorted(per_subject.items())
        },
        "within_horizon_change": change_metrics,
        "per_window_trajectory_variation": variation_metrics,
        "per_horizon": {
            label: [
                metrics(
                    np.concatenate(record["truth"]),
                    np.concatenate(record["prediction"]),
                )
                for record in horizons[label]
            ]
            for label in LABELS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in (
        "v1-run", "v2-run", "v1-data", "v2-manifest",
        "v2-diagnostics", "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)

    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    require(args.batch_size > 0, "Invalid batch size")
    require(not args.output_dir.exists(),
            "Refusing to overwrite an existing report")

    import torch
    from datasets.wrappers.case_training_dataset import CaseTrainingDataset
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2

    require(torch.cuda.is_available(), "Run through SLURM on a GPU node")

    required = matching_keys(args.v2_manifest)

    dataset = CaseTrainingDataset(args.v1_data, split="val")
    selected = select_v1_windows(dataset, required)

    require(len(dataset) == 7140, "V1 validation size mismatch")
    require(len(selected) == 7100, "Matched window count mismatch")

    v1_config = json.loads(
        (args.v1_run / "config_used.json").read_text()
    )
    v1_summary = json.loads(
        (args.v1_run / "summary.json").read_text()
    )
    v2_summary = json.loads(
        (args.v2_run / "summary.json").read_text()
    )
    v2_protocol = json.loads(
        (args.v2_run / "protocol.json").read_text()
    )

    require(
        v1_summary["training_subject_ids"] == list(range(6, 26)),
        "V1 training subject mismatch",
    )
    require(
        v1_summary["validation_subject_ids"] == list(range(1, 6)),
        "V1 validation subject mismatch",
    )
    require(
        v1_config["history"]["enabled"] is False,
        "V1 privileged history must be disabled",
    )
    require(
        Path(v1_config["dataset"]["root_dir"]).resolve()
        == args.v1_data.resolve(),
        "V1 dataset path mismatch",
    )
    require(
        v1_summary["best_epoch"] == 2
        and v2_summary["best_epoch"] == 1,
        "Unexpected checkpoint epochs",
    )

    checkpoint = torch.load(
        args.v1_run / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    require(
        checkpoint["epoch"] == v1_summary["best_epoch"],
        "V1 checkpoint epoch mismatch",
    )

    model = FixedNoHistoryB2(to_namespace(v1_config))
    require(model.history_enabled is False,
            "Unexpected emotion-history pathway")
    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    model = model.to("cuda").eval()

    v1 = evaluate_v1(
        model, dataset, selected,
        args.batch_size, torch.device("cuda"),
    )

    v2_document = json.loads(
        (args.v2_diagnostics / "diagnostics.json").read_text()
    )

    require(
        v2_document.get("sealed_test_accessed") is False,
        "V2 test isolation unverified",
    )

    v2 = v2_document["splits"]["validation"]

    require(
        v1["windows"] == v2["windows"] == 7100,
        "V1/V2 validation size mismatch",
    )
    require(
        set(map(int, v2["subjects"])) == set(v1["subjects"]),
        "Subject mismatch",
    )
    require(
        abs(
            v2["checkpoint_objective_mse"]
            - v2_summary["best_validation_combined_mse"]
        ) < 1e-5,
        "V2 checkpoint validation mismatch",
    )

    comparison = []

    for task in TASKS:
        for label in LABELS:
            a = v1["global"][task][label]
            b = v2["global"][task][label]
            comparison.append({
                "task": task,
                "channel": label,
                "v1_mse": a["mse"],
                "v2_mse": b["mse"],
                "v2_minus_v1_mse": b["mse"] - a["mse"],
                "v1_ccc": a["ccc"],
                "v2_ccc": b["ccc"],
            })

    report = {
        "status": "MATCHED_WINDOW_EVALUATION_COMPLETE",
        "matched_windows": 7100,
        "comparison_type": "historical checkpoint, not controlled training",
        "v1_checkpoint_epoch": v1_summary["best_epoch"],
        "v2_checkpoint_epoch": v2_summary["best_epoch"],
        "v1_batch_size": v1_config["training"]["batch_size"],
        "v2_batch_size": v2_protocol["config"]["training"]["batch_size"],
        "v1_dropout": v1_config["model"]["dropout"],
        "v2_dropout": v2_protocol["config"]["model"]["dropout"],
        "v1": v1,
        "v2_validation": v2,
        "comparison": comparison,
        "v1_checkpoint_sha256": hashlib.sha256(
            (args.v1_run / "best.pt").read_bytes()
        ).hexdigest(),
        "v2_checkpoint_sha256": v2_document["checkpoint_sha256"],
        "v2_manifest_sha256": hashlib.sha256(
            args.v2_manifest.read_bytes()
        ).hexdigest(),
        "sealed_test_accessed": False,
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)

    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    with (args.output_dir / "metrics.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(comparison[0])
        )
        writer.writeheader()
        writer.writerows(comparison)

    lines = [
        "# CASE-V1 vs CASE-V2 — Matched Fold-1 B2 comparison",
        "",
        "7,100 matched windows from participants 1–5.",
        "",
        "**Historical checkpoints, not controlled training.**",
        "The models differ in epochs, batch size, dropout and encoder capacity.",
        "",
        "| Task | Channel | V1 MSE | V2 MSE | V2−V1 | V1 CCC | V2 CCC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for item in comparison:
        lines.append(
            f"| {item['task']} | {item['channel']} | "
            f"{item['v1_mse']:.6f} | {item['v2_mse']:.6f} | "
            f"{item['v2_minus_v1_mse']:+.6f} | "
            f"{item['v1_ccc']:.4f} | {item['v2_ccc']:.4f} |"
        )

    lines += ["", "## Future-change and trajectory variation", ""]

    for label in LABELS:
        for name, result in (("V1", v1), ("V2", v2)):
            change = result["within_horizon_change"][label]["ccc"]
            ratio = result[
                "per_window_trajectory_variation"
            ][label]["within_window_sd_ratio"]

            lines.append(
                f"- {name} {label}: change CCC={change:.7f}; "
                f"trajectory SD ratio={ratio:.6f}"
            )

    lines += [
        "",
        "No sealed subjects accessed.",
        "Detailed subject/horizon metrics are in comparison.json.",
        "",
    ]

    (args.output_dir / "comparison.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("MATCHED_WINDOW_EVALUATION_COMPLETE", flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
