#!/usr/bin/env python3
"""Read-only CASE subject-split, stimulus-coverage, window-alignment and label audit.

Run from the thesis repository root:
  python tools/diagnostics/audit_case_split_and_labels.py \
      --dataset-root datasets/case_processed \
      --output-dir runs/case_dataset_audit/20261125

Uses only train/validation by default; test metadata are not accessed unless
explicitly requested via --include-test (not recommended before model freeze).
Requires numpy; uses standard-library modules otherwise.

Outputs a JSON machine-readable report and Markdown thesis-analysis summary.
Original .npz files, manifests, checkpoints, and configs are never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LABELS = ("valence", "arousal")
SPLITS = ("train", "validation")


def find_manifest(root: Path, split: str) -> Path:
    path = root / "manifests" / f"{split}_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest: {path}")
    return path


def read_manifest(root: Path, split: str) -> list[dict]:
    with find_manifest(root, split).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty manifest for {split}")
    for row in rows:
        if not {"subject_id", "file_name"}.issubset(row):
            raise ValueError(f"Missing subject_id or file_name column: {split}")
    return rows


def parse_metadata(array: np.ndarray) -> dict:
    value = array.item() if np.asarray(array).shape == () else str(array)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    result = json.loads(str(value))
    if not isinstance(result, dict):
        raise ValueError("metadata must decode to a JSON object")
    return result


def check_overlap(x: np.ndarray, history: np.ndarray, future: np.ndarray, file: Path) -> None:
    if x.ndim != 3 or history.ndim != 3 or future.ndim != 3:
        raise ValueError(f"Expected rank-3 X/history/y: {file}")
    n, t, channels = x.shape
    if n < 1 or history.shape != (n, t, 2) or future.shape[0] != n or future.shape[2] != 2:
        raise ValueError(f"Mismatched window shapes: {file}")
    if t != 120 or channels != 8 or future.shape[1] != 20:
        raise ValueError(f"Unexpected CASE contract {x.shape}, {future.shape}: {file}")
    for label, values in (("X", x), ("history", history), ("y", future)):
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {label}: {file}")
    if n > 1:
        tests = (
            (x[:-1, 1:], x[1:, :-1], "input overlap"),
            (history[:-1, 1:], history[1:, :-1], "label history overlap"),
            (future[:-1, 1:], future[1:, :-1], "forecast overlap"),
            (future[:-1, 0, :], history[1:, -1, :], "future/next-history alignment"),
        )
        for a, b, desc in tests:
            if not np.allclose(a, b, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Failed {desc}: {file}")


def reconstruct_timeline(history: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Reconstruct unique VA samples from stride-one overlapping windows.

    First window contributes all history samples; each forecast contributes its
    first timestep; final forecast contributes its remaining timesteps.
    """
    return np.concatenate((history[0], future[:, 0, :], future[-1, 1:, :]), axis=0)


def moments(seq: np.ndarray) -> dict:
    return {name: {"mean": float(np.mean(seq[:, i])),
                   "std": float(np.std(seq[:, i])),
                   "min": float(np.min(seq[:, i])),
                   "max": float(np.max(seq[:, i]))}
            for i, name in enumerate(LABELS)}


def calculate(root: Path, splits: tuple[str, ...]) -> dict:
    rows_by_split = {split: read_manifest(root, split) for split in splits}
    groups: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    subject_groups: dict[str, dict[int, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    subject_videos: dict[str, dict[int, dict[int, str]]] = defaultdict(lambda: defaultdict(dict))
    file_sets = {}
    person_sets = {}
    counts = {}

    for split, rows in rows_by_split.items():
        file_sets[split] = {r["file_name"] for r in rows}
        person_sets[split] = {int(r["subject_id"]) for r in rows}
        if len(file_sets[split]) != len(rows):
            raise ValueError(f"Duplicate manifest file entry: {split}")
        total_windows = 0
        for row in rows:
            path = root / "samples" / row["file_name"]
            with np.load(path, allow_pickle=True) as data:
                needed = {"X", "y", "label_history", "metadata", "subject_id", "video_id"}
                if not needed.issubset(data.files):
                    raise ValueError(f"Missing NPZ keys {needed - set(data.files)}: {path}")
                x = data["X"]
                history = data["label_history"]
                future = data["y"]
                meta = parse_metadata(data["metadata"])
                check_overlap(x, history, future, path)
                sid = int(row["subject_id"])
                vid = int(np.asarray(data["video_id"]).item())
                if int(np.asarray(data["subject_id"]).item()) != sid or int(meta["subject_id"]) != sid:
                    raise ValueError(f"Subject mismatch: {path}")
                if int(meta["video_id"]) != vid:
                    raise ValueError(f"Video mismatch: {path}")
                name = str(meta["video_name"])
                if vid in subject_videos[split][sid]:
                    raise ValueError(f"Duplicate video ID for subject {sid} in {split}")
                subject_videos[split][sid][vid] = name
                timeline = reconstruct_timeline(history, future)
                expected = len(history[0]) + len(future) + future.shape[1] - 1
                if timeline.shape != (expected, 2):
                    raise ValueError(f"Unexpected reconstructed timeline length: {path}")
                groups[split][name].append(timeline)
                subject_groups[split][sid].append(timeline)
                total_windows += len(x)
        counts[split] = {"participants": len(person_sets[split]), "files": len(rows), "windows": total_windows,
                         "participant_ids": sorted(person_sets[split])}

    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            if person_sets[a] & person_sets[b]:
                raise ValueError(f"Subject leakage: {a} vs {b}")
            if file_sets[a] & file_sets[b]:
                raise ValueError(f"File leakage: {a} vs {b}")

    per_video = {}
    per_subject = {}
    for split in splits:
        per_video[split] = {}
        for name, timelines in sorted(groups[split].items()):
            combined = np.concatenate(timelines, axis=0)
            per_video[split][name] = {"participants": len(timelines), "samples": len(combined), **moments(combined)}
        per_subject[split] = {}
        for sid, timelines in sorted(subject_groups[split].items()):
            combined = np.concatenate(timelines, axis=0)
            per_subject[split][str(sid)] = {"videos": len(timelines), "samples": len(combined), **moments(combined)}

    video_signatures = {split: {str(sid): sorted([(vid, name) for vid, name in vids.items()])
                                      for sid, vids in sorted(subject_videos[split].items())}
                        for split in splits}
    unique_sets = {tuple((vid, name) for vid, name in signature)
                   for subjects in video_signatures.values() for signature in subjects.values()}
    comparisons = {}
    if "train" in splits and "validation" in splits:
        for video in sorted(set(per_video["train"]) & set(per_video["validation"])):
            comparisons[video] = {label: {
                "validation_minus_train_mean": per_video["validation"][video][label]["mean"] - per_video["train"][video][label]["mean"]}
                for label in LABELS}
    return {
        "audit_version": "1.0", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root), "splits": counts,
        "checks": {"subject_disjoint": True, "file_disjoint": True,
                   "all_files_window_alignment_and_finite": True,
                   "unique_video_sets": len(unique_sets),
                   "same_video_set_for_all_analyzed_subjects": len(unique_sets) == 1},
        "video_signatures": video_signatures,
        "by_video": per_video, "by_subject": per_subject,
        "train_validation_video_mean_differences": comparisons,
        "limitations": [
            "Only requested splits inspected; held-out test should remain unopened during model selection.",
            "Video order is not established by this video-ID/set audit.",
            "Timeline reconstruction assumes stride-one windows; checked through adjacent overlap.",
            "These statistics do not establish raw-recording time alignment or normalization causality.",
            "Label distributions alone cannot identify causes of model generalization error.",
            "Variance and mean aggregated across time are descriptive, not independent participant-level replicates.",
        ],
    }


def fmt(x: float) -> str:
    return f"{x:+.3f}"


def make_markdown(report: dict) -> str:
    splits = report["splits"]
    lines = ["# CASE dataset integrity and affect-distribution audit", "",
             "**Status:** Reproducible, read-only audit of the requested processed-data splits.  ",
             f"**Generated UTC:** {report['generated_utc']}  ",
             f"**Dataset root:** `{report['dataset_root']}`", "",
             "## Scope and validity", "",
             "This audit checks manifest subject/file disjointness, exported window shapes and overlap, "
             "actual per-subject stimulus membership, and valence/arousal distributions reconstructed "
             "from unique timestamps in overlapping windows. It does not evaluate model quality or claim "
             "causal preprocessing. Its results describe the currently exported CASE data.", "",
             "## Split summary", "",
             "| Split | Participants | Files | Windows | Participant IDs |",
             "|---|---:|---:|---:|---|"]
    for split, c in splits.items():
        lines.append(f"| {split} | {c['participants']} | {c['files']} | {c['windows']} | {', '.join(map(str, c['participant_ids']))} |")
    lines += ["", f"**Subject disjoint:** {report['checks']['subject_disjoint']}; "
              f"**file disjoint:** {report['checks']['file_disjoint']}; "
              f"**exported window alignment:** {report['checks']['all_files_window_alignment_and_finite']}; "
              f"**unique video sets:** {report['checks']['unique_video_sets']}.", "",
              "## Stimulus and emotion-label distributions", "",
              "| Video | Split | Participants | Valence mean | Valence SD | Arousal mean | Arousal SD |",
              "|---|---|---:|---:|---:|---:|---:|"]
    names = sorted({name for group in report["by_video"].values() for name in group})
    for name in names:
        for split in splits:
            if name not in report["by_video"][split]:
                continue
            d = report["by_video"][split][name]
            lines.append(f"| {name} | {split} | {d['participants']} | {fmt(d['valence']['mean'])} | "
                         f"{d['valence']['std']:.3f} | {fmt(d['arousal']['mean'])} | {d['arousal']['std']:.3f} |")
    lines += ["", "## Participant label distributions", "",
              "| Split | Subject | Valence mean | Valence SD | Arousal mean | Arousal SD |",
              "|---|---:|---:|---:|---:|---:|"]
    for split, people in report["by_subject"].items():
        for sid, d in people.items():
            lines.append(f"| {split} | {sid} | {fmt(d['valence']['mean'])} | {d['valence']['std']:.3f} | "
                         f"{fmt(d['arousal']['mean'])} | {d['arousal']['std']:.3f} |")
    lines += ["", "## Interpretive limitations", ""]
    lines += [f"- {s}" for s in report["limitations"]]
    lines += ["", "## Reproduction", "", "```bash",
              "python tools/diagnostics/audit_case_split_and_labels.py \\",
              "  --dataset-root datasets/case_processed \\",
              "  --output-dir runs/case_dataset_audit/20261125", "```", "",
              "Use the generated JSON as the machine-readable source for tables and figures. "
              "Do not treat the five validation participants as statistically equivalent to thousands of independent windows.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/case_processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/case_dataset_audit/20261125"))
    parser.add_argument("--include-test", action="store_true", help="Explicit opt-in; avoid before final model freeze")
    args = parser.parse_args()
    splits = SPLITS + (("test",) if args.include_test else ())
    report = calculate(args.dataset_root, splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "case_split_label_audit.json"
    md_path = args.output_dir / "case_split_label_audit.md"
    for file in (json_path, md_path):
        if file.exists():
            raise FileExistsError(f"Refusing to overwrite existing report: {file}")
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(make_markdown(report), encoding="utf-8")
    print("AUDIT PASS", json.dumps(report["checks"], sort_keys=True))
    for split, counts in report["splits"].items():
        print(f"{split}: {counts['participants']} subjects, {counts['files']} files, {counts['windows']} windows")
    print("Saved", json_path, "and", md_path)


if __name__ == "__main__":
    main()
