"""Build separate causal artifacts from CASE DAQ and matched legacy targets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import yaml

from datasets.preprocessing.case_author_pipeline import CaseAuthorPipeline
from datasets.preprocessing.case_causal import (
    CHANNELS, FORECAST_STEPS, HISTORY_STEPS, VERSION, fit_training_scaler,
    normalize_frames, past_only_frames, sha256_stream, validate_split,
)


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def parse_config(payload):
    config = yaml.safe_load(payload)
    fields = {
        "version", "fold", "train_subjects", "validation_subjects", "normalization",
        "prefix_min_count", "epsilon", "max_sample_age_ms",
    }
    if not isinstance(config, dict) or set(config) != fields:
        raise ValueError("Invalid CASE config fields")
    if (config["version"] != VERSION or not isinstance(config["fold"], str)
            or not config["fold"].strip()):
        raise ValueError("Invalid CASE preprocessing version or fold")
    validate_split(config["train_subjects"], config["validation_subjects"])
    if config["normalization"] not in ("train_fitted_fixed", "causal_prefix"):
        raise ValueError("Invalid CASE normalization")
    if type(config["prefix_min_count"]) is not int or config["prefix_min_count"] < 2:
        raise ValueError("Invalid prefix_min_count")
    epsilon, max_age = config["epsilon"], config["max_sample_age_ms"]
    if (any(type(value) not in (int, float) for value in (epsilon, max_age))
            or not np.isfinite([epsilon, max_age]).all() or epsilon <= 0 or max_age < 0):
        raise ValueError("Invalid CASE normalization or sample age")
    return config


def read_acquisition(path, config):
    return parse_acquisition(path.read_bytes(), config)


def parse_acquisition(payload, config):
    """Bounds come from acquisition metadata known at the observation time."""
    rows = json.loads(payload)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty CASE acquisition record list")
    expected = set(config["train_subjects"] + config["validation_subjects"])
    by_subject = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or "subject_id" not in row:
            raise ValueError("Invalid CASE acquisition record")
        subject = row["subject_id"]
        if type(subject) is not int or subject not in expected:
            raise ValueError("Unexpected or sealed CASE subject in acquisition manifest")
        if set(row) != {"subject_id", "video_id", "start_ms", "end_ms"}:
            raise ValueError("Invalid CASE acquisition fields")
        video = row["video_id"]
        if type(video) is not int or not 1 <= video <= 8 or (subject, video) in seen:
            raise ValueError("Invalid or duplicate CASE video")
        start, end = row["start_ms"], row["end_ms"]
        if (any(type(value) not in (int, float) for value in (start, end))
                or not np.isfinite([start, end]).all() or not 0 <= start < end):
            raise ValueError("Invalid CASE acquisition interval")
        by_subject.setdefault(subject, []).append(row)
        seen.add((subject, video))
    if set(by_subject) != expected:
        raise ValueError("Acquisition manifest does not cover the configured fold")
    for videos in by_subject.values():
        videos.sort(key=lambda row: row["start_ms"])
        if any(left["end_ms"] > right["start_ms"] for left, right in zip(videos, videos[1:])):
            raise ValueError("Overlapping CASE acquisition intervals")
    return by_subject


def source_file(root, relative):
    file = root / relative
    if file.resolve() != file or not file.is_file():
        raise ValueError(f"Expected a direct CASE source file: {file}")
    return file


def subject_videos(by_subject, subjects, raw_root, legacy_root, max_age_ms):
    for subject in subjects:
        raw = source_file(raw_root, Path("physiological") / f"sub{subject}_DAQ.txt")
        with raw.open("rb") as stream:
            raw_identity = sha256_stream(stream)
            stream.seek(0)
            volts = pd.read_csv(stream, sep="\t", header=None, usecols=range(9))
        calibrated = CaseAuthorPipeline.convert_physiology_units(volts).to_numpy(dtype=np.float64)
        for row in by_subject[subject]:
            video = row["video_id"]
            name = f"sub_{subject:02d}_vid_{video:02d}.npz"
            timing_file = source_file(legacy_root, Path("processed_v2/sequences") / name)
            with timing_file.open("rb") as stream:
                timing_hash = sha256_stream(stream)
                stream.seek(0)
                with np.load(stream, allow_pickle=False) as archive:
                    if (archive["subject_id"].item(), archive["video_id"].item()) != (subject, video):
                        raise ValueError("Legacy timing identity mismatch")
                    if archive["v1_frame_index_offset"].item() != 1:
                        raise ValueError("Unsupported legacy timing index")
                    ticks = archive["timestamps_ms"]
            if not np.issubdtype(ticks.dtype, np.integer) or ticks.ndim != 1:
                raise ValueError("Legacy timing must use integer milliseconds")
            # Match legacy keys by timestamp and index. No legacy physiology arrays are read.
            frames = past_only_frames(
                calibrated[:, 0], calibrated[:, 1:], ticks,
                start_ms=row["start_ms"], end_ms=row["end_ms"], max_age_ms=max_age_ms,
            )
            yield row, ticks, frames, name, raw_identity, timing_hash


def valid_window_starts(valid):
    """Return V1 logical starts, with frame zero corresponding to V1 start one."""
    counts = np.r_[0, np.cumsum(valid, dtype=np.int64)]
    return np.flatnonzero(counts[HISTORY_STEPS:] - counts[:-HISTORY_STEPS] == HISTORY_STEPS) + 1


def build(config_path, acquisition, raw_root, legacy_root, output_root):
    config_bytes = config_path.read_bytes()
    acquisition_bytes = acquisition.read_bytes()
    config = parse_config(config_bytes)
    by_subject = parse_acquisition(acquisition_bytes, config)
    raw_root, legacy_root, output_root = (p.resolve() for p in (raw_root, legacy_root, output_root))
    output = output_root / VERSION
    for source in (raw_root, legacy_root, config_path.resolve(), acquisition.resolve()):
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Output must be separate from CASE source paths")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    train, validation = config["train_subjects"], config["validation_subjects"]
    max_age = config["max_sample_age_ms"]
    fit_sources = []
    fit_counts = {}

    def training_frames():
        for row, _, frames, name, raw_hash, timing_hash in subject_videos(
            by_subject, train, raw_root, legacy_root, max_age
        ):
            fit_sources.append((name, raw_hash, timing_hash))
            fit_counts[name] = int(frames.valid.sum())
            yield row["subject_id"], frames

    scaler = fit_training_scaler(train, validation, training_frames())
    training_identities = {name: (raw, timing) for name, raw, timing in fit_sources}
    repository = Path(__file__).resolve().parents[2]
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()
    code_files = (
        "tools/case_causal/build.py", "datasets/preprocessing/case_causal.py",
        "datasets/preprocessing/case_author_pipeline.py",
        "datasets/wrappers/case_causal_dataset.py",
    )
    manifest = {
        "config": config,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "acquisition_sha256": hashlib.sha256(acquisition_bytes).hexdigest(),
        "source_revision": source_revision,
        "source_sha256": {file: digest(repository / file) for file in code_files},
        "contract": "last same-video raw support at or before each 1 ms grid point",
        "target_contract": "legacy CASE-V1 labels; same timestamp and logical V1 start",
        "channels": list(CHANNELS),
        "scaler": {**vars(scaler), "ddof": 1, "fit_endpoint_counts": fit_counts},
        "sequences": [],
    }

    output.mkdir(parents=True, exist_ok=False)
    for split, subjects in (("train", train), ("validation", validation)):
        total_windows = 0
        for row, ticks, frames, name, raw_hash, timing_hash in subject_videos(
            by_subject, subjects, raw_root, legacy_root, max_age
        ):
            if split == "train" and training_identities[name] != (raw_hash, timing_hash):
                raise ValueError("Training physiology or timing changed after scaler fit")
            target_file = source_file(legacy_root, Path("processed/samples") / name)
            with target_file.open("rb") as stream:
                target_hash = sha256_stream(stream)
                stream.seek(0)
                with np.load(stream, allow_pickle=False) as legacy:
                    if (legacy["subject_id"].item(), legacy["video_id"].item()) != (row["subject_id"], row["video_id"]):
                        raise ValueError("Legacy target identity mismatch")
                    history, future = legacy["label_history"], legacy["y"]
            n = future.shape[0] if future.ndim == 3 else 0
            if (n < 2 or history.shape != (n, HISTORY_STEPS, 2)
                    or future.shape != (n, FORECAST_STEPS, 2)
                    or len(ticks) != n + HISTORY_STEPS - 2
                    or not np.isfinite(history).all() or not np.isfinite(future).all()):
                raise ValueError("Legacy targets do not match waveform timing")
            starts = valid_window_starts(frames.valid)
            normalized = normalize_frames(
                frames, scaler, method=config["normalization"],
                epsilon=config["epsilon"], prefix_min_count=config["prefix_min_count"],
            )
            payload = output / name
            np.savez(
                payload, waveform=normalized, timestamps_ms=ticks, valid=frames.valid,
                latest_support_ms=frames.latest_support_ms, starts=starts,
                label_history=history[starts], y=future[starts],
            )
            manifest["sequences"].append({
                **row, "split": split, "file": name, "sha256": digest(payload),
                "raw_sha256": raw_hash, "legacy_timing_sha256": timing_hash,
                "legacy_targets_sha256": target_hash,
                "windows": len(starts), "candidate_windows": n - 1,
            })
            total_windows += len(starts)
        if not total_windows:
            raise ValueError(f"No valid CASE windows for {split}")
    # A missing manifest marks an incomplete build. Existing paths are never reused.
    pending = output / "manifest.pending"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.rename(output / "manifest.json")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "acquisition", "raw-root", "legacy-root", "output-root"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.config, args.acquisition, args.raw_root, args.legacy_root, args.output_root))


if __name__ == "__main__":
    main()
