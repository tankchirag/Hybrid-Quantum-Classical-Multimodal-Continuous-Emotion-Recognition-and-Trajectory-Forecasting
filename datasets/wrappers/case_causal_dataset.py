"""Model-ready scalar or waveform CASE windows from the prospective exporter."""
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.adapters.case_training_adapter import CaseTrainingAdapter
from datasets.preprocessing.case_causal import (
    CHANNELS, FORECAST_STEPS, HISTORY_STEPS, PERIOD_MS, VERSION, sha256_stream, validate_split,
)


class CaseCausalDataset(Dataset):
    def __init__(self, path, split, representation, *, expected_manifest_sha256=None):
        if split not in {"train", "validation"} or representation not in {"v1", "v2"}:
            raise ValueError("Expected development split and v1 or v2 representation")
        self.root = Path(path).resolve()
        manifest_bytes = (self.root / "manifest.json").read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if expected_manifest_sha256 is not None and self.manifest_sha256 != expected_manifest_sha256:
            raise ValueError("CASE manifest digest mismatch")
        manifest = json.loads(manifest_bytes)
        config = manifest["config"]
        train, validation = config["train_subjects"], config["validation_subjects"]
        validate_split(train, validation)
        if config["version"] != VERSION or tuple(manifest["channels"]) != CHANNELS:
            raise ValueError("Invalid CASE version or channel contract")
        self.max_sample_age_ms = config["max_sample_age_ms"]
        if not np.isfinite(self.max_sample_age_ms) or self.max_sample_age_ms < 0:
            raise ValueError("Invalid CASE sample age")
        if config["normalization"] not in {"train_fitted_fixed", "causal_prefix"}:
            raise ValueError("Invalid CASE normalization")
        scaler = manifest["scaler"]
        mean, sd = (np.asarray(scaler[key], dtype=np.float64) for key in ("mean", "sd"))
        if (scaler["fitted_subjects"] != sorted(train) or scaler["ddof"] != 1
                or type(scaler["count"]) is not int or scaler["count"] < 2
                or mean.shape != (len(CHANNELS),) or sd.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd < 0).any()):
            raise ValueError("CASE scaler provenance mismatch")
        self.adapter = CaseTrainingAdapter()
        self.representation = representation
        self.entries = []
        self.ends = []
        seen = set()
        for row in manifest["sequences"]:
            cohort = {"train": train, "validation": validation}.get(row["split"], ())
            subject, video = row["subject_id"], row["video_id"]
            if (type(subject) is not int or subject not in cohort or type(video) is not int
                    or not 1 <= video <= 8 or (subject, video) in seen):
                raise ValueError("CASE sequence identity violates fold or video contract")
            seen.add((subject, video))
            if row["file"] != f"sub_{subject:02d}_vid_{video:02d}.npz":
                raise ValueError("Unexpected CASE sequence filename")
            start, end = row["start_ms"], row["end_ms"]
            if (any(type(value) not in (int, float) for value in (start, end))
                    or not np.isfinite([start, end]).all() or not 0 <= start < end):
                raise ValueError("Invalid CASE sequence acquisition interval")
            windows = row["windows"]
            if type(windows) is not int or not 0 <= windows <= row["candidate_windows"]:
                raise ValueError("Invalid CASE sequence window count")
            if row["split"] == split and windows:
                self.entries.append(row)
                self.ends.append((self.ends[-1] if self.ends else 0) + windows)
        if not self.ends:
            raise ValueError("Empty CASE development split")
        self._load = lru_cache(maxsize=2)(self._load_sequence)

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_load"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._load = lru_cache(maxsize=2)(self._load_sequence)

    def __len__(self):
        return self.ends[-1]

    def _load_sequence(self, index):
        entry = self.entries[index]
        path = self.root / entry["file"]
        if path.resolve() != path:
            raise ValueError("Invalid CASE sequence path")
        with path.open("rb") as stream:
            if sha256_stream(stream) != entry["sha256"]:
                raise ValueError("CASE sequence digest mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                waveform = archive["waveform"]
                ticks = archive["timestamps_ms"]
                valid = archive["valid"]
                support = archive["latest_support_ms"]
                starts = archive["starts"]
                history = archive["label_history"]
                future = archive["y"]
        n = len(ticks)
        count = entry["windows"]
        if (
            waveform.shape != (n, len(CHANNELS), PERIOD_MS)
            or waveform.dtype != np.float32
            or not np.isfinite(waveform).all()
            or ticks.shape != (n,)
            or ticks.dtype.kind not in "iu"
            or np.any(ticks % PERIOD_MS)
            or np.any(np.diff(ticks) != PERIOD_MS)
            or valid.shape != (n,)
            or valid.dtype != np.bool_
            or support.shape != (n,)
            or not np.isfinite(support[valid]).all()
            or np.any(support[valid] > ticks[valid])
            or np.any(ticks[valid] - support[valid] > self.max_sample_age_ms)
            or np.any(support[valid] < entry["start_ms"])
            or np.any(ticks[valid] - PERIOD_MS + 1 < entry["start_ms"])
            or np.any(ticks[valid] >= entry["end_ms"])
            or starts.shape != (count,)
            or starts.dtype.kind not in "iu"
            or np.any(np.diff(starts) <= 0)
            or np.any(starts < 1)
            or np.any(starts > n - HISTORY_STEPS + 1)
            or history.shape != (count, HISTORY_STEPS, 2)
            or future.shape != (count, FORECAST_STEPS, 2)
            or not np.isfinite(history).all()
            or not np.isfinite(future).all()
        ):
            raise ValueError("Invalid CASE sequence arrays or support bounds")
        counts = np.r_[0, np.cumsum(valid, dtype=np.int64)]
        if np.any(counts[starts - 1 + HISTORY_STEPS] - counts[starts - 1] != HISTORY_STEPS):
            raise ValueError("CASE history contains unavailable waveform samples")
        return waveform, ticks, starts, history, future

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        sequence = bisect_right(self.ends, index)
        local = index - (self.ends[sequence - 1] if sequence else 0)
        waveform, ticks, starts, history, future = self._load(sequence)
        start = int(starts[local])
        stop = start - 1 + HISTORY_STEPS
        frames = waveform[start - 1:stop]
        row = self.entries[sequence]
        batch = self.adapter({
            "X": frames[:, :, -1],
            "label_history": history[local],
            "y": future[local],
            "metadata": {
                "subject_id": row["subject_id"], "video_id": row["video_id"],
                "v1_window_start": start, "cutoff_ms": int(ticks[stop - 1]),
            },
        })
        if self.representation == "v2":
            values = torch.from_numpy(frames.copy())
            batch["modalities"] = {name: values[:, i] for i, name in enumerate(CHANNELS)}
        return batch
