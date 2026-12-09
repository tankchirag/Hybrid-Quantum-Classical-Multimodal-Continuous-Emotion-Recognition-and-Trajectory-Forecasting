"""Development-only, config-derived disk loader for OMG utterance-assigned VA windows.

Reads the output of run_omg_window_config. No pretrained inference, no
model-specific dimensional constants, no local-test access. This module
DOES NOT approve the generated data for thesis benchmarking.

CLI:
  python -m datasets.loaders.omg_native_va_window_dataset \
    --window-dir datasets/omg_native_va_windows_dev_pilot_config_v2 --batch-size 4
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

MODALITIES = ("video", "audio", "text")
EXPECTED_STATUS = "PILOT_CANDIDATE_NOT_APPROVED_FOR_TRAINING"
EXPECTED_POLICY = "candidate_source_disjoint_development_only"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


class OMGNativeVAWindowDataset(Dataset):
    """Strictly load one experimental development partition.

    Return layout: {"inputs": {"video", "audio", "text", "*_mask"},
                    "targets": {"recognition", "forecast"},
                    "metadata": {"source_id", "sequence_id", "partition",
                                 "cutoff_time", "start_index"}}.
    """

    def __init__(
        self, window_dir: str | Path, partition: str, *, verify_hashes: bool = True,
        verify_other_development_payloads: bool = True, decoded_cache_shards: int = 1,
    ):
        if type(decoded_cache_shards) is not int or decoded_cache_shards < 1:
            raise ValueError("decoded_cache_shards must be a positive integer")
        self.decoded_cache_shards = decoded_cache_shards
        if partition not in ("train", "validation"):
            raise ValueError("Only development train/validation partitions are permitted")
        self.root = Path(window_dir).resolve(strict=True)
        self.partition = partition
        self.summary = _read_json(self.root / "summary.json")
        self.provenance = _read_json(self.root / "effective_config.json")
        self.config = self.provenance["effective_configuration"]
        w = self.config["windows"]
        self.T, self.H = int(w["T"]), int(w["H"])
        self.sampling_hz = float(w["sampling_hz"])
        self.threshold = int(w["min_valid_history_steps_per_modality"])
        if self.T < 1 or self.H < 1 or self.sampling_hz <= 0 or not 1 <= self.threshold <= self.T:
            raise ValueError("Invalid effective temporal configuration")
        if self.config.get("source_split_policy") != EXPECTED_POLICY:
            raise ValueError("Development split policy required")
        if self.config.get("stage") != "development_pilot":
            raise ValueError("Only pilot-stage generated artifacts can be loaded here")
        if self.config.get("windows", {}).get("K_input") != 0:
            raise ValueError("VA history inputs are prohibited")
        if self.summary.get("status") != EXPECTED_STATUS:
            raise ValueError("Unexpected artifact status")
        if self.summary.get("configuration_sha256") != self.provenance.get("configuration_sha256"):
            raise ValueError("Inconsistent config provenance digest")
        if self.summary.get("target_policy") != "retrospective_utterance_span_assignment_no_PCHIP":
            raise ValueError("Unsupported target provenance")
        if self.summary.get("input_policy") != "history_features_and_masks_only_no_VA_history_no_future_features":
            raise ValueError("Unsupported input policy")
        manifest = self.root / "window_manifest.csv"
        if verify_hashes and _hash(manifest) != self.summary.get("window_manifest_sha256"):
            raise ValueError("Window manifest SHA-256 mismatch")
        with manifest.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("Empty window manifest")
        self.items = []
        source_partition = {}
        dims = {}
        for row in rows:
            part = row["partition"]
            if part not in ("train", "validation") or row["status"] != EXPECTED_STATUS:
                raise ValueError("Unexpected partition or status in window manifest")
            sid = row["source_id"]
            if sid in source_partition and source_partition[sid] != part:
                raise ValueError("Source occurs in multiple development partitions")
            source_partition[sid] = part
        for row in rows:
            part = row["partition"]
            sid = row["source_id"]
            if part != partition and not verify_other_development_payloads:
                continue
            filename = row["npz_path"]
            file_path = (self.root / filename).resolve(strict=True)
            if file_path.parent != self.root or file_path.suffix != ".npz":
                raise ValueError("Unsafe NPZ path in manifest")
            if verify_hashes and _hash(file_path) != row["npz_sha256"]:
                raise ValueError(f"Window cache SHA-256 mismatch: {filename}")
            with np.load(file_path, allow_pickle=False) as data:
                required = {"history_timestamps", "future_timestamps", "cutoff_times", "start_indices",
                            "recognition_targets", "forecast_targets"}
                required.update(f"{m}_history" for m in MODALITIES)
                required.update(f"{m}_mask" for m in MODALITIES)
                if not required.issubset(data.files):
                    raise ValueError(f"Missing NPZ fields in {filename}")
                n = len(data["start_indices"])
                if n != int(row["window_count"]):
                    raise ValueError("Manifest count does not match NPZ")
                if data["history_timestamps"].shape != (n, self.T) or data["future_timestamps"].shape != (n, self.H):
                    raise ValueError("Timestamp shape mismatch")
                if data["cutoff_times"].shape != (n,):
                    raise ValueError("Invalid cutoff shape")
                for name, length in (("recognition_targets", self.T), ("forecast_targets", self.H)):
                    y = data[name]
                    if y.shape != (n, length, 2) or not np.isfinite(y).all():
                        raise ValueError(f"Invalid {name}")
                if n:
                    h_times = data["history_timestamps"]
                    f_times = data["future_timestamps"]
                    total = np.concatenate((h_times, f_times), axis=1)
                    if not np.allclose(np.diff(total, axis=1), 1.0 / self.sampling_hz, atol=1e-4, rtol=0):
                        raise ValueError("Discontinuous time grid")
                    if not np.allclose(h_times[:, -1], data["cutoff_times"]):
                        raise ValueError("Prediction cutoff mismatch")
                    if not np.all(f_times[:, 0] > data["cutoff_times"]):
                        raise ValueError("Future supervision must start after cutoff")
                for name in MODALITIES:
                    x, mask = data[f"{name}_history"], data[f"{name}_mask"]
                    if x.ndim != 3 or x.shape[:2] != (n, self.T):
                        raise ValueError(f"Invalid {name} feature dimensions")
                    if mask.shape != (n, self.T) or mask.dtype != np.bool_:
                        raise ValueError(f"Invalid {name} mask")
                    if not np.isfinite(x).all() or np.any(x[~mask] != 0):
                        raise ValueError(f"Invalid/uncleared missing {name} observations")
                    if n and np.any(mask.sum(axis=1) < self.threshold):
                        raise ValueError(f"{name} historical coverage below configured threshold")
                    if name in dims and dims[name] != x.shape[2]:
                        raise ValueError(f"Inconsistent {name} dimension across sources")
                    dims[name] = x.shape[2]
            if part == partition:
                for index in range(n):
                    self.items.append((file_path, index, sid, row["sequence_id"]))
        self.feature_dims = dims
        if len(self.items) != self.summary["per_partition"][partition]["windows"]:
            raise ValueError("Loader partition total differs from recorded summary")
        self._file_cache = OrderedDict()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, offset, source_id, sequence_id = self.items[idx]
        if path not in self._file_cache:
            with np.load(path, allow_pickle=False) as content:
                self._file_cache[path] = {key: content[key] for key in content.files}
            if len(self._file_cache) > self.decoded_cache_shards:
                self._file_cache.popitem(last=False)
        self._file_cache.move_to_end(path)
        data = self._file_cache[path]
        inputs = {}
        for mod in MODALITIES:
            inputs[mod] = torch.from_numpy(data[f"{mod}_history"][offset].copy()).float()
            inputs[f"{mod}_mask"] = torch.from_numpy(data[f"{mod}_mask"][offset].copy()).bool()
        targets = {
            "recognition": torch.from_numpy(data["recognition_targets"][offset].copy()).float(),
            "forecast": torch.from_numpy(data["forecast_targets"][offset].copy()).float(),
        }
        return {"inputs": inputs, "targets": targets, "metadata": {
            "source_id": source_id, "sequence_id": sequence_id, "partition": self.partition,
            "cutoff_time": float(data["cutoff_times"][offset]),
            "start_index": int(data["start_indices"][offset]),
        }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    for partition in ("train", "validation"):
        ds = OMGNativeVAWindowDataset(args.window_dir, partition)
        print(json.dumps({"partition": partition, "windows": len(ds),
                          "T": ds.T, "H": ds.H, "feature_dims": ds.feature_dims}, sort_keys=True))
        if len(ds):
            batch = next(iter(DataLoader(ds, batch_size=args.batch_size, shuffle=False)))
            print("  batch inputs:", {k: list(v.shape) for k, v in batch["inputs"].items()})
            print("  batch targets:", {k: list(v.shape) for k, v in batch["targets"].items()})
    print("DEVELOPMENT LOADER SMOKE TEST PASSED — NOT BENCHMARK APPROVAL")


if __name__ == "__main__":
    main()
