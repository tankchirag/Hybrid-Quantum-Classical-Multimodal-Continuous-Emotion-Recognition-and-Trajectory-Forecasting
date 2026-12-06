"""Hash-checked, weights-only CPU replay on a prespecified development subset."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from tools.case_causal.information import (
    align_predictions, baselines, evaluate, examples, hold, load_historical, manifest_groups,
    select, write_csv, write_json,
)
from tools.diagnostics.evaluate_case_v1_v2_controlled_b2 import verify_runs
from tools.diagnostics.smoke_case_v1_v2_controlled import LABELS, v2_key_index


class HistoricalScalar:
    """Lazy array-only V1 reader restricted to already-validated keys."""

    def __init__(self, fold, keys):
        from datasets.adapters.case_training_adapter import CaseTrainingAdapter

        self.samples = fold / "samples"
        self.keys = list(keys)
        self.adapter = CaseTrainingAdapter()
        self._arrays = lru_cache(maxsize=1)(self._load)

    def _load(self, subject, video):
        name = f"sub_{subject:02d}_vid_{video:02d}.npz"
        file = self.samples / name
        if file.resolve().name != name or not 1 <= subject <= 25 or not 1 <= video <= 8:
            raise ValueError("Invalid CASE scalar source")
        with np.load(file, allow_pickle=False) as data:
            if tuple(data[n].item() for n in ("subject_id", "video_id")) != (subject, video):
                raise ValueError("Unexpected CASE scalar identity")
            return tuple(data[k] for k in ("X", "label_history", "y"))

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        subject, video, start = self.keys[index]
        x, history, y = self._arrays(subject, video)
        return self.adapter({"X": x[start], "label_history": history[start], "y": y[start],
                             "metadata": {"subject_id": subject, "video_id": video, "v1_window_start": start}})


def replay(v1_fold, v2_root, out, val, preds, v1_run, v2_run, gate, comparison, *, example_out=None):
    import json
    import torch

    from datasets.loaders.collate import collate
    from datasets.wrappers.case_v2_indexed_dataset import CaseV2IndexedDataset
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2

    torch.set_num_threads(1)
    runs, configs = verify_runs(v1_run, v2_run, gate, v1_fold, v2_root)
    saved = json.loads(comparison.read_text())
    manifest, _ = manifest_groups(v2_root, "validation")
    selected = []
    for pair in np.unique(val.keys[:, :2], axis=0):
        indices = np.flatnonzero((val.keys[:, :2] == pair).all(1))
        selected.extend(indices[np.linspace(0, len(indices)-1, 6, dtype=int)])
    indices = np.unique(selected)
    matched = select(val, indices)
    aliases = {s: f"V{chr(65+i)}" for i, s in enumerate(np.unique(matched.keys[:, 0]))}
    outputs = {name: (None if rec is None else rec[indices], f[indices])
               for name, (rec, f) in preds.items()}
    for version, constructor in (("v1", FixedNoHistoryB2), ("v2", CaseV2B2)):
        record = runs[version]
        if record["checkpoint_sha256"] != saved["runs"][version]["checkpoint_sha256"]:
            raise ValueError("Checkpoint does not match saved Fold 1 evaluation digest")
        checkpoint = torch.load(Path(record["path"]) / "best.pt", map_location="cpu", weights_only=True)
        if int(checkpoint["epoch"]) != int(record["summary"]["best_epoch"]):
            raise ValueError("Checkpoint epoch mismatch")
        net = constructor(to_namespace(configs[version])).eval()
        net.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if net.history_enabled:
            raise ValueError("Historical replay must disable VA history")
        del checkpoint
        if version == "v1":
            scalar_keys = [tuple(k) for k in matched.keys[:, :3]]
            ds = HistoricalScalar(v1_fold, scalar_keys)
            index = {k: i for i, k in enumerate(scalar_keys)}
        else:
            ds = CaseV2IndexedDataset(v2_root, "validation", cache_size=1)
            index = v2_key_index(ds, manifest)
        recognition, forecasts = [], []
        with torch.inference_mode():
            for begin in range(0, len(matched.keys), 8):
                keys = matched.keys[begin:begin+8, :3]
                batch = collate([ds[index[tuple(k)]] for k in keys])
                for task, expect in (("recognition", matched.current), ("forecast", matched.future)):
                    got = np.stack([batch[f"{task}_targets"]["continuous"][y].numpy() for y in LABELS], -1)
                    np.testing.assert_array_equal(got, expect[begin:begin+len(keys)])
                batch["continuous_labels"] = {}
                prediction = net(batch)
                recognition.append(np.stack([prediction["recognition"]["continuous"][y].numpy() for y in LABELS], -1))
                forecasts.append(np.stack([prediction["forecasting"]["continuous"][y].numpy() for y in LABELS], -1))
        rec, future = np.concatenate(recognition), np.concatenate(forecasts)
        rec, future = align_predictions(matched.keys, val.keys[indices], rec, future)
        outputs[f"offline_b2_{version}"] = rec, future
        outputs[f"offline_b2_{version}_hold"] = rec, hold(rec)
    out.mkdir(parents=True, exist_ok=False)
    rows, horizons, subject_rows = evaluate(matched, outputs)
    write_csv(out / "replay_baseline_comparison.csv", rows)
    write_csv(out / "replay_horizon_metrics.csv", horizons)
    write_csv(out / "replay_subject_metrics.csv", [{**r, "group": aliases[r["group"]]} for r in subject_rows])
    write_json(out / "replay_provenance.json", {
        "input_contract": matched.input_contract, "device": "cpu", "weights_only": True,
        "subset": "six equally spaced historical starts per validation subject/video, sorted by start",
        "windows": len(indices), "historical_full_validation_windows": len(val.keys),
        "checkpoints": {k: {"sha256": r["checkpoint_sha256"], "epoch": r["summary"]["best_epoch"]}
                        for k, r in runs.items()},
        "reference_comparison_sha256": hashlib.sha256(comparison.read_bytes()).hexdigest(),
    })
    if example_out is not None:
        example_out.mkdir(parents=True, exist_ok=False)
        examples(example_out, matched, outputs, prefix="replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v1-fold", "v2-root", "out", "v1-run", "v2-run", "gate", "comparison"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--example-out", type=Path)
    args = parser.parse_args()
    train, _ = load_historical(args.v1_fold, args.v2_root, "train")
    val, _ = load_historical(args.v1_fold, args.v2_root, "validation")
    replay(args.v1_fold, args.v2_root, args.out, val, baselines(train, val), args.v1_run,
           args.v2_run, args.gate, args.comparison, example_out=args.example_out)


if __name__ == "__main__":
    main()
