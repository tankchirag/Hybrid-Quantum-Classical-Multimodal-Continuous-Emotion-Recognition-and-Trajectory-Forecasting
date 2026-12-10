"""Matched CASE causal waveform H0/H2 preparation, replay and training."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn

from models.wrappers.case_waveform_interface import CHANNELS
from tools.diagnostics.case_raw_representation import OFFSET, SCALE, allowed_raw, history
from tools.diagnostics.omg_expressive_information import json_out, ridge, sha
from training import case_guarded_waveform as guarded
from training import convergence_pilot as pilot
from training.final_multiseed import detailed_metrics


def waveform_features(wave, frames):
    """Features at each tick are functions of completed frames through that tick."""
    means = wave.mean(axis=1, dtype=np.float64)
    stats = np.concatenate((means, wave.std(axis=1, dtype=np.float64),
                            np.abs(np.diff(wave, axis=1)).mean(axis=1, dtype=np.float64)), axis=1)
    if not 1 <= frames <= len(wave):
        raise ValueError("Invalid teacher receptive field")
    averaged = np.lib.stride_tricks.sliding_window_view(stats, frames, axis=0).mean(axis=-1)
    trend = means[frames-1:] - means[:len(averaged)]
    return np.concatenate((averaged, trend), axis=1)


def affine_teacher(x, y, groups, alpha):
    """Recover the affine ridge predictor in original feature coordinates."""
    probes = np.vstack((np.zeros(x.shape[1]), np.eye(x.shape[1])))
    result = ridge(x, y, probes, groups, alpha=alpha)
    return result[0], result[1:] - result[0]


def predicted_history(features, intercept, coefficient, total):
    """Shift by one 2 Hz tick. The last prediction used is issued at t-500 ms."""
    if len(features) != total - 9:
        raise ValueError("Expected ten-frame teacher support")
    predictions = (features @ coefficient + intercept).astype(np.float32)
    result = np.zeros((total, 2), dtype=np.float32)
    result[10:] = predictions[:-1]
    return result


def splits(groups, config):
    names = ("fit", "inner", "confirmation")
    cohorts = [set(config[name]) for name in names]
    if set.union(*cohorts) != set(range(1, 26)) or sum(map(len, cohorts)) != 25:
        raise ValueError("Expected disjoint CASE development cohorts covering 1–25")
    if set(groups) != set(range(1, 26)):
        raise ValueError("Invalid waveform cohort")
    return {name: np.flatnonzero(np.isin(groups, config[name])) for name in names}


def crossfit(features, target, groups, config):
    parts = splits(groups, config)
    fit = parts["fit"]
    held = np.sort(np.concatenate((parts["inner"], parts["confirmation"])))
    folds = np.array_split(sorted(set(groups[fit])), 5)
    predictions = np.empty((len(groups), 120, 2), dtype=np.float32)
    current = np.empty((len(groups), 2), dtype=np.float32)
    identities = np.full(len(groups), -1)
    models = []
    for identifier, excluded in enumerate([*folds, sorted(set(groups[held]))]):
        training = fit[~np.isin(groups[fit], excluded)]
        scoring = held if identifier == len(folds) else fit[np.isin(groups[fit], excluded)]
        if set(groups[training]) & set(groups[scoring]) or np.any(identities[scoring] >= 0):
            raise ValueError("Teacher fit/prediction overlap")
        intercept, coefficient = affine_teacher(features[training, -1], target[training],
                                                groups[training], config["ridge_alpha"])
        for index in scoring:
            predictions[index] = predicted_history(features[index], intercept, coefficient, 120)
        current[scoring] = features[scoring, -1] @ coefficient + intercept
        identities[scoring] = identifier
        models.append({"id": identifier, "fit_groups": sorted(map(int, set(groups[training]))),
                       "excluded_prediction_groups": list(map(int, excluded)),
                       "intercept": intercept.tolist(), "coefficients": coefficient.tolist()})
    if np.any(identities < 0):
        raise ValueError("Missing out-of-subject teacher prediction")
    return predictions, current, identities, models


def audit_waveforms(root, rows):
    """Rebuild actual frames after perturbing the local future source support."""
    audit = []
    for subject in (1, 10, 25):
        daq = np.loadtxt(allowed_raw(root, subject, "physiological"), ndmin=2)
        times = daq[:, 0] * 1000
        selection = [r for r in rows if r[0][0] == subject]
        for key, wave, _, _ in (selection[0], selection[-1]):
            cutoff = key[2]
            left = np.searchsorted(times, cutoff - 60000)
            right = np.searchsorted(times, cutoff + 5000)
            local = daq[left:right, 1:].copy()
            local_times = times[left:right]
            ticks = cutoff - np.arange(119, -1, -1) * 500
            indexes, valid = guarded.support(local_times, ticks, cutoff - 60000)
            original = (local[indexes] * SCALE + OFFSET).astype(np.float32)
            local[local_times > cutoff] += 321.0
            changed = (local[indexes] * SCALE + OFFSET).astype(np.float32)
            if not valid.all() or not np.array_equal(original, wave[-120:]) or not np.array_equal(original, changed):
                raise ValueError(f"Waveform prefix mismatch for {key}")
            audit.append({"key": key, "changed_future_rows": int(np.count_nonzero(local_times > cutoff)),
                          "max_waveform_difference": float(np.max(np.abs(original-changed))),
                          "latest_source_ms_before_cutoff": float(cutoff - local_times[indexes].max()),
                          "varying_cells_fraction": float(np.mean(original != original[:, -1:])),
                          "support_age_limit_ms": 10})
    return audit


def store_preparation(args, config):
    rows, sources = guarded.gather(args.raw.resolve(strict=True), config["guard_ms"], config["windows_per_video"])
    keys = [r[0] for r in rows]
    groups = np.array([key[0] for key in keys])
    parts = splits(groups, config)
    center, sd = guarded.scaler(rows, parts["fit"])
    audit = audit_waveforms(args.raw.resolve(strict=True), rows)
    now = np.stack([r[2] for r in rows])
    future = np.stack([r[3] for r in rows])
    features = np.stack([waveform_features(r[1][-120:], config["teacher_frames"]) for r in rows])
    histories, current, identities, models = crossfit(features, now, groups, config)
    wave_path = args.out / "waveforms.npy"
    wave_file = np.lib.format.open_memmap(wave_path, mode="w+", dtype=np.float32,
                                         shape=(len(rows), 120, 500, len(CHANNELS)))
    for i, row in enumerate(rows):
        wave_file[i] = row[1][-120:]
    wave_file.flush()
    np.savez(args.out / "supervision.npz", now=now, future=future, predicted=histories,
             teacher_current=current, groups=groups, teacher_ids=identities)
    json_out(args.out / "teacher_models.json", models)
    json_out(args.out / "waveform_audit.json", audit)
    json_out(args.out / "provenance.json", {
        "config": config, "commit": revision(), "sources_sha256": sources,
        "waveforms_sha256": sha(wave_path), "supervision_sha256": sha(args.out / "supervision.npz"),
        "teacher_sha256": sha(args.out / "teacher_models.json"), "keys": keys,
        "index_to_teacher": identities.tolist(), "first_history_slot": 10, "last_teacher_offset_ms": -500,
        "teacher_tick_ms": 500, "prediction_offsets_ms": list(range(-55000, 0, 500)),
        "scale": [center.tolist(), sd.tolist()], "channels": CHANNELS, "sealed_access": False,
    })
    refs = {}
    endpoints = np.stack([history(r[1][-120:, -1, 2:3]) for r in rows])
    fit = parts["fit"]
    for name, ids in parts.items():
        rec = current[ids]
        eda = ridge(endpoints[fit], now[fit], endpoints[ids], groups[fit], alpha=config["ridge_alpha"])
        shape = future[ids].shape
        mean = (np.broadcast_to(now[fit].mean(0), rec.shape),
                np.broadcast_to(future[fit].mean(0), shape))
        refs[name] = {label: detailed_metrics(pred, (now[ids], future[ids]), groups[ids])
                      for label, pred in {
                          "train_mean": mean,
                          "waveform_teacher_persistence": (rec, np.broadcast_to(rec[:, None], shape)),
                          "eda_persistence": (eda, np.broadcast_to(eda[:, None], shape)),
                          "eda_direct_ridge": (eda, ridge(endpoints[fit], future[fit], endpoints[ids],
                                                          groups[fit], alpha=config["ridge_alpha"])),
                      }.items()}
    json_out(args.out / "references.json", refs)


class HistoryWaveformEncoder(nn.Module):
    """Add a matched-size VA projection to an unchanged ECG waveform encoder."""
    def __init__(self, encoder, embedding):
        super().__init__()
        self.waveform = encoder
        self.history = nn.Linear(2, embedding, bias=False)

    def forward(self, x):
        return self.waveform(x[..., :500]) + self.history(x[..., 500:])


class View:
    def __init__(self, waveforms, supervision, scale, use_history):
        self.waveforms = waveforms
        self.data = supervision
        self.center, self.sd = [np.asarray(x, dtype=np.float32) for x in scale]
        self.history = supervision["predicted"] if use_history else None

    def __getitem__(self, index):
        normalized = (self.waveforms[index] - self.center) / self.sd
        signals = {name: torch.from_numpy(np.ascontiguousarray(normalized[..., j]))
                   for j, name in enumerate(CHANNELS)}
        values = self.history[index] if self.history is not None else np.zeros((120, 2), np.float32)
        signals["ecg"] = torch.cat((signals["ecg"], torch.from_numpy(values)), dim=1)
        return {"modalities": signals, "continuous_labels": {}, "discrete_labels": {},
                "metadata": {"index": int(index)},
                "recognition_targets": {"continuous": {
                    name: torch.tensor(self.data["now"][index, j])
                    for j, name in enumerate(("valence", "arousal"))}},
                "forecast_targets": {"continuous": {
                    name: torch.from_numpy(self.data["future"][index, :, j])
                    for j, name in enumerate(("valence", "arousal"))}}}


def build(seed, domain, method, batch, device, info):
    model, _, clip = guarded.build(seed, domain, method, batch, device, info)
    model.extractors.encoders["ecg"] = HistoryWaveformEncoder(
        model.extractors.encoders["ecg"], int(model.embedding_dim)).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.0001), clip


def revision():
    pinned = os.environ.get("CASE_WAVEFORM_GIT_SHA")
    if pinned:
        if len(pinned) != 40 or any(c not in "0123456789abcdef" for c in pinned):
            raise ValueError("Invalid pinned source revision")
        return pinned
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def train(args, config):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("An allocated GPU worker is required")
    loaded = json.loads((args.prepared / "provenance.json").read_text())
    if loaded["config"] != config:
        raise ValueError("Prepared data protocol mismatch")
    with np.load(args.prepared / "supervision.npz", allow_pickle=False) as reader:
        supervision = dict(reader)
    wave = np.load(args.prepared / "waveforms.npy", mmap_mode="r", allow_pickle=False)
    groups = supervision["groups"]
    parts = splits(groups, config)
    fit, inner = parts["fit"], parts["inner"]
    methods = args.methods if args.methods else config["methods"]
    seeds = args.seeds if args.seeds else config["seeds"]
    views = {name: View(wave, supervision, loaded["scale"], name == "h2") for name in ("h0", "h2")}
    deadline = time.monotonic() + args.minutes * 60
    json_out(args.out / "run.json", {"git_sha": revision(), "config": config, "methods": methods,
             "seeds": seeds, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
             "prepared_provenance_sha256": sha(args.prepared / "provenance.json")})
    for seed in seeds:
        for method in methods:
            for condition, view in views.items():
                output = args.out / f"{method}_{condition}_{seed}"
                pilot.fit("case", method, "direct", view, view, fit, inner, groups[fit], groups[inner],
                          config["epochs"], output, seed=seed, deadline=deadline,
                          metric_fn=detailed_metrics, model_optimizer_fn=partial(build, seed))
                model, _, _ = build(seed, "case", method, None, pilot.DEVICE, None)
                model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True)["model"])
                results = {}
                for name in ("inner", "confirmation"):
                    ids = parts[name]
                    prediction, truth = pilot.collect(view, ids, "case", model)
                    outcome = {"metrics": detailed_metrics(prediction, truth, groups[ids])}
                    if condition == "h2":
                        blocked, _ = pilot.collect(views["h0"], ids, "case", model)
                        outcome["zero_history_control"] = detailed_metrics(blocked, truth, groups[ids])
                    clip = np.array([loaded["keys"][i][1] for i in ids])
                    outcome["clip_forecast_mse"] = {c: np.square(prediction[1][clip==c]-truth[1][clip==c]).mean((0,1)).tolist()
                                                    for c in sorted(set(clip))}
                    if name == "confirmation":
                        np.savez(output / "example_private.npz", recognition=prediction[0][0],
                                 prediction=prediction[1][0], now=truth[0][0], future=truth[1][0])
                    results[name] = outcome
                json_out(output / "held_results.json", results)
                del model
    json_out(args.out / "completion.json", {"status": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--methods", nargs="+", choices=("b1", "b2", "b3", "qsal"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--minutes", type=float, default=45)
    args = parser.parse_args()
    args.out.mkdir()
    config = json.loads(args.config.read_text())
    if (config["history_frames"], config["forecast_frames"], config["teacher_frames"]) != (120, 20, 10):
        raise ValueError("This protocol requires 120/20 student and ten teacher frames")
    if args.stage == "prepare":
        store_preparation(args, config)
    else:
        train(args, config)


if __name__ == "__main__":
    main()
