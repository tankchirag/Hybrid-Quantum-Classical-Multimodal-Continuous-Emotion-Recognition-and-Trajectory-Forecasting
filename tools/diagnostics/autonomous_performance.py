"""Crossed CASE transfer and controlled native OMG history-information probes."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.case_raw_representation import DEVELOPMENT, subject_data
from tools.diagnostics.omg_expressive_information import MODS, feature_blocks, json_out, read_json, ridge, sha
from training.convergence_pilot import identity
from training.training_quantum_attribution import omg_inputs, score


def sample_case(root, cfg):
    order = root / "metadata/seqs_order.txt"
    duration = root / "metadata/videos_duration.txt"
    with order.open() as stream:
        header = stream.readline().split("\t", 25)[:25]
        if [x.strip().strip('"') for x in header] != [f"seq_sub{i}" for i in DEVELOPMENT]:
            raise ValueError("Unexpected CASE schedule column ordering")
    seq = np.loadtxt(order, delimiter="\t", quotechar='"', skiprows=1, usecols=range(25), dtype=str)
    with duration.open(newline="") as stream:
        durations = {r["video_name"]: float(r["video_duration"]) for r in csv.DictReader(stream, delimiter="\t")}
    rows = []
    hashes = {p.name: sha(p) for p in (order, duration)}
    count = cfg["rows_per_participant_clip"]
    for sub in DEVELOPMENT:
        samples, audit = subject_data(root, sub, list(seq[:, sub - 1]), durations, guard=cfg["guard_ms"])
        # An observed-only joystick comparator uses exactly the previous five-second origin in the same clip.
        previous = {(r["video"], r["cutoff"]): r["now"] for r in samples}
        videos = sorted({r["video"] for r in samples})
        if len(videos) != 8:
            raise ValueError(f"Incomplete CASE participant schedule {sub}")
        for v in videos:
            eligible = [r for r in samples if r["video"] == v and (v, r["cutoff"] - 5000) in previous]
            if len(eligible) < count:
                raise ValueError(f"Insufficient guarded CASE coverage {sub}/{v}: {len(eligible)}")
            for i in np.linspace(0, len(eligible) - 1, count, dtype=int):
                row = eligible[i]
                rows.append({**row, "previous_joystick": previous[v, row["cutoff"] - 5000]})
        hashes.update(audit["files_sha256"])
        print("CASE prepared", sub, flush=True)
    return rows, hashes


def phase_design(clips, seconds, known, scale):
    x = seconds[:, None] / scale
    family = np.array([clip.rsplit("-", 1)[0] for clip in clips])
    categories = sorted(set(family))
    families = (family[:, None] == categories).astype(float)
    names = (clips[:, None] == sorted(set(known))).astype(float)
    return np.column_stack((x, x ** 2, families, families * x, names, names * x))


def shuffled_observations(values, mask, seed):
    """Shuffle observed values only, retaining the exact per-window mask and value multiset."""
    rng = np.random.default_rng(seed)
    out = values.copy()
    for x, m in zip(out, mask, strict=True):
        x[m] = rng.permutation(x[m], axis=0)
    return out


def residual_model(phase_fit, phase_held, phys_fit, phys_held, y_fit, groups, alpha):
    """Fit the schedule first; learn remaining target variation from deconfounded physiology."""
    fitted_phase_x = ridge(phase_fit, phys_fit, phase_fit, groups, alpha=alpha)
    held_phase_x = ridge(phase_fit, phys_fit, phase_held, groups, alpha=alpha)
    fitted_phase_y = ridge(phase_fit, y_fit, phase_fit, groups, alpha=alpha)
    held_phase_y = ridge(phase_fit, y_fit, phase_held, groups, alpha=alpha)
    return held_phase_y + ridge(phys_fit - fitted_phase_x, y_fit - fitted_phase_y,
                                phys_held - held_phase_x, groups, alpha=alpha)


def fit_models(features, truth, groups, train, held, alpha):
    return tuple(ridge(features[train], y[train], features[held], groups[train], alpha=alpha) for y in truth)


def hold(now, horizon):
    return np.broadcast_to(now[:, None], (len(now), horizon, now.shape[1]))


def score_models(models, truth, groups, held):
    observed = tuple(y[held] for y in truth)
    return {name: score(pred, observed, groups[held]) for name, pred in models.items()}


def summaries(now, future):
    return {"n": len(now), "current_mean": np.mean(now, axis=0).tolist(),
            "current_sd": np.std(now, axis=0).tolist(),
            "same_current_through_future_by_channel": np.all(future == now[:, None], axis=1).mean(0).tolist(),
            "future_internally_constant_by_channel": np.all(future == future[:, :1], axis=1).mean(0).tolist(),
            "anchor_change_rms": np.sqrt(np.mean((future - now[:, None]) ** 2, axis=(0, 1))).tolist(),
            "first_future_change_rms": np.sqrt(np.mean((future[:, 1:] - future[:, :1]) ** 2, axis=(0, 1))).tolist()}


def run_case(root, cfg):
    rows, hashes = sample_case(root, cfg)
    block = lambda key: np.stack([r[key] for r in rows])
    truth = block("now"), block("future")
    groups, clips, phase = (block(k) for k in ("group", "video", "phase"))
    phys = block("scalar")
    alpha = cfg["ridge_alpha"]
    keys = {i: (r["group"], r["video"], r["cutoff"]) for i, r in enumerate(rows)}
    low, high = cfg["fit_participants"]
    fit_people = (groups >= low) & (groups <= high)
    records = {}
    for cohort, (low, high) in enumerate(cfg["held_cohorts"], 1):
        person_held = (groups >= low) & (groups <= high)
        for suffix in cfg["clip_suffixes"]:
            same_clip = np.array([c.endswith(f"-{suffix}") for c in clips])
            held = np.flatnonzero(person_held & same_clip)
            for match, train in (("clip_familiar", np.flatnonzero(fit_people & same_clip)),
                                 ("clip_held", np.flatnonzero(fit_people & ~same_clip))):
                assert not set(groups[train]) & set(groups[held])
                if match == "clip_held":
                    assert not set(clips[train]) & set(clips[held])
                schedule = phase_design(clips, phase, clips[train], cfg["phase_scale_seconds"])
                shape = truth[1][held].shape
                base = np.broadcast_to(truth[0][train].mean(0), truth[0][held].shape)
                mean = np.broadcast_to(truth[1][train].mean((0, 1)), shape)
                models = {"train_mean": (base, mean)}
                for name, x in (("schedule", schedule), ("physiology", phys),
                                ("joint_ridge", np.column_stack((schedule, phys)))):
                    models[name] = fit_models(x, truth, groups, train, held, alpha)
                models["conditional_residual"] = tuple(
                    residual_model(schedule[train], schedule[held], phys[train], phys[held], y[train], groups[train], alpha)
                    for y in truth)
                models["physiology_persistence"] = (models["physiology"][0], hold(models["physiology"][0], shape[1]))
                now = truth[0][held]
                velocity = (now - block("previous_joystick")[held]) / 5
                horizon = np.arange(1, shape[1] + 1)[None, :, None] / 2
                models["oracle_joystick_hold"] = (now, hold(now, shape[1]))
                models["oracle_joystick_trend"] = (now, np.clip(now[:, None] + velocity[:, None] * horizon, -1, 1))
                records[f"cohort{cohort}_clips{suffix}_{match}"] = {
                    "fit": identity(train, keys, groups[train]), "held": identity(held, keys, groups[held]),
                    "fit_clips": sorted(set(clips[train])), "held_clips": sorted(set(clips[held])),
                    "fit_target": summaries(*(y[train] for y in truth)), "held_target": summaries(*(y[held] for y in truth)),
                    "metrics": score_models(models, truth, groups, held)}
    return {"source_sha256": hashes, "cells": records}


def run_omg(root, cfg):
    settings = {"confirmation_group_seed": cfg["confirmation_source_seed"],
                "confirmation_sources": cfg["confirmation_sources"]}
    data, groups, parts, keys = omg_inputs(root, settings, cfg["cap_per_source"])
    selected = np.sort(np.concatenate(list(parts.values())))
    items = [data[i] for i in selected]
    # The window loader only verifies and opens approved original-training payloads.
    inverse = {i: n for n, i in enumerate(selected)}
    parts = {k: np.array([inverse[i] for i in v]) for k, v in parts.items()}
    keys = {n: keys[i] for n, i in enumerate(selected)}
    groups = groups[selected]
    truth = tuple(np.stack([row["targets"][k].numpy() for row in items])
                  for k in ("recognition", "forecast"))
    truth = truth[0][:, -1], truth[1]
    pool, chronology, mask_blocks = [], [], []
    shuffled = {seed: [] for seed in cfg["shuffle_seeds"]}
    for m in MODS:
        x = np.stack([r["inputs"][m].numpy() for r in items])
        mask = np.stack([r["inputs"][f"{m}_mask"].numpy() for r in items])
        block, trend = feature_blocks(x, mask)
        pool.append(block)
        chronology.append(trend)
        mask_blocks.append(mask)
        for seed in shuffled:
            permuted = shuffled_observations(x, mask, seed)
            control_pool, control_trend = feature_blocks(permuted, mask)
            if not np.allclose(block, control_pool, atol=1e-6, rtol=0):
                raise ValueError("Shuffle changed pooled feature values")
            shuffled[seed].append(control_trend)
    shared = np.column_stack((*pool, *mask_blocks))
    designs = {"mask_only": np.column_stack(mask_blocks), "pool": shared,
               "ordered": np.column_stack((shared, *chronology))}
    designs.update({f"shuffle_{s}": np.column_stack((shared, *x)) for s, x in shuffled.items()})
    train = parts["fit"]
    records = {}
    for name in ("inner", "confirmation"):
        held = parts[name]
        assert not set(groups[train]) & set(groups[held])
        models = {k: fit_models(x, truth, groups, train, held, cfg["ridge_alpha"]) for k, x in designs.items()}
        now, future = truth[0][held], truth[1][held]
        mean_now = np.broadcast_to(truth[0][train].mean(0), now.shape)
        mean_future = np.broadcast_to(truth[1][train].mean((0, 1)), future.shape)
        models["train_mean"] = mean_now, mean_future
        models["pool_persistence"] = models["pool"][0], hold(models["pool"][0], future.shape[1])
        models["oracle_current_hold"] = now, hold(now, future.shape[1])
        records[name] = {"fit_target": summaries(*(y[train] for y in truth)),
                         "held_target": summaries(now, future),
                         "metrics": score_models(models, truth, groups, held)}
    return {"manifest_sha256": sha(root / "window_manifest.csv"),
            "partitions": {k: identity(rows, keys, groups[rows]) for k, rows in parts.items()},
            "cells": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "omg", "out", "plan"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    cfg = read_json(args.plan)
    started = time.monotonic()
    json_out(args.out / "omg.json", run_omg(args.omg, cfg["omg"]))
    print("OMG diagnostics completed", flush=True)
    json_out(args.out / "case.json", run_case(args.case.resolve(strict=True), cfg["case"]))
    json_out(args.out / "run.json", {"seconds": time.monotonic() - started,
             "plan_sha256": sha(args.plan), "implementation_sha256": sha(Path(__file__)), "gpu": False})


if __name__ == "__main__":
    main()
