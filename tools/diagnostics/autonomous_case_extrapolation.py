"""Fixed fit-only extrapolation safeguards for the crossed CASE diagnostic."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.autonomous_performance import phase_design, residual_model, sample_case, score_models
from tools.diagnostics.omg_expressive_information import json_out, read_json, ridge, sha
from training.convergence_pilot import identity


def fit_clip(x, held, q):
    lower, upper = np.quantile(x, q, axis=0)
    return np.clip(x, lower, upper), np.clip(held, lower, upper), (held < lower) | (held > upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "plan", "followup", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(1)
    cfg = read_json(args.plan)["case"]
    followup = read_json(args.followup)
    prior = read_json(args.prior)
    rows, hashes = sample_case(args.raw.resolve(strict=True), cfg)
    if hashes != prior["source_sha256"]:
        raise ValueError("CASE input identities differ from original study")
    block = lambda key: np.stack([r[key] for r in rows])
    truth = block("now"), block("future")
    bounds = followup["output_bounds"]
    if any((y < bounds[0]).any() or (y > bounds[1]).any() for y in truth):
        raise ValueError("Output bound omits an observed target")
    phys = block("scalar")
    groups, clips, phase = (block(k) for k in ("group", "video", "phase"))
    keys = {i: (r["group"], r["video"], r["cutoff"]) for i, r in enumerate(rows)}
    low, high = cfg["fit_participants"]
    fit_people = (groups >= low) & (groups <= high)
    results = {}
    alpha = cfg["ridge_alpha"]
    for cohort, (low, high) in enumerate(cfg["held_cohorts"], 1):
        person_held = (groups >= low) & (groups <= high)
        for suffix in cfg["clip_suffixes"]:
            same_clip = np.array([c.endswith(f"-{suffix}") for c in clips])
            train, held = np.flatnonzero(fit_people & ~same_clip), np.flatnonzero(person_held & same_clip)
            cell = f"cohort{cohort}_clips{suffix}_clip_held"
            previous = prior["cells"][cell]
            if any(previous[k] != identity(i, keys, groups[i]) for k, i in (("fit", train), ("held", held))):
                raise ValueError("CASE comparison keys changed")
            schedule = phase_design(clips, phase, clips[train], cfg["phase_scale_seconds"])
            phys_fit, phys_held, exceeded = fit_clip(phys[train], phys[held], followup["fit_quantiles"])
            def conditioned(x, z):
                return tuple(residual_model(schedule[train], schedule[held], x, z, y[train], groups[train], alpha)
                             for y in truth)
            raw = conditioned(phys[train], phys[held])
            bounded = tuple(np.clip(y, *bounds) for y in raw)
            robust = tuple(np.clip(y, *bounds) for y in conditioned(phys_fit, phys_held))
            phase_only = tuple(ridge(schedule[train], y[train], schedule[held], groups[train], alpha=alpha) for y in truth)
            models = {"raw": raw, "output_bound": bounded, "robust": robust, "schedule": phase_only}
            statistics = score_models(models, truth, groups, held)
            mu, sd = np.mean(phys[train], axis=0), np.std(phys[train], axis=0)
            z = np.abs((phys[held] - mu) / np.where(sd > 1e-10, sd, 1))
            max_by_channel = np.max(z.reshape(len(held), -1, 8), axis=(0, 1))
            results[cell] = {"fit": previous["fit"], "held": previous["held"], "metrics": statistics,
                             "feature_entries_outside_fit_interval": float(exceeded.mean()),
                             "rows_outside_fit_interval": float(exceeded.any(1).mean()),
                             "max_fit_standard_deviation_by_channel": max_by_channel.tolist(),
                             "out_of_range_raw_prediction_fraction": [
                                 float(((y < bounds[0]) | (y > bounds[1])).mean()) for y in raw]}
    json_out(args.out, {"plan_sha256": sha(args.followup), "implementation_sha256": sha(Path(__file__)),
                        "seconds": time.monotonic() - started, "cells": results})


if __name__ == "__main__":
    main()
