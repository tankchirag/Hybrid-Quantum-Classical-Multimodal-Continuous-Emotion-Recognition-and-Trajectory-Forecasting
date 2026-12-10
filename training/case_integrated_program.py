"""Matched B2 experiments on development-only, nominally guarded CASE."""
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from training import case_guarded_waveform as guarded, convergence_pilot as pilot
from tools.diagnostics.case_raw_representation import allowed_raw
from tools.diagnostics.omg_expressive_information import json_out, metric, read_json, sha


def offset_batch(batch, generator, sd):
    modalities = {}
    for key, value in batch["modalities"].items():
        shape = (len(value),) + (1,) * (value.ndim - 1)
        offset = torch.randn(shape, device=value.device, dtype=value.dtype, generator=generator)
        modalities[key] = value + sd * offset
    return {**batch, "modalities": modalities}


def interior_change(pred, truth):
    errors = pred[1] - truth[1]
    return sum((errors[:, lag:] - errors[:, :-lag]).square().mean() for lag in (1, 5)) / 2


def score(pred, truth, groups):
    result = guarded.score(pred, truth, groups)
    result["terminal_displacement"] = {}
    for j, channel in enumerate(("valence", "arousal")):
        p = pred[1][:, -1, j] - pred[1][:, 0, j]
        y = truth[1][:, -1, j] - truth[1][:, 0, j]
        values = metric(p, y)
        zero = float(np.mean(y ** 2))
        group_mse = [float(np.mean((p[groups == g] - y[groups == g]) ** 2)) for g in np.unique(groups)]
        values.update(zero_mse=zero, skill_vs_zero=1 - values["mse"] / zero,
                      anonymous_group_mse=group_mse, group_macro_mse=float(np.mean(group_mse)),
                      worst_group_mse=max(group_mse), prediction_variance=float(np.var(p)),
                      target_variance=float(np.var(y)))
        result["terminal_displacement"][channel] = values
    return result


def cutoff_check(root, rows):
    """Compare actual DAQ input support under post-cutoff truncation and perturbation."""
    checks = []
    for sub in (1, 10, 25):
        key = next(row[0] for row in rows if row[0][0] == sub)
        t = key[2]
        daq = np.loadtxt(allowed_raw(root, sub, "physiological"), ndmin=2)
        clock = daq[:, 0] * 1000
        ticks = t - 500 * np.arange(119, -1, -1)
        lo = ticks[0] - 500
        ix, supported = guarded.support(clock, ticks, lo)
        prefix = clock <= t
        truncated, same_support = guarded.support(clock[prefix], ticks, lo)
        perturbed = daq[:, 1:].copy()
        perturbed[~prefix] += 1000
        difference = float(np.max(np.abs(daq[ix, 1:] - perturbed[ix, :])))
        if not (supported.all() and same_support.all() and np.array_equal(ix, truncated) and difference == 0):
            raise ValueError("CASE cutoff invariance failed")
        checks.append({"participant": sub, "postcutoff_rows": int((~prefix).sum()),
                       "frame_cells": int(ix.size * 8), "max_absolute_difference": difference,
                       "latest_input_ms_relative_to_cutoff": float(clock[ix].max() - t)})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "out", "config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = read_json(args.config)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("GPU worker allocation required")
    root = args.raw.resolve(strict=True)
    rows, hashes = guarded.gather(root, protocol["guard_ms"], protocol["windows_per_video"])
    keys = {i: row[0] for i, row in enumerate(rows)}
    groups = np.array([key[0] for key in keys.values()])
    partitions = {name: np.flatnonzero(np.isin(groups, ids))
                  for name, ids in protocol["groups"].items()}
    assert len(set(keys.values())) == sum(len(i) for i in partitions.values()) == len(keys)
    fit, inner, confirmation = (partitions[k] for k in ("fit", "inner", "confirmation"))
    scale = guarded.scaler(rows, fit)
    view = guarded.View(rows, scale, False)
    proof = cutoff_check(root, rows)
    json_out(args.out / "provenance.json", {
        "sources_sha256": hashes, "protocol_sha256": sha(args.config),
        "driver_sha256": sha(Path(__file__)), "runner_sha256": sha(Path(pilot.__file__)),
        "scale": [x.tolist() for x in scale], "cutoff_checks": proof,
        "partitions": {k: pilot.identity(i, keys, groups[i]) for k, i in partitions.items()},
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
    })
    if args.smoke:
        fit, inner = fit[:8], inner[:8]
    else:
        for name, index in (("inner", inner), ("confirmation", confirmation)):
            json_out(args.out / f"references_{name}.json", guarded.baselines(rows, fit, index, groups))
    runs = []
    for seed in protocol["seeds"][:1] if args.smoke else protocol["seeds"]:
        for arm in ("reference", "offset", "interior_change"):
            out = args.out / f"{arm}_{seed}"
            generator = torch.Generator(device=pilot.DEVICE).manual_seed(seed)
            pilot.fit("case", "b2", "direct", view, view, fit, inner, groups[fit], groups[inner],
                      1 if args.smoke else protocol["epochs"], out, seed=seed,
                      deadline=time.monotonic() + 180, metric_fn=score,
                      model_optimizer_fn=partial(guarded.build, seed),
                      training_batch_fn=partial(offset_batch, generator=generator, sd=protocol["offset_sd"])
                      if arm == "offset" else None,
                      auxiliary_loss_fn=(lambda p, y: protocol["interior_change_weight"] * interior_change(p, y))
                      if arm == "interior_change" else None)
            runs.append((seed, out))
    if not args.smoke:
        for seed, out in runs:
            model, _, _ = guarded.build(seed, "case", "b2", None, pilot.DEVICE, None)
            checkpoint = torch.load(out / "best.pt", map_location=pilot.DEVICE, weights_only=True)
            model.load_state_dict(checkpoint["model"])
            pred, truth = pilot.collect(view, confirmation, "case", model)
            json_out(out / "confirmation.json", score(pred, truth, groups[confirmation]))
    json_out(args.out / "completion.json", {"runs": len(runs), "smoke": args.smoke})


if __name__ == "__main__":
    main()
