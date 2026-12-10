"""Distinguish level shifts from motion in the fixed cross-fitted forecasts."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.autonomous_performance import hold
from tools.diagnostics.omg_expressive_information import MODS, feature_blocks, json_out, read_json, sha
from tools.diagnostics.recognition_first import crossfit_states, state_forecast
from training.convergence_pilot import identity
from training.training_quantum_attribution import omg_inputs, score


def center_shape(now, forecast):
    return now[:, None] + (forecast - forecast.mean(1, keepdims=True))


def error_terms(forecast, target):
    error = forecast - target
    mean = error.mean(1, keepdims=True)
    return mean[:, 0] ** 2, ((error - mean) ** 2).mean(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows", "plan", "followup", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    plan = read_json(args.plan)
    prov = read_json(args.prior / "provenance.json")
    data, groups, parts, keys = omg_inputs(args.windows, plan, plan["cap_per_source"])
    if (sha(args.windows / "window_manifest.csv") != prov["manifest_sha256"]
            or sha(args.plan) != prov["plan_sha256"]
            or {k: identity(rows, keys, groups[rows]) for k, rows in parts.items()} != prov["parts"]):
        raise ValueError("Source identities differ from primary state study")
    items = [data[i] for i in range(len(data))]
    now = np.stack([r["targets"]["recognition"].numpy()[-1] for r in items])
    future = np.stack([r["targets"]["forecast"].numpy() for r in items])
    pools, cover = [], []
    for m in MODS:
        x = np.stack([r["inputs"][m].numpy() for r in items])
        mask = np.stack([r["inputs"][f"{m}_mask"].numpy() for r in items])
        pools.append(feature_blocks(x, mask)[0])
        cover.append(mask.mean(1))
    cover = np.column_stack(cover)
    fit = parts["fit"]
    held = np.concatenate((parts["inner"], parts["confirmation"]))
    results = {split: {} for split in ("inner", "confirmation")}
    primary = read_json(args.prior / "evaluation.json")
    for seed in plan["crossfit_seeds"]:
        train, deploy, _, _ = crossfit_states(pools, cover, now, groups, fit, held, seed, plan)
        for arm, rec in deploy.items():
            raw = state_forecast(train[arm], future[fit], rec, groups[fit], plan["state_dynamics_alpha"])
            centered = center_shape(rec, raw)
            baseline = hold(rec, raw.shape[1])
            if not np.allclose(centered.mean(1), rec) or not np.allclose(np.diff(centered, axis=1), np.diff(raw, axis=1)):
                raise ValueError("Centering changed motion or failed to preserve the estimated level")
            for split in results:
                rows = parts[split]
                mask = np.isin(held, rows)
                actual = future[rows]
                g = groups[rows]
                outputs = {}
                for name, f in (("hold", baseline), ("dynamics", raw), ("centered_shape", centered)):
                    estimate = f[mask]
                    metrics = score((rec[mask], estimate), (now[rows], actual), g)
                    level, shape = error_terms(estimate, actual)
                    reduced = np.mean([np.mean((level + shape)[g == i], axis=0) for i in np.unique(g)], axis=0)
                    if not np.allclose(reduced, [v["group_macro_mse"] for v in metrics["forecast"].values()]):
                        raise ValueError("Forecast error decomposition is inconsistent")
                    if name != "centered_shape":
                        for channel, values in metrics["forecast"].items():
                            reference = primary[split]["metrics"][f"{arm}_{name}_{seed}"]["forecast"][channel]
                            if not np.isclose(values["group_macro_mse"], reference["group_macro_mse"], atol=1e-8):
                                raise ValueError("State forecast reference was not reproduced")
                    parts_macro = [np.mean([np.mean(x[g == i], axis=0) for i in np.unique(g)], axis=0).tolist()
                                   for x in (level, shape)]
                    outputs[name] = {"metrics": metrics, "horizon_mean_error": parts_macro[0],
                                     "centered_shape_error": parts_macro[1]}
                results[split][f"{arm}_{seed}"] = outputs
    json_out(args.out, {"cells": results, "implementation_sha256": sha(Path(__file__)),
                        "plan_sha256": sha(args.followup), "seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
