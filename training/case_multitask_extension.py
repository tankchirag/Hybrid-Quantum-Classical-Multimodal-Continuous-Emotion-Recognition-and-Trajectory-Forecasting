"""One-seed cross-wrapper screen of the B2 forecast-level objective effect."""
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.omg_expressive_information import json_out, read_json, sha
from training import case_guarded_waveform as guarded, convergence_pilot as pilot
from training.training_quantum_attribution import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "out", "plan", "extension", "primary"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg, extension = read_json(args.plan), read_json(args.extension)
    primary = read_json(args.primary / "provenance.json")
    rows, hashes = guarded.gather(args.raw.resolve(strict=True), cfg["guard_ms"], cfg["windows_per_video"])
    keys = {i: row[0] for i, row in enumerate(rows)}
    groups = np.array([row[0][0] for row in rows])
    parts = {k: np.flatnonzero((groups >= cfg[k][0]) & (groups <= cfg[k][1])) for k in ("fit", "inner", "confirmation")}
    if (hashes != primary["inputs"] or sha(args.plan) != primary["plan_sha256"]
            or {k: pilot.identity(i, keys, groups[i]) for k, i in parts.items()} != primary["parts"]):
        raise ValueError("Cross-wrapper inputs differ from primary benchmark")
    fit, inner, confirmation = parts.values()
    view = guarded.View(rows, guarded.scaler(rows, fit), False)
    seed = extension["seed"]
    for method in extension["methods"]:
        builder = partial(guarded.build, seed)
        smoke = args.out / f"{method}_smoke"
        pilot.fit("case", method, "forecast_only", view, view, fit[:8], inner[:8], groups[fit[:8]],
                  groups[inner[:8]], 1, smoke, seed=seed, deadline=time.monotonic()+120, model_optimizer_fn=builder)
        for arm in extension["objectives"]:
            out = args.out / f"{method}_{arm}"
            pilot.fit("case", method, arm, view, view, fit, inner, groups[fit], groups[inner], cfg["epochs"],
                      out, seed=seed, deadline=time.monotonic()+300, metric_fn=score,
                      model_optimizer_fn=builder, archive_epoch_weights=True)
            model, _, _ = builder("case", method, None, pilot.DEVICE, None)
            weights = out / f"model_{cfg['epochs']:02d}.pt"
            model.load_state_dict(torch.load(weights, map_location=pilot.DEVICE, weights_only=True), strict=True)
            pred, truth = pilot.collect(view, confirmation, "case", model)
            json_out(out / "confirmation.json", {"metrics": score(pred, truth, groups[confirmation]),
                                                 "path": str(weights), "sha256": sha(weights)})
    json_out(args.out / "complete.json", {"seed": seed, "plan_sha256": sha(args.extension),
        "code_sha256": sha(Path(__file__)), "matched_primary_provenance_sha256": sha(args.primary / "provenance.json")})


if __name__ == "__main__":
    main()
