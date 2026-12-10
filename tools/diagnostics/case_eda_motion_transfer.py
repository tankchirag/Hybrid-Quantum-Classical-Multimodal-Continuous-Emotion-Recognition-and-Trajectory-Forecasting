"""Test whether the exploratory EDA change signal survives held clips."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.assemble_training_quantum_attribution import interval
from tools.diagnostics.case_raw_representation import history
from tools.diagnostics.omg_expressive_information import json_out, read_json, ridge, sha
from training import case_guarded_waveform as guarded
from training.autonomous_case_resolution import center_shape
from training.convergence_pilot import identity
from training.training_quantum_attribution import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "plan", "followup", "primary", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    p, extra, prior = [read_json(v) for v in (args.plan, args.followup, args.primary)]
    rows, hashes = guarded.gather(args.raw.resolve(strict=True), p["guard_ms"], p["windows_per_video"])
    groups = np.array([r[0][0] for r in rows])
    videos = [r[0][1] for r in rows]
    keys = {i: row[0] for i, row in enumerate(rows)}
    parts = {k: np.flatnonzero((groups >= p[k][0]) & (groups <= p[k][1])) for k in ("fit", "inner", "confirmation")}
    if hashes != prior["inputs"] or sha(args.plan) != prior["plan_sha256"] or any(
        identity(rows, keys, groups[rows]) != prior["parts"][k] for k, rows in parts.items()
    ):
        raise ValueError("Guarded CASE inputs changed")
    x = np.stack([history(r[1][-120:, -1, 2:3]) for r in rows])
    now, f = (np.stack([r[i] for r in rows]) for i in (2, 3))
    shift = f - f[:, :1]
    result = {}
    for cohort in ("inner", "confirmation"):
        for suffix in extra["clips"]:
            same = np.asarray([v.endswith(f"-{suffix}") for v in videos])
            held = parts[cohort][same[parts[cohort]]]
            for scenario, train_mask in (("familiar", same), ("crossed", ~same)):
                fit = parts["fit"][train_mask[parts["fit"]]]
                if set(groups[fit]) & set(groups[held]) or (scenario == "crossed" and
                        {videos[i] for i in fit} & {videos[i] for i in held}):
                    raise ValueError("Held group/clip leakage")
                rec = ridge(x[fit], now[fit], x[held], groups[fit], alpha=p["alpha"])
                displacement = ridge(x[fit], shift[fit], x[held], groups[fit], alpha=p["alpha"])
                values = score((rec, center_shape(rec, displacement)), (now[held], f[held]), groups[held])
                result[f"{cohort}_{suffix}_{scenario}"] = {"fit": identity(fit, keys, groups[fit]),
                    "held": identity(held, keys, groups[held]), "metrics": values,
                    "paired_first_future_vs_zero": {c: interval(np.asarray(v["anonymous_group_mse"]) -
                        v["anonymous_group_zero_mse"]) for c, v in values["first_future_displacement"].items()}}
    json_out(args.out, {"plan_sha256": sha(args.followup), "source_sha256": sha(Path(__file__)),
                        "seconds": time.monotonic() - started, "results": result})


if __name__ == "__main__":
    main()
