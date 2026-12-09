"""Guarded CASE comparison of the three supervision objectives."""
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.case_raw_representation import history
from tools.diagnostics.omg_expressive_information import json_out, read_json, ridge, sha
from training import case_guarded_waveform as guarded, convergence_pilot as pilot
from training.case_integrated_program import cutoff_check
from training.training_quantum_attribution import score


TASKS = {"direct": ("recognition", "forecast"), "recognition": ("recognition",), "forecast_only": ("forecast",)}


def task_error(stats, task):
    return sum(v["group_macro_mse"] for v in stats[task].values())


def eda_loso(x, target, groups):
    out = np.empty_like(target, dtype=float)
    for group in np.unique(groups):
        held = groups == group
        out[held] = ridge(x[~held], target[~held], x[held], groups[~held], alpha=100.)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "out", "plan"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = read_json(args.plan)
    raw = args.raw.resolve(strict=True)
    rows, hashes = guarded.gather(raw, cfg["guard_ms"], cfg["windows_per_video"])
    checks = cutoff_check(raw, rows)
    keys = {i: r[0] for i, r in enumerate(rows)}
    groups = np.array([r[0][0] for r in rows])
    parts = {k: np.flatnonzero((groups >= cfg[k][0]) & (groups <= cfg[k][1]))
             for k in ("fit", "inner", "confirmation")}
    all_rows = np.concatenate(list(parts.values()))
    if len(all_rows) != len(rows) or len(np.unique(all_rows)) != len(rows):
        raise ValueError("Participant split overlap or omission")
    if args.smoke:
        parts = {k: i[:8] for k, i in parts.items()}
    fit, inner, confirmation = parts.values()
    view = guarded.View(rows, guarded.scaler(rows, fit), False)
    eda = np.stack([history(r[1][-120:, -1, 2:3]) for r in rows])
    now = np.stack([r[2] for r in rows])
    future = np.stack([r[3] for r in rows])
    json_out(args.out/"provenance.json", {"inputs": hashes, "cutoff_checks": checks,
        "parts": {k: pilot.identity(i, keys, groups[i]) for k, i in parts.items()},
        "plan_sha256": sha(args.plan), "code_sha256": sha(Path(__file__)),
        "runner_sha256": sha(Path(pilot.__file__)), "gpu": torch.cuda.get_device_name(0)})
    if not args.smoke:
        refs = {}
        for label, h in (("inner", inner), ("confirmation", confirmation)):
            refs[label] = guarded.baselines(rows, fit, h, groups)
            current = ridge(eda[fit], now[fit], eda[h], groups[fit], alpha=100.)
            persistence = np.broadcast_to(current[:, None], future[h].shape)
            refs[label]["eda_ridge"] = score((current, persistence), (now[h], future[h]), groups[h])
        prediction = eda_loso(eda, now, groups)
        zero = np.zeros_like(future)
        loso = score((prediction, zero), (now, zero), groups)["recognition"]
        # Author units use a 4.5 slope; fold means apply sqrt before averaging.
        for value in loso.values():
            value["mean_subject_rmse_author_units"] = float(4.5 * np.sqrt(value["anonymous_group_mse"]).mean())
        json_out(args.out/"eda_loso.json", loso)
        json_out(args.out/"references.json", refs)
    for seed in cfg["seeds"][:1] if args.smoke else cfg["seeds"]:
        for arm, tasks in TASKS.items():
            runs = args.out/f"{arm}_{seed}"
            epochs = 1 if args.smoke else cfg["epochs"]
            pilot.fit("case", "b2", arm, view, view, fit, inner, groups[fit], groups[inner], epochs,
                      runs, seed=seed, deadline=time.monotonic()+180, metric_fn=score,
                      model_optimizer_fn=partial(guarded.build, seed), archive_epoch_weights=True)
            history_rows = [read_json(runs/f"epoch_{e:02d}.json") for e in range(1, epochs+1)]
            chosen = {t: min(history_rows, key=lambda x: task_error(x["evaluation"]["held"], t))["epoch"]
                      for t in tasks}
            chosen["fixed"] = epochs
            output = {}
            for e in sorted(set(chosen.values())):
                model, _, _ = guarded.build(seed, "case", "b2", None, pilot.DEVICE, None)
                weights = runs / f"model_{e:02d}.pt"
                model.load_state_dict(torch.load(weights, map_location=pilot.DEVICE, weights_only=True), strict=True)
                pred, truth = pilot.collect(view, confirmation, "case", model)
                confirm = score(pred, truth, groups[confirmation])
                persistence = None
                if "recognition" in tasks:
                    hold = np.broadcast_to(pred[0][:, None], pred[1].shape)
                    persistence = score((pred[0], hold), truth, groups[confirmation])
                output[str(e)] = {"confirmation": confirm, "recognition_hold": persistence,
                                  "path": str(weights), "sha256": sha(weights)}
            json_out(runs/"comparison.json", {"selection": chosen, "epochs": output})
    json_out(args.out/"complete.json", {"smoke": args.smoke})


if __name__ == "__main__":
    main()
