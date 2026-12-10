"""Matched CASE joint fits and EDA level/motion identifiability controls."""
import argparse
from functools import partial
from pathlib import Path
import platform
import time

import numpy as np
import torch

from tools.diagnostics.case_raw_representation import history
from tools.diagnostics.omg_expressive_information import json_out, read_json, ridge, sha
from training import case_guarded_waveform as guarded, convergence_pilot as pilot
from training.training_quantum_attribution import score


class View(guarded.View):
    def __init__(self, rows, scale, arm, bounds):
        super().__init__(rows, scale, False)
        self.arm, self.bounds = arm, bounds

    def __getitem__(self, index):
        item = super().__getitem__(index)
        for channel, (name, value) in enumerate(item["modalities"].items()):
            if self.arm == "winsor":
                value = value.clamp(float(self.bounds[0, channel]), float(self.bounds[1, channel]))
            elif self.arm == "eda" and name != "gsr":
                value = torch.zeros_like(value)
            item["modalities"][name] = value
        return item


def center_shape(predicted_current, future_displacements):
    return predicted_current[:, None] + future_displacements - future_displacements.mean(1, keepdims=True)


def controls(rows, fit, held, groups, q, alpha):
    endpoint = np.stack([r[1][-120:, -1] for r in rows])
    x = np.stack([history(a) for a in endpoint])
    lo, hi = np.quantile(endpoint[fit].reshape(-1, 8), q, axis=0)
    clipped = np.stack([history(a) for a in endpoint.clip(lo, hi)])
    eda = np.stack([history(a[:, 2:3]) for a in endpoint])
    now, future = (np.stack([r[i] for r in rows]) for i in (2, 3))
    def predict(features, target):
        return ridge(features[fit], target[fit], features[held], groups[fit], alpha=alpha)

    truth = now[held], future[held]
    metrics = {}
    for name, a in (("all", x), ("winsor", clipped), ("eda", eda)):
        current = predict(a, now)
        hold = np.broadcast_to(current[:, None], truth[1].shape)
        direct = predict(a, future)
        movement = predict(a, future - future[:, :1])
        for method, future_pred in (("hold", hold), ("direct", direct),
                                    ("shape", center_shape(current, movement))):
            metrics[f"{name}_{method}"] = score((current, future_pred), truth, groups[held])
    metrics["mean"] = score((np.broadcast_to(now[fit].mean(0), truth[0].shape),
                             np.broadcast_to(future[fit].mean((0, 1)), truth[1].shape)), truth, groups[held])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "out", "plan", "previous"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = read_json(args.plan)
    previous = read_json(args.previous)
    rows, hashes = guarded.gather(args.raw.resolve(strict=True), cfg["guard_ms"], cfg["windows_per_video"])
    groups = np.array([r[0][0] for r in rows])
    keys = {i: r[0] for i, r in enumerate(rows)}
    parts = {k: np.flatnonzero((groups >= cfg[k][0]) & (groups <= cfg[k][1])) for k in ("fit", "inner", "confirmation")}
    ids = {k: pilot.identity(i, keys, groups[i]) for k, i in parts.items()}
    if hashes != previous["inputs"] or ids != previous["parts"]:
        raise ValueError("Prior guarded data or held keys changed")
    if args.smoke:
        parts = {name: index[:8] for name, index in parts.items()}
    fit, inner, confirmation = parts.values()
    scale = guarded.scaler(rows, fit)
    end = np.concatenate([r[1][-120:, -1] for r in (rows[i] for i in fit)])
    bounds = (np.quantile(end, cfg["quantiles"], axis=0) - scale[0]) / scale[1]
    json_out(args.out/"provenance.json", {"inputs": hashes, "parts": ids, "plan_sha256": sha(args.plan),
        "code_sha256": sha(Path(__file__)), "runner_sha256": sha(Path(pilot.__file__)),
        "previous_sha256": sha(args.previous), "fit_scaler": [v.tolist() for v in scale],
        "standardized_fit_bounds": bounds.tolist(), "python": platform.python_version(),
        "torch": str(torch.__version__), "numpy": np.__version__, "platform": platform.platform(),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)})
    if not args.smoke:
        json_out(args.out/"controls.json", {k: controls(rows, fit, i, groups, cfg["quantiles"], cfg["alpha"])
                                           for k, i in (("inner", inner), ("confirmation", confirmation))})
    for seed in cfg["seeds"][:1] if args.smoke else cfg["seeds"]:
        for arm in cfg["arms"]:
            destination = args.out / f"{arm}_{seed}"
            data = View(rows, scale, arm, bounds)
            builder = partial(guarded.build, seed)
            count = 1 if args.smoke else cfg["epochs"]
            pilot.fit("case", "b2", "direct", data, data, fit, inner, groups[fit], groups[inner], count,
                      destination, seed=seed, deadline=time.monotonic()+240, metric_fn=score,
                      model_optimizer_fn=builder, archive_epoch_weights=True)
            selected = read_json(destination/"selection.json")["epoch"]
            epochs = {"selected": selected, "final": count}
            if not args.smoke:
                epochs["short"] = 3
            results = {}
            for e in sorted(set(epochs.values())):
                model, _, _ = builder("case", "b2", None, pilot.DEVICE, None)
                p = destination / f"model_{e:02d}.pt"
                model.load_state_dict(torch.load(p, map_location=pilot.DEVICE, weights_only=True))
                pred, truth = pilot.collect(data, confirmation, "case", model)
                h = np.broadcast_to(pred[0][:, None], pred[1].shape)
                results[str(e)] = {"path": str(p), "sha256": sha(p),
                    "direct": score(pred, truth, groups[confirmation]),
                    "hold": score((pred[0], h), truth, groups[confirmation])}
            json_out(destination/"confirmation.json", {"epochs": epochs, "evaluations": results})
    json_out(args.out/"complete.json", {"smoke": args.smoke})


if __name__ == "__main__":
    main()
