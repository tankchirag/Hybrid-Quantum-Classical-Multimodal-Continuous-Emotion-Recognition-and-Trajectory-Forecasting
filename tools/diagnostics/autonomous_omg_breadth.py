"""Measure fit-source breadth at a fixed window budget on native OMG."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.autonomous_performance import fit_models, score_models
from tools.diagnostics.omg_expressive_information import MODS, feature_blocks, json_out, read_json, sha
from training.convergence_pilot import identity
from training.training_quantum_attribution import omg_inputs


def balanced_rows(pool, group, chosen, budget):
    available = [pool[group[pool] == g] for g in chosen]
    quota = np.zeros(len(chosen), dtype=int)
    for _ in range(budget):
        valid = [j for j, rows in enumerate(available) if quota[j] < len(rows)]
        if not valid:
            raise ValueError("Selected fit sources lack the fixed window budget")
        j = min(valid, key=lambda i: quota[i])
        quota[j] += 1
    return np.sort(np.concatenate([rows[np.linspace(0, len(rows) - 1, n, dtype=int)]
                                   for rows, n in zip(available, quota, strict=True)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows", "plan", "followup", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(1)
    cfg = read_json(args.plan)["omg"]
    followup = read_json(args.followup)
    data, groups, parts, keys = omg_inputs(args.windows, {
        "confirmation_group_seed": cfg["confirmation_source_seed"],
        "confirmation_sources": cfg["confirmation_sources"]}, followup["source_cap"])
    prior = read_json(args.prior)
    if sha(args.windows / "window_manifest.csv") != prior["manifest_sha256"]:
        raise ValueError("OMG manifest differs from original study")
    if any(v != identity(parts[k], keys, groups[parts[k]]) for k, v in prior["partitions"].items()):
        raise ValueError("OMG partition keys changed")
    fit = parts["fit"]
    selected = np.sort(np.concatenate(list(parts.values())))
    items = [data[i] for i in selected]
    remap = np.full(len(data), -1, dtype=int)
    remap[selected] = np.arange(len(selected))
    truth = (np.stack([r["targets"]["recognition"].numpy()[-1] for r in items]),
             np.stack([r["targets"]["forecast"].numpy() for r in items]))
    pools, masks = [], []
    for m in MODS:
        x = np.stack([r["inputs"][m].numpy() for r in items])
        mask = np.stack([r["inputs"][f"{m}_mask"].numpy() for r in items])
        pools.append(feature_blocks(x, mask)[0])
        masks.append(mask)
    x = np.column_stack((*pools, *masks))
    src = np.unique(groups[fit])
    models = {"all_fit": fit}
    budget = followup["window_budget"]
    for seed in followup["selection_seeds"]:
        order = np.random.default_rng(seed).permutation(src)
        for breadth in followup["source_counts"]:
            rows = balanced_rows(fit, groups, order[:breadth], budget)
            if len(np.unique(groups[rows])) != breadth:
                raise ValueError("Requested training-source count did not survive selection")
            models[f"{breadth}_sources_{seed}"] = rows
    results = {}
    for split in ("inner", "confirmation"):
        target = remap[parts[split]]
        preds = {k: fit_models(x, truth, groups[selected], remap[rows], target, followup["ridge_alpha"])
                 for k, rows in models.items()}
        results[split] = {"metrics": score_models(preds, truth, groups[selected], target)}
    json_out(args.out, {"plan_sha256": sha(args.followup), "implementation_sha256": sha(Path(__file__)),
                        "seconds": time.monotonic() - started, "cells": results,
                        "fit_identities": {k: identity(rows, keys, groups[rows]) for k, rows in models.items()}})


if __name__ == "__main__":
    main()
