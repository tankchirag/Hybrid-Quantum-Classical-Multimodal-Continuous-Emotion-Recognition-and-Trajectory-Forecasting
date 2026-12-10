"""Recognition-to-forecast transfer with source-cross-fitted modality estimates."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.autonomous_performance import hold, summaries
from tools.diagnostics.omg_expressive_information import MODS, feature_blocks, json_out, read_json, ridge, sha
from training import convergence_pilot as pilot
from training.convergence_smoke import model_optimizer
from training.training_quantum_attribution import omg_inputs, score


def group_blocks(groups, rows, seed, folds):
    source_ids = np.random.default_rng(seed).permutation(np.unique(groups[rows]))
    if len(source_ids) < folds:
        raise ValueError("Too few independent sources")
    return [rows[np.isin(groups[rows], view)] for view in np.array_split(source_ids, folds)]


def modality_predict(pools, now, groups, fit, held, alpha):
    if set(groups[fit]) & set(groups[held]):
        raise ValueError("State estimates must be generated on disjoint sources")
    return np.stack([ridge(x[fit], now[fit], x[held], groups[fit], alpha=alpha) for x in pools], axis=1)


def crossfit_modalities(pools, now, groups, rows, seed, folds, alpha):
    result = np.empty((len(now), len(pools), 2))
    blocks = group_blocks(groups, rows, seed, folds)
    for held in blocks:
        fit = rows[~np.isin(rows, held)]
        result[held] = modality_predict(pools, now, groups, fit, held, alpha)
    return result[rows]


def learn_precision(pred, target, groups, floor):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    delta = target[:, None, :] - pred
    bias = np.average(delta, weights=w, axis=0)
    error = np.average((delta - bias) ** 2, weights=w, axis=0)
    return bias, 1 / np.maximum(error, floor)


def blend(pred, cover, bias, precision, coverage):
    w = precision[None] * (cover[:, :, None] if coverage else 1.)
    w = w / w.sum(axis=1, keepdims=True)
    return np.sum(w * (pred + bias), axis=1)


def crossfit_states(pools, cover, now, groups, fit_rows, held_rows, seed, plan):
    """Outer-excluded state for fitting dynamics, and deployment state from full fit."""
    alpha, folds = plan["modality_alpha"], plan["crossfit_folds"]
    floor = plan["precision_mse_floor"]
    training = {name: np.empty_like(now) for name in ("static", "coverage")}
    for fold, outer in enumerate(group_blocks(groups, fit_rows, seed, folds)):
        remaining = fit_rows[~np.isin(fit_rows, outer)]
        inner = crossfit_modalities(pools, now, groups, remaining, seed + fold + 1, folds, alpha)
        bias, prec = learn_precision(inner, now[remaining], groups[remaining], floor)
        outer_pred = modality_predict(pools, now, groups, remaining, outer, alpha)
        for name in training:
            training[name][outer] = blend(outer_pred, cover[outer], bias, prec, name == "coverage")
    fit_predictions = crossfit_modalities(pools, now, groups, fit_rows, seed, folds, alpha)
    bias, prec = learn_precision(fit_predictions, now[fit_rows], groups[fit_rows], floor)
    test_predictions = modality_predict(pools, now, groups, fit_rows, held_rows, alpha)
    deploy = {name: blend(test_predictions, cover[held_rows], bias, prec, name == "coverage")
              for name in training}
    info = {"per_modality_oof_bias": bias.tolist(), "per_modality_oof_residual_precision": prec.tolist(),
            "oof_mae": {name: np.abs(values[fit_rows] - now[fit_rows]).mean(0).tolist()
                        for name, values in training.items()}}
    return {name: x[fit_rows] for name, x in training.items()}, deploy, info, test_predictions


def state_forecast(fit_states, future, held_states, groups, alpha):
    """Correct state persistence using future targets and source-excluded input states."""
    horizon = future.shape[1]
    correction = ridge(fit_states, future - hold(fit_states, horizon), held_states, groups, alpha=alpha)
    return hold(held_states, horizon) + correction


def replay_b2(data, partitions, groups, reference, seed):
    record = reference[f"omg/b2/reference/{seed}"]
    path = Path(record["path"])
    if sha(path) != record["checkpoint_sha256"]:
        raise ValueError("B2 reference checkpoint digest mismatch")
    initial = next(iter(pilot.batches(data, partitions["fit"][:8], "omg")))
    model, _, _ = model_optimizer("omg", "b2", initial, torch.device("cpu"))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    if checkpoint["epoch"] != record["epoch"]:
        raise ValueError("B2 reference epoch changed")
    result = {}
    for split, rows in partitions.items():
        pred, truth = pilot.collect(data, rows, "omg", model)
        direct = score(pred, truth, groups[rows])
        if split == "inner" and not np.isclose(pilot.joint(direct, "group_macro_mse"), record["criterion"], atol=1e-6):
            raise ValueError("B2 checkpoint replay did not reproduce selected score")
        result[split] = {"direct": direct, "hold": score((pred[0], hold(pred[0], truth[1].shape[1])), truth, groups[rows])}
    return result, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows", "plan", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    started = time.monotonic()
    torch.set_num_threads(1)
    pilot.DEVICE = torch.device("cpu")
    plan = read_json(args.plan)
    data, groups, parts, keys = omg_inputs(args.windows, plan, plan["cap_per_source"])
    previous_provenance = args.previous / "split_and_input_provenance.json"
    previous = read_json(previous_provenance)["b2"]["omg_b2_provenance"]
    provenance = {k: pilot.identity(rows, keys, groups[rows]) for k, rows in parts.items()}
    manifest = sha(args.windows / "window_manifest.csv")
    if manifest != previous["manifest_sha256"] or provenance != previous["partitions"]:
        raise ValueError("Study keys differ from B2 reference")
    ref_path = args.previous / "checkpoint_manifest.json"
    ref = read_json(ref_path)
    replays, checkpoints = {}, {}
    for seed in plan["reference_checkpoint_seeds"]:
        replays[str(seed)], checkpoints[str(seed)] = replay_b2(data, parts, groups, ref, seed)
        print("replayed B2", seed, flush=True)
    items = [data[i] for i in range(len(data))]
    now = np.stack([r["targets"]["recognition"].numpy()[-1] for r in items])
    future = np.stack([r["targets"]["forecast"].numpy() for r in items])
    pools, masks = [], []
    for m in MODS:
        x = np.stack([r["inputs"][m].numpy() for r in items])
        mask = np.stack([r["inputs"][f"{m}_mask"].numpy() for r in items])
        pools.append(feature_blocks(x, mask)[0])
        masks.append(mask)
    cover = np.column_stack([mask.mean(1) for mask in masks])
    pooled = np.column_stack((*pools, *masks))
    fit = parts["fit"]
    held = np.concatenate((parts["inner"], parts["confirmation"]))
    horizon = future.shape[1]
    alpha = plan["modality_alpha"]
    rec = ridge(pooled[fit], now[fit], pooled[held], groups[fit], alpha=alpha)
    f = ridge(pooled[fit], future[fit], pooled[held], groups[fit], alpha=alpha)
    models = {"pooled_ridge_direct": (rec, f), "pooled_ridge_hold": (rec, hold(rec, horizon)),
              "observed_current_oracle": (now[held], hold(now[held], horizon))}
    mean_rec = np.broadcast_to(now[fit].mean(0), now[held].shape)
    mean_forecast = np.broadcast_to(future[fit].mean((0, 1)), future[held].shape)
    models["train_mean"] = mean_rec, mean_forecast
    crossing, diagnostics = {}, {}
    for seed in plan["crossfit_seeds"]:
        train, deploy, diag, modality_held = crossfit_states(pools, cover, now, groups, fit, held, seed, plan)
        diagnostics[str(seed)] = diag
        for arm, pred in deploy.items():
            models[f"{arm}_hold_{seed}"] = pred, hold(pred, horizon)
            forecast = state_forecast(train[arm], future[fit], pred, groups[fit], plan["state_dynamics_alpha"])
            models[f"{arm}_dynamics_{seed}"] = pred, forecast
        crossing[str(seed)] = modality_held
    records = {}
    for name in ("inner", "confirmation"):
        rows = parts[name]
        select = np.isin(held, rows)
        if not np.array_equal(held[select], rows):
            raise ValueError("Held evaluation order changed")
        truth = now[rows], future[rows]
        stats = {k: score((p[select], q[select]), truth, groups[rows]) for k, (p, q) in models.items()}
        for s, replay in replays.items():
            stats.update({f"b2_{arm}_{s}": value for arm, value in replay[name].items()})
        spread = np.std(crossing[str(plan["crossfit_seeds"][0])][select], axis=1)
        error = np.abs(models[f"coverage_hold_{plan['crossfit_seeds'][0]}"][0][select] - truth[0])
        uncertainty_association = [float(np.corrcoef(spread[:, j], error[:, j])[0, 1]) for j in range(2)]
        level_transfer = {}
        for seed in plan["crossfit_seeds"]:
            first, second = (models[f"{arm}_hold_{seed}"][0][select] for arm in ("coverage", "static"))
            change = first - second
            # E[(new-y_future)^2-(old-y_future)^2] equals present-state error effect minus
            # twice the interaction of prediction change and subsequent observed displacement.
            present = (first - truth[0]) ** 2 - (second - truth[0]) ** 2
            interaction = -2 * change[:, None] * (truth[1] - truth[0][:, None])
            future_effect = present[:, None] + interaction
            check = (first[:, None] - truth[1]) ** 2 - (second[:, None] - truth[1]) ** 2
            if not np.allclose(future_effect, check, atol=1e-10):
                raise ValueError("Hold transfer decomposition failed")
            macro = lambda x: np.mean([x[groups[rows] == g].mean(axis=tuple(range(x.ndim - 1)))
                                       for g in np.unique(groups[rows])], axis=0).tolist()
            level_transfer[str(seed)] = {"present_effect": macro(present), "future_level_effect": macro(future_effect),
                                         "displacement_interaction": macro(interaction)}
        records[name] = {"metrics": stats, "target": summaries(*truth),
                         "disagreement_absolute_error_pearson_descriptive": uncertainty_association,
                         "coverage_minus_static_hold_decomposition": level_transfer}
    json_out(args.out / "evaluation.json", records)
    json_out(args.out / "fit_diagnostics.json", {"crossfit": diagnostics, "frozen_b2_fit_metrics": {
        seed: r["fit"] for seed, r in replays.items()}})
    json_out(args.out / "provenance.json", {"checkpoint_replays": checkpoints, "parts": provenance,
        "manifest_sha256": manifest, "previous_manifest_sha256": sha(ref_path),
        "previous_provenance_sha256": sha(previous_provenance), "plan_sha256": sha(args.plan),
        "runner_sha256": sha(Path(__file__)), "seconds": time.monotonic() - started, "gpu": False})


if __name__ == "__main__":
    main()
