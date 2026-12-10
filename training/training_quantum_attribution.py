"""Bounded development studies for B2 training and within-topology quantum attribution."""
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from models.fusion.omg_circuit_controls import TREATMENTS, control_map
from quantum.unified_pqc import UnifiedPQC
from tools.diagnostics.omg_attribution_contract import CONTROLS, digest
from tools.diagnostics.omg_expressive_information import json_out, metric, read_json, sha
from tools.diagnostics.omg_signal_probe import transition_errors
from training import case_guarded_waveform as guarded, convergence_pilot as pilot
from training.convergence_smoke import MODELS, config_for, model_inputs, split_omg, to_namespace
from training.final_multiseed import detailed_metrics
from training.omg_optimizer_safety import assert_optimizer_complete, initialize_model_parameters
from training.omg_production_remediation import rows_for
from training.train_case_four_method_cv import check_model_no_history


def horizon_adjustment(pred, truth, first, last):
    error = (pred[1] - truth[1]).square()
    weights = torch.linspace(first, last, error.shape[1], dtype=error.dtype, device=error.device)
    return (error * (weights / weights.mean() - 1)[None, :, None]).mean()


def score(pred, truth, groups):
    result = detailed_metrics(pred, truth, groups)
    direction = transition_errors(pred, truth)
    result["terminal_displacement"] = {}
    for j, channel in enumerate(("valence", "arousal")):
        result["forecast"][channel]["direction_strata"] = direction[channel]
        for h, row in enumerate(result["forecast"][channel]["horizon_metrics"]):
            estimate, observed = pred[1][:, h, j], truth[1][:, h, j]
            row.update(prediction_mean=float(estimate.mean()), target_mean=float(observed.mean()))
        p = pred[1][:, -1, j] - pred[1][:, 0, j]
        y = truth[1][:, -1, j] - truth[1][:, 0, j]
        stats = metric(p, y)
        zero = float(np.mean(y ** 2))
        gm = [float(np.mean((p[groups == g] - y[groups == g]) ** 2)) for g in np.unique(groups)]
        stats.update(zero_mse=zero, skill_vs_zero=1 - stats["mse"] / zero if zero > 1e-15 else None,
                     anonymous_group_mse=gm, group_macro_mse=float(np.mean(gm)), worst_group_mse=max(gm))
        result["terminal_displacement"][channel] = stats
        for task, k in (("recognition", 0), ("forecast", 1)):
            error = pred[k][..., j] - truth[k][..., j]
            result[task][channel]["anonymous_group_bias"] = [
                float(error[groups == g].mean()) for g in np.unique(groups)]
    return result


def build_omg(treatment, dropout, counters, state, domain, method, batch, device, info):
    cfg, config_hash = config_for(Path("configs"), method, "direct", {"lr": .0003})
    if dropout is not None:
        cfg["model"]["dropout"] = dropout
    model = MODELS[method](to_namespace(cfg))
    names = CONTROLS.get(method, ())
    for name in names:
        setattr(model.fusion, name, control_map(getattr(model.fusion, name), treatment))
    model.to(device)
    check_model_no_history(model)
    initialize_model_parameters(model, model_inputs(batch))
    for name in names:
        module = getattr(model.fusion, name)
        if isinstance(module, UnifiedPQC):
            def count(_module, inputs, name=name):
                x = inputs[0]
                counters[name]["qnode_forward_calls"] += 1
                counters[name]["angle_vectors"] += x.shape[0] * x.shape[1]
            counters[name] = {"qnode_forward_calls": 0, "angle_vectors": 0}
            module.register_forward_pre_hook(count)
    prefixes = tuple(f"fusion.{name}." for name in names)
    state["shared_sha256"] = digest((n, p.cpu()) for n, p in model.named_parameters()
                                     if not n.startswith(prefixes))
    state["map_sha256"] = map_hashes(model, method)
    state["config_sha256"] = config_hash
    state["parameters_by_component"] = {}
    for n, p in model.named_parameters():
        component = ".".join(n.split(".")[:2]) if n.startswith(("fusion.", "temporal_model.")) else n.split(".")[0]
        stat = state["parameters_by_component"].setdefault(component, {"total": 0, "trainable": 0})
        stat["total"] += p.numel()
        stat["trainable"] += p.numel() if p.requires_grad else 0
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=.0003, weight_decay=cfg["optimizer"]["weight_decay"])
    assert_optimizer_complete(model, optimizer)
    return model, optimizer, 1.


def map_hashes(model, topology):
    return {name: digest((n, p.cpu()) for n, p in getattr(model.fusion, name).named_parameters())
            for name in CONTROLS.get(topology, ())}


def omg_inputs(path, protocol, cap):
    ds = OMGNativeVAWindowDataset(path, "train", verify_other_development_payloads=False, decoded_cache_shards=64)
    fit_pool, inner = split_omg(ds)
    order = np.random.default_rng(protocol["confirmation_group_seed"]).permutation(sorted(fit_pool))
    confirmation = set(order[:protocol["confirmation_sources"]])
    split = {"fit": fit_pool - confirmation, "inner": inner, "confirmation": confirmation}
    assert len(set.union(*split.values())) == sum(len(v) for v in split.values())
    parts = {k: np.asarray(rows_for(ds, v, cap)) for k, v in split.items()}
    keys = {i: (sid, sequence, int(offset)) for i, (_, offset, sid, sequence) in enumerate(ds.items)}
    groups = np.array([k[0] for k in keys.values()])
    return ds, groups, parts, keys


def diagnostics_omg(data, parts, groups):
    result = {}
    for name, rows in parts.items():
        stats = []
        for g in np.unique(groups[rows]):
            ids = rows[groups[rows] == g]
            batches = list(pilot.batches(data, ids, "omg"))
            valence = np.concatenate([b["recognition_targets"]["continuous"]["valence"].numpy() for b in batches])
            arousal = np.concatenate([b["recognition_targets"]["continuous"]["arousal"].numpy() for b in batches])
            media = {}
            for mod in batches[0]["modalities"]:
                x = torch.cat([b["modalities"][mod] for b in batches])
                m = torch.cat([b["modality_masks"][mod] for b in batches])
                observed = x[m]
                media[mod] = {"observed_fraction": float(m.float().mean()), "feature_rms": float(observed.square().mean().sqrt())}
            intervals = {}
            for i in ids:
                metadata = data[int(i)]["metadata"]
                intervals.setdefault(metadata["sequence_id"], []).append(metadata["start_index"])
            gaps = [gap for values in intervals.values() for gap in np.diff(sorted(values))]
            stats.append({"windows": len(ids), "target_mean": [float(valence.mean()), float(arousal.mean())],
                          "target_sd": [float(valence.std()), float(arousal.std())], "modalities": media,
                          "adjacent_selected_sequence_pairs": len(gaps), "adjacent_pairs_with_overlap": sum(int(g < data.T) for g in gaps)})
        result[name] = stats
    return result


def run_trial(root, domain, method, treatment, seed, data, groups, parts, epochs, builder, state, counters,
              auxiliary=None):
    out = root / f"{domain}_{method}_{treatment}_{seed}"
    fit, inner, confirmation = (parts[k] for k in ("fit", "inner", "confirmation"))
    started = time.monotonic()
    pilot.fit(domain, method, "direct", data, data, fit, inner, groups[fit], groups[inner], epochs, out,
              seed=seed, deadline=started + 210, metric_fn=score, model_optimizer_fn=builder,
              auxiliary_loss_fn=auxiliary)
    elapsed_fit = time.monotonic() - started
    initial = dict(state)
    training_counts = {k: dict(v) for k, v in counters.items()}
    torch.manual_seed(seed)
    batch = pilot.to_device(next(iter(pilot.batches(data, fit[:8], domain))), pilot.DEVICE)
    model, _, _ = builder(domain, method, batch, pilot.DEVICE, None)
    if state != initial:
        raise ValueError("Initialization was not reproducible")
    chosen = read_json(out / "selection.json")
    if sha(out / "best.pt") != chosen["checkpoint_sha256"]:
        raise ValueError("Checkpoint bytes changed")
    checkpoint = torch.load(out / "best.pt", map_location=pilot.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    after = map_hashes(model, method)
    changed = {k: v != state["map_sha256"][k] for k, v in after.items()}
    if any(v != (treatment != "frozen") for v in changed.values()):
        raise ValueError("Circuit trainability check failed")
    pred, truth = pilot.collect(data, inner, domain, model)
    replay = score(pred, truth, groups[inner])
    if not np.isclose(pilot.joint(replay, chosen["criterion_field"]), chosen["criterion"], rtol=2e-6):
        raise ValueError("Checkpoint score could not be reproduced")
    pred, truth = pilot.collect(data, confirmation, domain, model)
    json_out(out / "confirmation.json", score(pred, truth, groups[confirmation]))
    if method in CONTROLS:
        if set(initial["map_sha256"]) != set(changed):
            raise ValueError("Circuit maps were not tracked")
    json_out(out / "run_contract.json", {"initial": initial, "map_changed": changed,
             "fit_seconds": elapsed_fit, "all_seconds": time.monotonic() - started,
             "qnode_calls_fit_and_epoch_evaluations": training_counts,
             "qnode_calls_checkpoint_replay_and_confirmation": counters})


def run_omg(args, plan, stage):
    settings = plan["omg"]
    attribution = read_json(Path(plan["quantum_followup_config"]))
    if tuple(attribution["treatments"]) != TREATMENTS or tuple(attribution["topologies"]) != tuple(CONTROLS):
        raise ValueError("Attribution recipe changed")
    quantum = stage in ("quantum", "smoke")
    cap = settings["quantum_cap" if quantum else "generalization_cap"]
    data, groups, parts, keys = omg_inputs(args.windows, settings, cap)
    prefix = "omg_quantum" if quantum else "omg_b2"
    json_out(args.out / f"{prefix}_provenance.json", {
        "manifest_sha256": sha(args.windows / "window_manifest.csv"),
        "attribution_config_sha256": sha(Path(plan["quantum_followup_config"])),
        "plan_sha256": sha(args.plan), "implementation_sha256": sha(Path(__file__)),
        "runner_sha256": sha(Path(pilot.__file__)), "cap": cap,
        "partitions": {k: pilot.identity(i, keys, groups[i]) for k, i in parts.items()}})
    if stage == "smoke":
        parts = {k: v[:8] for k, v in parts.items()}
    elif not quantum:
        json_out(args.out / "omg_distribution.json", diagnostics_omg(data, parts, groups))
    if stage != "smoke":
        for name in ("inner", "confirmation"):
            fit, target = parts["fit"], parts[name]
            json_out(args.out / f"{prefix}_references_{name}.json",
                     pilot.references("omg", data, data, fit, target, groups[fit], groups[target], metric_fn=score))
    epochs = 1 if stage == "smoke" else settings["quantum_epochs" if quantum else "generalization_epochs"]
    cells = [(m, t) for m in CONTROLS for t in TREATMENTS] if quantum else [("b2", "reference"), ("b2", "dropout")]
    if stage == "smoke":
        cells += [("b2", "reference"), ("b2", "dropout")]
    seeds = [args.seed] if quantum else plan["seed_policy"]["b2"]
    for seed in seeds:
        for method, treatment in cells:
            state, counters = {}, {}
            dropout = settings["dropout"] if treatment == "dropout" else None
            builder = partial(build_omg, treatment, dropout, counters, state)
            run_trial(args.out, "omg", method, treatment, seed, data, groups, parts, epochs, builder, state, counters)
        if quantum:
            for method in CONTROLS:
                initial = {t: read_json(args.out / f"omg_{method}_{t}_{seed}/run_contract.json")["initial"] for t in TREATMENTS}
                if len({s["shared_sha256"] for s in initial.values()}) != 1:
                    raise ValueError("Shared topology weights differ")
                if any(initial[t]["map_sha256"] != initial["trainable"]["map_sha256"] for t in ("frozen", "nonentangling")):
                    raise ValueError("Initial circuit rotation weights differ")


def run_case(args, plan):
    p = plan["case"]
    rows, hashes = guarded.gather(args.raw.resolve(strict=True), p["guard_ms"], p["windows_per_video"])
    keys = {i: r[0] for i, r in enumerate(rows)}
    groups = np.asarray([k[0] for k in keys.values()])
    parts = {k: np.flatnonzero(np.isin(groups, p[k])) for k in ("fit", "inner", "confirmation")}
    fit = parts["fit"]
    if len(set(np.concatenate(list(parts.values())))) != len(rows):
        raise ValueError("CASE cohort partition changed")
    data = guarded.View(rows, guarded.scaler(rows, fit), False)
    json_out(args.out / "case_provenance.json", {"raw_sha256": hashes, "plan_sha256": sha(args.plan),
        "partitions": {k: pilot.identity(i, keys, groups[i]) for k, i in parts.items()}})
    for name in ("inner", "confirmation"):
        target = parts[name]
        ref = guarded.baselines(rows, fit, target, groups)
        json_out(args.out / f"case_references_{name}.json", ref)
    for seed in plan["seed_policy"]["b2"]:
        for treatment in ("reference", "late_weight"):
            adjust = partial(horizon_adjustment, first=p["first_horizon_weight"], last=p["last_horizon_weight"])
            run_trial(args.out, "case", "b2", treatment, seed, data, groups, parts, p["epochs"],
                      partial(guarded.build, seed), {}, {}, adjust if treatment == "late_weight" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "b2", "quantum"))
    for name in ("windows", "raw", "out", "plan"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("GPU worker required")
    plan = read_json(args.plan)
    run_omg(args, plan, args.stage)
    if args.stage == "b2":
        run_case(args, plan)
    json_out(args.out / "complete.json", {"stage": args.stage, "seed": args.seed, "gpu": torch.cuda.get_device_name(0)})


if __name__ == "__main__":
    main()
