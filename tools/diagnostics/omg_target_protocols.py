"""Evaluate native and reconstructed targets on identical dev windows."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from datasets.preprocessing.omg.matched_pchip_protocol import reconstruct, with_reconstructed_targets
from tools.diagnostics.omg_expressive_grouped_pilot import tune
from tools.diagnostics.omg_expressive_information import (
    CHANNELS, MODS, contrasts, csv_out, json_out, load_data, probes, read_json, read_rows,
    ridge, safe_path, score, sha, transition_summary,
)


def paired_data(root, windows, *, raw_history=False):
    conf = read_json(windows / "effective_config.json")["effective_configuration"]
    source_path = safe_path(root, conf["inputs"]["enriched_csv"])
    if sha(source_path) != read_json(windows / "summary.json")["input_sha256"]["enriched"]:
        raise ValueError("Annotation coverage metadata digest mismatch")
    all_spans = {}
    for row in read_rows(source_path):
        if row["partition"] not in ("train", "validation"):
            raise ValueError("Refuse nondevelopment metadata")
        if row["partition"] == "train":
            pair = row["source_id"], row["sequence_id"]
            all_spans.setdefault(pair, []).append({
                "sample_id": row["sample_id"], "start": float(row["start_time"]),
                "end": float(row["end_time"]), "source_id": pair[0], "sequence_id": pair[1],
            })
    targets = {part: [] for part in ("train", "validation")}
    histories = {part: [] for part in targets}
    variants = {"primary": {}, "strict_touching": {"max_gap": 0.},
                "early_anchor": {"placement": .25}, "late_anchor": {"placement": .75},
                "linear_midpoint": {"linear": True}}

    def observe(part, pair, t, utterances, labels, shard):
        all_rows = sorted(all_spans[pair], key=lambda row: (row["start"], row["end"], row["sample_id"]))
        used = {u["sample_id"] for u in utterances}
        valid = [u["sample_id"] in used for u in all_rows]
        va = [labels[u["sample_id"]][2:] if keep else [np.nan, np.nan]
              for u, keep in zip(all_rows, valid, strict=True)]
        recon = {name: reconstruct(t, all_rows, va, valid=valid, **kwargs)
                 for name, kwargs in variants.items()}
        targets[part].append((recon, t[:, 9]))
        if raw_history:
            histories[part].append(([shard[f"{m}_history"] for m in MODS],
                                    np.stack([shard[f"{m}_mask"] for m in MODS], axis=2)))

    original, provenance = load_data(root, windows, observe=observe)
    paired, summaries, sensitivity, kept_history = {}, {}, {}, {}
    for part, pieces in targets.items():
        values = {k: np.concatenate([r[k].values for r, _ in pieces]) for k in variants}
        latest = np.concatenate([r["primary"].anchor_end for r, _ in pieces])
        cutoff = np.concatenate([c for _, c in pieces])
        native, pchip, mask = with_reconstructed_targets(original[part], values["primary"])
        paired[part] = native, pchip
        if raw_history:
            kept_history[part] = (
                [np.concatenate([x[j] for x, _ in histories[part]])[mask] for j in range(len(MODS))],
                np.concatenate([m for _, m in histories[part]])[mask],
            )
        summaries[part] = {
            "before_intersection": transition_summary(original[part]),
            "native_matched": transition_summary(native), "pchip_matched": transition_summary(pchip),
            "all_history_grid_supported_count": int(np.isfinite(values["primary"][:, :10]).all((1, 2)).sum()),
            "all_forecast_grid_supported_count": int(np.isfinite(values["primary"][:, 10:]).all((1, 2)).sum()),
            "sources_retained": len(set(native.source)), "windows_retained": int(mask.sum()),
            "native_visible_utterances_before_intersection": count_visible_utterances(original[part]),
            "native_visible_utterances_on_intersection": count_visible_utterances(native),
            "monologues_before_intersection": len({k[:2] for k in original[part].keys}),
            "monologues_on_intersection": len({k[:2] for k in native.keys}),
            "retention_fraction": float(mask.mean()),
            "recognition_latest_anchor_end_after_cutoff": int((latest[mask, 9] > cutoff[mask]+1e-9).sum()),
            "any_history_anchor_end_after_cutoff": int((latest[mask, :10] > cutoff[mask, None]+1e-9).any(1).sum()),
            "forecast_anchor_end_after_cutoff_count_by_horizon": (latest[mask, 10:] > cutoff[mask, None]+1e-9).sum(0).tolist(),
        }
        sensitivity[part] = {}
        for variant in variants:
            eligible = np.isfinite(values[variant]).all((1, 2))
            common = mask & eligible
            error = values[variant][common]-values["primary"][common]
            sensitivity[part][variant] = {
                "eligible": int(eligible.sum()), "matched_vs_primary": int(common.sum()),
                "mae_by_channel_on_common_grid": np.abs(error).mean((0, 1)).tolist() if len(error) else None,
                "rmse_by_channel_on_common_grid": np.sqrt((error**2).mean((0, 1))).tolist() if len(error) else None,
            }
    return paired, summaries, sensitivity, provenance, kept_history


def count_visible_utterances(data):
    return len({(key[0], key[1], int(owner))
                for key, owners in zip(data.keys, data.owner, strict=True) for owner in owners})


def anchor_decomposition(data, predictions):
    rows = []
    for name, (now, future) in predictions.items():
        if now is None:
            continue
        for j, channel in enumerate(CHANNELS):
            ef = future[:, :, j] - data.future[:, :, j]
            er = now[:, j] - data.rec[:, j]
            interaction = -2*np.mean(ef*er[:, None])
            rows.append({"method":name, "channel":channel, "forecast_level_mse": float(np.mean(ef**2)),
                         "recognition_anchor_mse":float(np.mean(er**2)),
                         "minus_two_cross_moment":float(interaction),
                         "cutoff_displacement_mse":float(np.mean((ef-er[:, None])**2))})
    return rows


def plot_aggregate(path, paired):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "omg-protocol-controls-v1"})
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    t = np.arange(1, 11)/2
    for name, data in zip(("Native", "PCHIP"), paired["validation"], strict=True):
        delta = np.sqrt(np.mean((data.future-data.rec[:, None])**2, axis=0))
        for j, channel in enumerate(CHANNELS):
            axes[j].plot(t, delta[:, j], label=f"{name} target displacement")
            axes[j].set_title(channel.title())
            axes[j].set_xlabel("Seconds after cutoff")
            axes[j].set_ylabel("RMS VA displacement")
            axes[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date":None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def dynamics(n, p):
    def autocorr(y):
        a,b = y[:, :-1],y[:, 1:]
        return [float(np.corrcoef(a[:, :, j].ravel(), b[:, :, j].ravel())[0,1]) for j in range(2)]
    def describe(data):
        y = data.future
        velocity = np.diff(y, axis=1)*2
        acceleration = np.diff(velocity, axis=1)*2
        displacement = y-data.rec[:, None]
        return {
            "future_mean": y.mean((0, 1)).tolist(), "future_sd": y.std((0, 1)).tolist(),
            "lag1_pooled_autocorrelation": autocorr(y),
            "mean_abs_velocity_per_second": np.abs(velocity).mean((0, 1)).tolist(),
            "mean_abs_acceleration_per_second2": np.abs(acceleration).mean((0, 1)).tolist(),
            "absolute_cutoff_displacement_quantiles_by_horizon": np.quantile(
                np.abs(displacement), [.5,.9,.99], axis=0).tolist(),
            "windows_first_future_change_before_next_utterance": int((
                np.any(np.any(displacement != 0, axis=-1) &
                       np.logical_and.accumulate(data.owner[:, 10:] == data.owner[:, 9:10], axis=1), axis=1)).sum()),
        }
    diff = p.future-n.future
    grouped = np.array([np.abs(diff[n.source == s]).mean((0, 1)) for s in np.unique(n.source)])
    draws = np.random.default_rng(42).integers(0, len(grouped), (10000, len(grouped)))
    return {"native": describe(n), "pchip": describe(p), "target_mae": np.abs(diff).mean((0, 1)).tolist(),
            "target_rmse": np.sqrt((diff**2).mean((0, 1))).tolist(),
            "target_mae_by_horizon": np.abs(diff).mean(0).tolist(),
            "target_mae_source_macro": grouped.mean(0).tolist(),
            "paired_source_bootstrap_mae_95": np.quantile(grouped[draws].mean(1), [.025,.975], axis=0).tolist()}


def selected_probe(train, val, candidates):
    selected, pred = {}, []
    for task, y in (("recognition", train.rec), ("forecast", train.future)):
        result = min(candidates, key=lambda row: row[task])
        selected[task] = result
        name = result["design"]
        def x(d):
            return np.column_stack([d.features[m] for m in MODS]) if name == "all" else d.features[name]
        pred.append(ridge(x(train), y, x(val), train.source, alpha=result["alpha"]))
    return tuple(pred), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "window-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    paired, summary, sensitivity, provenance, _ = paired_data(args.dataset_root, args.window_dir)
    stats, pooled, horizons, strata, groups, shifts = {}, [], [], [], [], []
    cv, anchors = [], []
    for idx, label in enumerate(("N_native", "P_midpoint_pchip")):
        train, val = (paired[part][idx] for part in ("train", "validation"))
        pred = probes(train, val)
        candidates = tune(train)
        fitted, selection = selected_probe(train, val, candidates)
        pred["source_cv_ridge"] = fitted
        final, h, group, stratum = score(val, pred)
        for dest, rows in ((pooled, final), (horizons, h), (strata, stratum), (groups, group), (cv, candidates)):
            dest.extend({"protocol": label, **r} for r in rows)
        shifts.extend({"protocol": label, **r} for r in contrasts(
            group, [(name, "train_mean") for name in ("source_cv_ridge", "video", "video+audio+text")]))
        anchors.extend({"protocol":label, **row} for row in anchor_decomposition(val, pred))
        stats[label] = selection
    args.out.mkdir(parents=True, exist_ok=False)
    json_out(args.out/"target_comparison.json", {
        "coverage": summary, "sensitivity": sensitivity,
        "dynamics": {part: dynamics(*paired[part]) for part in paired},
    })
    json_out(args.out/"conventions_and_provenance.json", {**provenance, "selection": stats,
        "N": "native owner EWE", "P": "retrospective midpoint PCHIP; up to .5s contiguous pause; two anchors minimum",
        "extrapolation": "disabled", "heldout_development_not_used_for_selection": True,
        "source_sha256": {name: sha(Path(__file__).with_name(name)) for name in (
            "omg_target_protocols.py", "omg_expressive_information.py", "omg_expressive_grouped_pilot.py")},
        "reconstruction_sha256": sha(Path(reconstruct.__code__.co_filename)),
    })
    for name, rows in (("pooled", pooled), ("horizons", horizons), ("strata", strata),
                       ("source_groups", groups), ("train_source_cv", cv), ("anchor_error_decomposition", anchors)):
        csv_out(args.out/f"{name}.csv", rows)
    json_out(args.out/"source_uncertainty.json", shifts)
    plot_aggregate(args.out/"matched_target_displacement.svg", paired)


if __name__ == "__main__":
    main()
