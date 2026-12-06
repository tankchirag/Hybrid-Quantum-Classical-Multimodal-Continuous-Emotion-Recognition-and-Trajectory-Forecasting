"""Verify the frozen development cache and compare history-only OMG probes."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from datasets.preprocessing.omg.offline_feature_cache import load_sequences
from evaluation.case_trajectory_metrics import regression
from tools.audit.audit_omg_va_target_provenance import assigned_utterance_targets, load_va_labels

MODS = ("video", "audio", "text")
CHANNELS = ("valence", "arousal")
SPLITS = {"train", "validation"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def csv_out(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_out(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def safe_path(root, relative):
    file = (root / relative).resolve(strict=True)
    if not file.is_relative_to(root.resolve()) or not file.is_file():
        raise ValueError("Artifact path outside verified development root")
    return file


def verify_partitions(rows):
    source_split = {}
    seen = set()
    for row in rows:
        partition, source, sequence = (row[k] for k in ("partition", "source_id", "sequence_id"))
        if partition not in SPLITS or not source or not sequence or (source, sequence) in seen:
            raise ValueError("Nondevelopment, invalid or duplicate sequence")
        if source_split.setdefault(source, partition) != partition:
            raise ValueError("Source overlap")
        seen.add((source, sequence))
    if set(source_split.values()) != SPLITS:
        raise ValueError("Expected both development partitions")


def utterance_owners(t, utterances):
    """Match the native target builder's (start, end] token-end convention."""
    start = np.array([u["start"] for u in utterances])
    end = np.array([u["end"] for u in utterances])
    own = (start < t[..., None]-1e-9) & (t[..., None] <= end+1e-9)
    if not np.all(own.sum(axis=-1) == 1):
        raise ValueError("Missing or ambiguous utterance ownership")
    return own.argmax(axis=-1)


def feature_blocks(x, mask):
    """Only observed history vectors contribute; separate temporal contrast and missingness."""
    if x.ndim != 3 or x.shape[:2] != mask.shape or x.shape[1] != 10 or mask.dtype != np.bool_:
        raise ValueError("Unexpected history feature or mask shape")
    if not np.isfinite(x).all() or np.any(x[~mask] != 0) or np.any(mask.sum(1) < 5):
        raise ValueError("Invalid features at missing steps or insufficient history")
    def mean(part):
        valid = mask[:, part]
        return x[:, part].sum(1) / np.maximum(valid.sum(1, keepdims=True), 1)
    first, last = mean(slice(0, 5)), mean(slice(5, 10))
    return mean(slice(None)), last-first


@dataclass
class Split:
    keys: list
    source: np.ndarray
    rec: np.ndarray
    future: np.ndarray
    owner: np.ndarray
    features: dict
    trend: dict
    masks: np.ndarray

    @property
    def transition(self):
        return np.any(self.owner[:, 10:] != self.owner[:, 9:10], axis=1)


def load_data(root, window_dir, *, observe=None):
    summary = read_json(window_dir / "summary.json")
    config = read_json(window_dir / "effective_config.json")
    effective = config["effective_configuration"]
    if (effective["source_split_policy"] != "candidate_source_disjoint_development_only"
            or effective.get("input_policy") != "history_features_and_masks_only_no_VA_history_no_future_features"
            or summary["target_policy"] != "retrospective_utterance_span_assignment_no_PCHIP"
            or effective["windows"] != {"H": 10, "T": 10, "K_input": 0, "sampling_hz": 2.0,
                                        "stride_steps": 1, "min_valid_history_steps_per_modality": 5}):
        raise ValueError("Unexpected effective development configuration")
    manifest = window_dir / "window_manifest.csv"
    manifest_hash = sha(manifest)
    if manifest_hash != summary["window_manifest_sha256"] or config["configuration_sha256"] != summary["configuration_sha256"]:
        raise ValueError("Invalid frozen window provenance")
    rows = read_rows(manifest)
    verify_partitions(rows)
    inputs = {k: safe_path(root, p) for k, p in effective["inputs"].items()}
    digest_keys = {"enriched_csv": "enriched", "eligibility_csv": "eligibility",
                   "cache_manifest": "cache_manifest", "source_split_candidate": "source_split_candidate"}
    actual = {digest_keys[k]: sha(p) for k, p in inputs.items()}
    if actual != summary["input_sha256"]:
        raise ValueError("Input manifest or metadata changed")
    caches = read_rows(inputs["cache_manifest"])
    verify_partitions(caches)
    cache_map = {(r["source_id"], r["sequence_id"]): r for r in caches}
    if set(cache_map) != {(r["source_id"], r["sequence_id"]) for r in rows}:
        raise ValueError("Cache/window sequence identity mismatch")
    # These are the builder's exact hashed development metadata inputs.
    sequences = load_sequences(inputs["enriched_csv"], inputs["eligibility_csv"])
    labels = load_va_labels(inputs["enriched_csv"], required_ids={
        u["sample_id"] for key, us in sequences.items() if key[0] == "train" for u in us})
    accum = {part: [] for part in SPLITS}
    for row in rows:
        pair = row["source_id"], row["sequence_id"]
        cache = cache_map[pair]
        if cache["partition"] != row["partition"] or cache["cache_sha256"] != row["source_cache_sha256"]:
            raise ValueError("Feature-cache provenance mismatch")
        cache_file = safe_path(inputs["cache_manifest"].parent, cache["cache_path"])
        if sha(cache_file) != cache["cache_sha256"]:
            raise ValueError("Feature cache digest mismatch")
        path = safe_path(window_dir, row["npz_path"])
        if sha(path) != row["npz_sha256"]:
            raise ValueError("Window digest mismatch")
        n = int(row["window_count"])
        with np.load(path, allow_pickle=False) as d:
            starts = d["start_indices"]
            if starts.shape != (n,) or starts.dtype.kind not in "iu" or np.any(starts < 0) or np.any(np.diff(starts) <= 0):
                raise ValueError("Invalid window keys")
            if not n:
                continue
            t = np.concatenate([d["history_timestamps"], d["future_timestamps"]], 1)
            if (t.shape != (n, 20) or not np.allclose(np.diff(t, axis=1), .5, rtol=0, atol=1e-4)
                    or not np.array_equal(d["cutoff_times"], t[:, 9])):
                raise ValueError("Invalid prediction cutoff")
            source_utterances = {u["sample_id"]: u for u in sequences[("train", *pair)]}
            utterances = [source_utterances[key] for key in cache["utterance_sample_ids"].split(";")]
            owner = utterance_owners(t, utterances)
            grid, inverse = np.unique(t, return_inverse=True)
            expected, valid, ambiguous = assigned_utterance_targets(grid, utterances, labels)
            targets = np.concatenate([d["recognition_targets"], d["forecast_targets"]], 1)
            if (not valid.all() or ambiguous.any() or not np.array_equal(
                    targets, expected[inverse.reshape(t.shape)].reshape(n, 20, 2).astype(targets.dtype))):
                raise ValueError("Retrospective targets differ from source utterance labels")
            with np.load(cache_file, allow_pickle=False) as frozen:
                idx = starts[:, None] + np.arange(20)
                cache_ticks = frozen["times"]
                if idx.max() >= len(cache_ticks) or not np.array_equal(t, cache_ticks[idx]):
                    raise ValueError("Window timestamps do not match cache indices")
                for m in MODS:
                    history_idx = idx[:, :10]
                    if (not np.array_equal(d[f"{m}_history"], frozen[f"{m}_features"][history_idx])
                            or not np.array_equal(d[f"{m}_mask"], frozen[f"{m}_mask"][history_idx])):
                        raise ValueError("Historical window features or masks differ from frozen cache")
            if observe is not None:
                observe(row["partition"], pair, t, utterances, labels, d)
            blocks = {m: feature_blocks(d[f"{m}_history"], d[f"{m}_mask"]) for m in MODS}
            masks = np.stack([d[f"{m}_mask"] for m in MODS], 1)
            keys = [(*pair, int(i), float(c)) for i, c in zip(starts, t[:, 9])]
            accum[row["partition"]].append((keys, np.repeat(pair[0], n), targets, owner, blocks, masks))

    data = {}
    for part, pieces in accum.items():
        keys, sources, targets, owners, features, masks = zip(*pieces)
        y = np.concatenate(targets)
        if len(y) != summary["per_partition"][part]["windows"]:
            raise ValueError("Development coverage differs from frozen summary")
        data[part] = Split(
            sum(keys, []), np.concatenate(sources), y[:, 9], y[:, 10:],
            np.concatenate(owners), {m: np.concatenate([x[m][0] for x in features]) for m in MODS},
            {m: np.concatenate([x[m][1] for x in features]) for m in MODS}, np.concatenate(masks))
    return data, {"input_sha256": actual, "window_manifest_sha256": manifest_hash,
                  "window_configuration_sha256": config["configuration_sha256"],
                  "window_and_feature_shards_digest_verified": len(rows),
                  "effective_window_parameters": effective["windows"],
                  "input_policy": effective["input_policy"], "target_policy": summary["target_policy"]}


def ridge(x, y, z, groups, alpha=100.0, balanced=True):
    """Train-exclusive weighted centering/scaling and a ridge intercept."""
    _, inverse, count = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1/count[inverse] if balanced else np.ones(len(x))
    w = w / w.mean()
    center = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x-center)**2, axis=0, weights=w))
    sd = np.where(sd > 1e-10, sd, 1)
    x = (x-center)/sd
    y2 = y.reshape(len(x), -1)
    bias = np.average(y2, axis=0, weights=w)
    xw = x*np.sqrt(w[:, None])
    yw = (y2-bias)*np.sqrt(w[:, None])
    if x.shape[1] > len(x):
        coef = xw.T @ np.linalg.solve(xw@xw.T + alpha*np.eye(len(x)), yw)
    else:
        coef = np.linalg.solve(xw.T@xw + alpha*np.eye(x.shape[1]), xw.T @ yw)
    return (((z-center)/sd) @ coef + bias).reshape(len(z), *y.shape[1:])


def hold(rec):
    return np.repeat(rec[:, None], 10, axis=1)


def probes(train, val):
    if set(train.source) & set(val.source):
        raise ValueError("Development sources overlap")
    rec_mean = np.broadcast_to(train.rec.mean(0), val.rec.shape)
    out = {
        "train_mean": (rec_mean, np.broadcast_to(train.future.mean((0, 1)), val.future.shape)),
        "train_horizon_mean": (rec_mean, np.broadcast_to(train.future.mean(0), val.future.shape)),
        "oracle_current_va_hold": (None, hold(val.rec)),
    }
    combined = [p for n in range(1, 4) for p in combinations(MODS, n)]
    designs = [("+".join(m), m, False) for m in combined] + [
        ("video+audio+text+trend", MODS, True)]
    for name, mods, trend in designs:
        def make(data):
            blocks = [data.features[m] for m in mods]
            return np.column_stack(blocks + ([data.trend[m] for m in mods] if trend else []))
        x, z = make(train), make(val)
        rec = ridge(x, train.rec, z, train.source)
        future = ridge(x, train.future, z, train.source)
        out[name] = rec, future
        if trend:
            out["temporal_ridge_recognition_hold"] = rec, hold(rec)
            delta = ridge(x, train.future - train.rec[:, None], z, train.source, alpha=300)
            out["temporal_ridge_change"] = rec, rec[:, None]+delta
    x, z = train.masks.reshape(len(train.rec), -1), val.masks.reshape(len(val.rec), -1)
    out["mask_only"] = (ridge(x, train.rec, z, train.source), ridge(x, train.future, z, train.source))
    return out


def transition_summary(data):
    pair_changes = np.any(np.diff(data.future, axis=1) != 0, axis=-1)
    owner_changes = data.owner[:, 10:] != data.owner[:, 9:10]
    return {
        "windows": len(data.keys), "sources": len(set(data.source)),
        "constant_future_va": int((~pair_changes.any(axis=1)).sum()),
        "single_utterance_history_and_future": int((data.owner == data.owner[:, :1]).all(1).sum()),
        "single_utterance_cutoff_and_future": int((~data.transition).sum()),
        "single_utterance_future_only": int((data.owner[:, 10:] == data.owner[:, 10:11]).all(1).sum()),
        "constant_va_despite_boundary_after_cutoff": int((~pair_changes.any(axis=1) & data.transition).sum()),
        "adjacent_future_va_abs_mean": np.abs(np.diff(data.future, axis=1)).mean((0, 1)).tolist(),
        "valid_history_fraction_video_audio_text": data.masks.mean((0, 2)).tolist(),
        "by_horizon": [
            {"step": j+1, "seconds": (j+1)/2, "different_utterance_from_cutoff": int(owner_changes[:, j].sum()),
             "different_va_from_cutoff": int((data.future[:, j] != data.rec).any(1).sum()),
             "mean_abs_cutoff_displacement_va": np.abs(data.future[:, j]-data.rec).mean(0).tolist(),
             "rms_cutoff_displacement_va": np.sqrt(((data.future[:, j]-data.rec)**2).mean(0)).tolist()}
            for j in range(10)],
    }



def metric(p, y):
    result = regression(p, y)
    ps, ys = result["prediction_std"], result["target_std"]
    result["variance_ratio"] = (ps/ys)**2 if ys > 1e-12 else None
    result["mean_bias_squared"] = float((p.mean()-y.mean())**2)
    result["sd_gap_squared"] = (ps-ys)**2
    result["association_error"] = float(max(0, result["mse"]-result["mean_bias_squared"]-result["sd_gap_squared"]))
    return result


def score(data, predictions):
    pooled, horizons, source_rows, strata = [], [], [], []
    sources = sorted(set(data.source))
    aliases = {source: f"V{idx:02d}" for idx, source in enumerate(sources, 1)}
    bins = {"boundary": data.transition, "no_boundary": ~data.transition}
    for i, mod in enumerate(MODS):
        full = data.masks[:, i].all(1)
        bins[f"{mod}_full"] = full
        bins[f"{mod}_partial"] = ~full
    for name, (rec, fut) in predictions.items():
        if fut.shape != data.future.shape or (rec is not None and rec.shape != data.rec.shape):
            raise ValueError("Prediction arrays do not match frozen keys")
        for j, channel in enumerate(CHANNELS):
            p, y = fut[:, :, j], data.future[:, :, j]
            analyses = [
                ("forecast", p, y),
                ("adjacent_change", np.diff(p, axis=1), np.diff(y, axis=1)),
                ("first_future_displacement", p[:, 1:]-p[:, :1], y[:, 1:]-y[:, :1]),
            ]
            if rec is not None:
                analyses.extend([("recognition", rec[:, j], data.rec[:, j]),
                                 ("current_displacement", p-rec[:, None, j], y-data.rec[:, None, j])])
            for task, pred, target in analyses:
                key = {"method": name, "channel": channel, "task": task}
                change = "displacement" in task or task == "adjacent_change"
                def local(predicted, true):
                    stats = metric(predicted, true)
                    if change:
                        zero = float(np.mean(true**2))
                        stats["zero_mse"] = zero
                        stats["skill_vs_zero"] = 1-stats["mse"]/zero if zero > 1e-15 else None
                    return stats
                stat = local(pred, target)
                if task == "forecast" and rec is not None:
                    stat["mse_minus_recognition_hold"] = stat["mse"]-float(np.mean((rec[:, None, j]-target)**2))
                group_scores = [{**key, "source_group": aliases[s], "windows": int((data.source == s).sum()),
                                 **local(pred[data.source == s], target[data.source == s])} for s in sources]
                source_rows.extend(group_scores)
                for field in ("mse", "rmse", "ccc", "pcc"):
                    defined = [row[field] for row in group_scores if row[field] is not None]
                    stat[f"source_macro_{field}"] = float(np.mean(defined)) if defined else None
                    stat[f"source_macro_{field}_defined"] = len(defined)
                pooled.append({**key, **stat, "worst_source_mse": max(r["mse"] for r in group_scores)})
                for stratum, mask in bins.items():
                    if mask.any():
                        strata.append({**key, "stratum": stratum, "windows": int(mask.sum()),
                                       "sources": len(set(data.source[mask])), **local(pred[mask], target[mask])})
                if task != "recognition":
                    first = 2 if task in ("adjacent_change", "first_future_displacement") else 1
                    for k in range(pred.shape[1]):
                        horizons.append({**key, "step": k+first, "seconds": (k+first)/2, **local(pred[:, k], target[:, k])})
    return pooled, horizons, source_rows, strata


def contrasts(groups, comparisons):
    result = []
    rng = np.random.default_rng(42)
    for a, b in comparisons:
        for channel in CHANNELS:
            for task in ("recognition", "forecast", "current_displacement"):
                def values(name):
                    return {x["source_group"]: x["mse"] for x in groups
                            if (x["method"], x["channel"], x["task"]) == (name, channel, task)}
                left, right = values(a), values(b)
                if not left or left.keys() != right.keys():
                    raise ValueError("Cannot pair source groups")
                d = np.array([left[s]-right[s] for s in sorted(left)])
                draws = rng.choice(d, (10000, len(d)), replace=True).mean(1)
                result.append({"candidate": a, "reference": b, "task": task, "channel": channel,
                               "sources": len(d), "improved_sources": int((d<0).sum()),
                               "macro_mse_difference": float(d.mean()),
                               "descriptive_source_bootstrap_95": np.quantile(draws, [.025, .975]).tolist()})
    return result


def transition_probe(train, val):
    x, z = (np.column_stack([d.features[m] for m in MODS] + [d.trend[m] for m in MODS])
            for d in (train, val))
    p = np.clip(ridge(x, train.transition.astype(float), z, train.source, alpha=300), 0, 1)
    target = val.transition.astype(float)
    ref = float(train.transition.mean())
    brier = (p-target)**2
    ref_error = (ref-target)**2
    return {"target": "any different utterance owner after cutoff within 5 seconds",
            "method": "clipped source-balanced ridge; history means and half-window contrasts",
            "train_rate": ref, "validation_rate": float(target.mean()), "brier": float(brier.mean()),
            "training_rate_brier": float(ref_error.mean()),
            "source_macro_brier": float(np.mean([brier[val.source == s].mean() for s in set(val.source)])),
            "training_rate_source_macro_brier": float(np.mean([ref_error[val.source == s].mean() for s in set(val.source)]))}


def plot(out, summary, horizons):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "omg-expressive-information-v1"})
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    h = summary["validation"]["by_horizon"]
    for field, label in (("different_utterance_from_cutoff", "Different utterance"),
                         ("different_va_from_cutoff", "Different VA label")):
        axes[0].plot([r["seconds"] for r in h], [r[field]/summary["validation"]["windows"] for r in h], label=label)
    axes[0].set_ylabel("Fraction of validation windows")
    axes[0].legend(fontsize=8)
    for ax, channel in zip(axes[1:], CHANNELS):
        for method in ("train_mean", "video", "audio", "text", "video+audio+text", "b2", "qsal"):
            rows = [r for r in horizons if (r["method"], r["channel"], r["task"]) == (method, channel, "forecast")]
            if rows:
                ax.plot([r["seconds"] for r in rows], [r["mse"] for r in rows], label=method)
        ax.set_title(channel.title())
        ax.set_ylabel("Forecast level MSE")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("Seconds after cutoff")
    fig.tight_layout()
    path = out / "transition_and_level_horizons.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    data, provenance = load_data(args.dataset_root, args.window_dir)
    train, val = data["train"], data["validation"]
    predictions = probes(train, val)
    replay_provenance = {}
    if args.runs or args.saved_reports:
        if not (args.runs and args.saved_reports):
            raise ValueError("Supply both checkpoint and original report roots")
        from tools.diagnostics.omg_expressive_replay import replay
        recovered, replay_provenance = replay(args.window_dir, args.runs, args.saved_reports, val)
        predictions.update(recovered)
    summary = {k: transition_summary(v) for k, v in data.items()}
    rows, horizons, groups, strata = score(val, predictions)
    pairs = [("video+audio+text", m) for m in MODS] + [
        ("video+audio+text", "train_mean"), ("temporal_ridge_change", "temporal_ridge_recognition_hold")]
    pairs += [(m, "train_mean") for m in replay_provenance if m in predictions]
    args.out.mkdir(parents=True, exist_ok=False)
    json_out(args.out / "provenance.json", {**provenance, "replay": replay_provenance,
              "base_revision": "a3a696e17ccb831706b4e245acee4caf72c3f0d6",
              "diagnostic_source_sha256": {name: sha(Path(__file__).with_name(name))
                   for name in ("omg_expressive_information.py", "omg_expressive_replay.py",
                                "omg_expressive_grouped_pilot.py")},
              "ridge_penalty": 100, "change_ridge_penalty": 300, "ridge_weighting": "equal source mass"})
    json_out(args.out / "target_and_transition_summary.json", summary)
    json_out(args.out / "transition_probe.json", transition_probe(train, val))
    json_out(args.out / "paired_source_uncertainty.json", contrasts(groups, pairs))
    csv_out(args.out / "pooled_and_macro.csv", rows)
    csv_out(args.out / "horizon_metrics.csv", horizons)
    csv_out(args.out / "source_group_metrics.csv", groups)
    csv_out(args.out / "transition_and_availability_strata.csv", strata)
    plot(args.out, summary, horizons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "window-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--saved-reports", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
