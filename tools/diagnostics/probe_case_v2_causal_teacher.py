"""Diagnose held-person ridge extrapolation using fit-only feature limits."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, metric
from training.case_v2_causal_h0_h2 import affine_teacher, splits, waveform_features


def probe(prepared, destination):
    provenance = json.loads((prepared / "provenance.json").read_text())
    config = provenance["config"]
    waveforms = np.load(prepared / "waveforms.npy", mmap_mode="r", allow_pickle=False)
    with np.load(prepared / "supervision.npz", allow_pickle=False) as data:
        groups, current = data["groups"], data["now"]
        reference = data["teacher_current"]
    x = np.stack([waveform_features(wave[-10:], 10)[0] for wave in waveforms])
    partitions = splits(groups, config)
    fit = partitions["fit"]
    held = np.sort(np.concatenate([partitions["inner"], partitions["confirmation"]]))
    folds = np.array_split(config["fit"], 5)
    predictions = {"frozen_raw_waveform_teacher": reference}
    diagnostics = {}
    for mode, columns in (
        ("winsorized_waveform_teacher", np.arange(32)),
        ("winsorized_eda_teacher", np.arange(2, 32, 8)),
    ):
        features = x[:, columns]
        pred = np.zeros_like(reference)
        fraction = np.zeros(len(x))
        for excluded, scoring in [
            *[(group, fit[np.isin(groups[fit], group)]) for group in folds],
            ([], held),
        ]:
            training = fit[~np.isin(groups[fit], excluded)]
            if set(groups[training]) & set(groups[scoring]):
                raise ValueError("Non-disjoint teacher probe")
            lo, hi = np.quantile(features[training], (.01, .99), axis=0)
            bias, coefficients = affine_teacher(features[training].clip(lo, hi), current[training],
                                                groups[training], config["ridge_alpha"])
            pred[scoring] = features[scoring].clip(lo, hi) @ coefficients + bias
            fraction[scoring] = np.mean(
                (features[scoring] < lo) | (features[scoring] > hi), axis=1)
        predictions[mode] = pred
        diagnostics[mode] = {split: float(np.mean(fraction[ids])) for split, ids in partitions.items()}
    for mode, p in predictions.items():
        diagnostics.setdefault(mode, {})["metrics"] = {
            split: {name: metric(p[ids, i], current[ids, i])
                    for i, name in enumerate(("valence", "arousal"))}
            for split, ids in partitions.items()}
    json_out(destination, diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    probe(args.prepared, args.out)
