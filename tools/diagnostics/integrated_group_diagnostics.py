"""Read-only group bias, endpoint shift and selected-window dependence diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import torch

from training import case_guarded_waveform as guarded, convergence_pilot as pilot
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "config", "study", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pilot.DEVICE = torch.device("cpu")
    protocol = read_json(args.config)
    rows, hashes = guarded.gather(args.raw.resolve(strict=True), protocol["guard_ms"], protocol["windows_per_video"])
    provenance = read_json(args.study / "provenance.json")
    if hashes != provenance["sources_sha256"]:
        raise ValueError("Source identity changed")
    groups = np.array([row[0][0] for row in rows])
    keys = {i: row[0] for i, row in enumerate(rows)}
    frame_ends = np.stack([r[1][-120:, -1] for r in rows])
    labels = np.stack([r[2] for r in rows])
    forecasts = np.stack([r[3] for r in rows])
    partitions = {name: np.flatnonzero(np.isin(groups, ids)) for name, ids in protocol["groups"].items()}
    report = {}
    for name, ids in partitions.items():
        if pilot.identity(ids, keys, groups[ids]) != provenance["partitions"][name]:
            raise ValueError("Ordered window keys changed")
        subset = [rows[i] for i in ids]
        first, second = subset[::2], subset[1::2]
        gaps = []
        for left, right in zip(first, second, strict=True):
            if left[0][:2] != right[0][:2]:
                raise ValueError("Unexpected participant/video pairing")
            gaps.append((right[0][2] - left[0][2]) / 1000)
        x = frame_ends[ids]
        means = np.stack([x[groups[ids] == g].mean((0, 1)) for g in np.unique(groups[ids])])
        report[name] = {
            "histories_sharing_support_pairs": int(np.count_nonzero(np.array(gaps) < 60)),
            "target_intervals_overlapping_pairs": int(np.count_nonzero(np.array(gaps) < 10)),
            "same_participant_video_pairs": len(gaps), "cutoff_separation_seconds_range": [min(gaps), max(gaps)],
            "paired_recognition_target_pearson_descriptive": [
                float(np.corrcoef(y[::2], y[1::2])[0, 1]) for y in labels[ids].T],
            "recognition_target_mean": labels[ids].mean(0).tolist(),
            "recognition_target_sd": labels[ids].std(0).tolist(),
            "forecast_target_mean": forecasts[ids].mean((0, 1)).tolist(),
            "forecast_target_sd": forecasts[ids].std((0, 1)).tolist(),
            "calibrated_endpoint_participant_mean_min": means.min(0).tolist(),
            "calibrated_endpoint_participant_mean_max": means.max(0).tolist(),
        }
    view = guarded.View(rows, guarded.scaler(rows, partitions["fit"]), False)
    bias = {}
    for path in sorted(args.study.glob("*/selection.json")):
        checkpoint = path.parent / "best.pt"
        if sha(checkpoint) != read_json(path)["checkpoint_sha256"]:
            raise ValueError("Checkpoint bytes changed")
        seed = int(path.parent.name.rsplit("_", 1)[1])
        model, _, _ = guarded.build(seed, "case", "b2", None, pilot.DEVICE, None)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        bias[path.parent.name] = {}
        for name in ("inner", "confirmation"):
            ids = partitions[name]
            pred, truth = pilot.collect(view, ids, "case", model)
            group = groups[ids]
            bias[path.parent.name][name] = {
                task: [error[group == g].reshape(-1, 2).mean(0).tolist() for g in np.unique(group)]
                for task, error in zip(("recognition", "forecast"),
                                       (pred[0] - truth[0], pred[1] - truth[1]), strict=True)}
    json_out(args.out, {"partitions": report, "signed_group_prediction_bias_cpu_replay": bias})


if __name__ == "__main__":
    main()
