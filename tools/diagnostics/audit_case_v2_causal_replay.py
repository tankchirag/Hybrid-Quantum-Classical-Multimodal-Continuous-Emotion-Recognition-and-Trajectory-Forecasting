"""Check annotation-free replay on a fixed real confirmation window for each checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.diagnostics.omg_expressive_information import json_out, sha
from training import convergence_pilot as pilot
from training.case_v2_causal_h0_h2 import View, build, infer_calibrated_window, splits


def replay(prepared, runs):
    provenance = json.loads((prepared / "provenance.json").read_text())
    models = json.loads((prepared / "teacher_models.json").read_text())
    wave = np.load(prepared / "waveforms.npy", mmap_mode="r", allow_pickle=False)
    with np.load(prepared / "supervision.npz", allow_pickle=False) as reader:
        supervision = dict(reader)
    first = splits(supervision["groups"], provenance["config"])["confirmation"][0]
    all_scores = []
    torch.set_num_threads(1)
    for run in runs:
        record = json.loads((run / "run.json").read_text())
        if record["prepared_provenance_sha256"] != sha(prepared / "provenance.json"):
            raise ValueError(f"Provenance mismatch in {run}")
        for selection in sorted(run.glob("*/selection.json")):
            directory = selection.parent
            if not (directory / "held_results.json").exists():
                continue
            method, condition, seed = directory.name.split("_")
            path = directory / "best.pt"
            digest = sha(path)
            if digest != json.loads(selection.read_text())["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch for {directory}")
            model, _, _ = build(int(seed), "case", method, None, torch.device("cpu"), None)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            use_history = condition == "h2"
            view = View(wave, supervision, provenance["scale"], use_history)
            a = infer_calibrated_window(model, wave[first], provenance["scale"],
                                       models[-1] if use_history else None)
            with torch.inference_mode():
                b = pilot.predict(model, next(pilot.batches(view, [first], "case")))
            difference = [float(np.max(np.abs(replay_value - batch_value.numpy()[0])))
                          for replay_value, batch_value in zip(a, b, strict=True)]
            if max(difference) > 1e-6:
                raise ValueError(f"Replay differs from batch for {directory}: {difference}")
            all_scores.append({"method": method, "seed": int(seed), "condition": condition,
                               "teacher_variant": provenance.get("teacher_variant", "raw_waveform_ridge"),
                               "checkpoint_sha256": digest, "max_absolute_error": difference,
                               "test_window": "first confirmation row",
                               "replay_requires_annotations": False})
    return all_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    scores = replay(args.prepared, args.runs)
    json_out(args.out, scores)
    print(f"Annotation-free replay passed for {len(scores)} checkpoints")
