"""Replay the four exact OMG development checkpoints on CPU."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from datasets.adapters.omg_training_batch import omg_training_collate
from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from evaluation.evaluate_omg_checkpoints import MODELS, ns
from tools.diagnostics.omg_expressive_information import CHANNELS, metric, read_json, sha
from training.omg_optimizer_safety import initialize_model_parameters


def replay(window_dir, run_root, saved_reports, expected):
    torch.set_num_threads(1)
    ds = OMGNativeVAWindowDataset(window_dir, "validation", verify_hashes=True)
    keys = [(s, q, int(offset)) for _, offset, s, q in ds.items]
    counts = {}
    for (s, q, i), expected_key in zip(keys, expected.keys, strict=True):
        if (s, q) != expected_key[:2] or i != counts.get((s, q), 0):
            raise ValueError("Replay window keys differ from baseline array ordering")
        counts[s, q] = i+1
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=omg_training_collate)
    output, audit = {}, {}
    root = Path(__file__).resolve().parents[2]
    for name, constructor in MODELS.items():
        run = run_root / f"{name}_gpu_dev_v1"
        summary = read_json(run / "summary.json")
        original = read_json(saved_reports / f"{name}_validation.json")
        config_file = root / "configs" / f"omg_{name}_gpu_dev_v1.yaml"
        cfg = yaml.safe_load(config_file.read_text())
        config_sha = sha(config_file)
        if (summary["config_sha256"] != config_sha or original["config_sha256"] != config_sha
                or original["windows_evaluated"] != len(ds) or original["partition"] != "validation"
                or original["held_out_test_access"] or cfg["dataset"]["test_split"] is not None
                or cfg["history"]["enabled"] or cfg["history_encoder"]["enabled"]
                or cfg["omg_development"]["K_input"] != 0
                or cfg["model"]["feature_input_mode"] != "pretrained_cached"):
            raise ValueError(f"{name}: checkpoint/configuration outside authorized development protocol")
        path = run / "best.pt"
        if path.resolve() != Path(original["checkpoint"]).resolve():
            raise ValueError(f"{name}: unexpected checkpoint location")
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if (checkpoint["config_sha256"] != config_sha
                or Path(checkpoint["window_dir"]).resolve() != window_dir.resolve()
                or checkpoint["epoch"] != original["checkpoint_epoch"]
                or checkpoint["epoch"] != summary["best_epoch"]):
            raise ValueError(f"{name}: checkpoint contents mismatch")
        net = constructor(ns(cfg)).eval()
        initialize_model_parameters(net, next(iter(loader)))
        net.load_state_dict(checkpoint["model"], strict=True)
        net.eval()
        rec, fut = [], []
        offset = 0
        with torch.inference_mode():
            for batch in loader:
                batch_keys = [(m["source_id"], m["sequence_id"], m["start_index"], m["cutoff_time"])
                              for m in batch["metadata"]]
                if batch_keys != expected.keys[offset:offset+len(batch_keys)]:
                    raise ValueError("Replay batch keys or cutoff timestamps do not match")
                result = net({k: batch[k] for k in ("modalities", "modality_masks")})
                r, f = [np.stack([result[t]["continuous"][c].numpy() for c in CHANNELS], axis=-1)
                        for t in ("recognition", "forecasting")]
                for task, y in (("recognition", expected.rec), ("forecast", expected.future)):
                    batch_y = np.stack([batch[f"{task}_targets"]["continuous"][c].numpy() for c in CHANNELS], -1)
                    np.testing.assert_array_equal(batch_y, y[offset:offset+len(r)])
                offset += len(r)
                rec.append(r)
                fut.append(f)
        rec, fut = np.concatenate(rec), np.concatenate(fut)
        errors = []
        for j, channel in enumerate(CHANNELS):
            for task, prediction, target in (("recognition", rec[:, j], expected.rec[:, j]),
                                             ("forecasting", fut[:, :, j], expected.future[:, :, j])):
                mse = metric(prediction, target)["mse"]
                saved = original["metrics"][task][channel]["mse"]
                errors.append(abs(saved-mse))
        if max(errors) > 2e-5:
            raise ValueError(f"{name}: replay differs materially from frozen evaluation: {max(errors)}")
        output[name] = rec, fut
        audit[name] = {"checkpoint_sha256": sha(path), "config_sha256": config_sha,
                       "epoch": int(checkpoint["epoch"]), "training_revision": summary["git_commit"],
                       "historical_evaluator_revision": original["git_commit"],
                       "historical_evaluation_sha256": sha(saved_reports / f"{name}_validation.json"),
                       "max_absolute_mse_difference_vs_saved": max(errors), "device": "cpu",
                       "validation_windows": len(ds), "weights_only": True}
        print(name, audit[name]["max_absolute_mse_difference_vs_saved"], flush=True)
    return output, audit
