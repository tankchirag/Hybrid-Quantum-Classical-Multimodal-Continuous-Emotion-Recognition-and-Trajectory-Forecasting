"""Read-only CASE B2 fixed no-history checkpoint diagnostics.

Run from repository root (ideally a SLURM GPU allocation):
 python tools/diagnostics/evaluate_case_b2_fixed.py --max-batches 2
 python tools/diagnostics/evaluate_case_b2_fixed.py --max-batches 0 --output runs/case_b2_fixed_smoke/20261122_211522/diagnostics_global.json

IMPORTANT: This model was trained with current-time VA recognition targets
and with the ground-truth VA history module disabled. Persistence uses ground
truth historical VA and is shown as a strong reference only, not an input-
matched baseline. Run-level global metrics are descriptive because windows
overlap heavily. Nothing in the repository is changed by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.wrappers.case_training_dataset import CaseTrainingDataset
from datasets.loaders.collate import collate
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.base_training_script import to_namespace
from training.losses import UnifiedMultiTaskLoss

LABELS = ("valence", "arousal")


def move(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move(v, device) for v in obj)
    return obj


def vector(x):
    return np.asarray(x, dtype=np.float64).reshape(-1)


def statistics(y, p):
    y, p = vector(y), vector(p)
    if y.shape != p.shape:
        raise ValueError(f"Metric shape mismatch: truth {y.shape}, prediction {p.shape}")
    if len(y) == 0:
        raise ValueError("Empty metric array")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Non-finite targets/predictions")
    ey, ep = y.mean(), p.mean()
    vy, vp = np.mean((y-ey)**2), np.mean((p-ep)**2)
    cov = np.mean((y-ey)*(p-ep))
    ccc = 2*cov/(vy + vp + (ey-ep)**2 + 1e-8)
    pcc = cov/np.sqrt(vy*vp) if vy > 1e-12 and vp > 1e-12 else None
    return {"n": int(len(y)), "ccc": float(ccc), "pcc": (float(pcc) if pcc is not None else None),
            "rmse": float(np.sqrt(np.mean((y-p)**2))),
            "mae": float(np.mean(np.abs(y-p))),
            "target_std": float(np.std(y)), "prediction_std": float(np.std(p))}


def exact(pred, target, name):
    if pred.shape != target.shape:
        raise ValueError(f"{name} shapes mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/case_b2_fixed_smoke/20261122_211522")
    parser.add_argument("--max-batches", type=int, default=2,
                        help="2: smoke test (default); 0: entire validation split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional path for new diagnostic JSON; never overwrites existing file")
    args = parser.parse_args()
    if args.max_batches < 0:
        parser.error("--max-batches must be nonnegative")
    run = ROOT / args.run
    cfg_dict = json.loads((run / "config_used.json").read_text())
    cfg = to_namespace(cfg_dict)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use a GPU node or --device cpu")

    ds = CaseTrainingDataset(dataset_root=cfg.dataset.root_dir, split="val")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    layer_ids = sorted({int(k.split(".")[3]) for k in state
                        if k.startswith("temporal_model.decoder.layers.")
                        and k.split(".")[3].isdigit()})
    if layer_ids != list(range(len(layer_ids))) or not layer_ids:
        raise ValueError(f"Unexpected decoder checkpoint layers: {layer_ids}")
    model = FixedNoHistoryB2(cfg)
    if len(model.temporal_model.decoder.layers) < len(layer_ids):
        raise ValueError("Checkpoint decoder is deeper than configured model")
    model.temporal_model.decoder.layers = torch.nn.ModuleList(
        list(model.temporal_model.decoder.layers)[:len(layer_ids)])
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f"Loaded {len(layer_ids)} decoder layers from checkpoint", flush=True)
    model.eval()
    loss_cfg = cfg_dict.get("loss", {})
    criterion = UnifiedMultiTaskLoss(
        alpha=float(loss_cfg.get("alpha", 0.2)),
        recognition_weight=float(loss_cfg.get("recognition_weight", 1.0)),
        forecast_weight=float(loss_cfg.get("forecast_weight", 1.0)),
    )

    records = {task: {name: {"pred": [], "target": []} for name in LABELS}
               for task in ("recognition_current", "forecasting", "oracle_persistence_reference")}
    # Input-matched current-state-hold reference and trajectory-change diagnostics.
    hold_records = {name: {"pred": [], "target": []} for name in LABELS}
    change_records = {name: {"pred": [], "target": []} for name in LABELS}
    step_records = {name: {"pred": [], "target": []} for name in LABELS}
    losses = []
    horizon_diversity = {name: {"abs_diff_sum": 0.0, "diff_count": 0,
                                "max_abs_diff": 0.0} for name in LABELS}
    batches = 0
    with torch.inference_mode():
        for batch in loader:
            if args.max_batches and batches >= args.max_batches:
                break
            batch = move(batch, device)
            # Current-time recognition is at the final observed timestamp.
            # Unlike historical B2, this no-history model cannot see VA labels.
            target = batch["forecast_targets"]["continuous"]
            original_rec_targets = batch["recognition_targets"]
            orig_rec = original_rec_targets["continuous"]
            out = model(batch)
            loss = criterion(outputs=out, recognition_targets=original_rec_targets,
                             forecast_targets=batch["forecast_targets"])
            losses.append(float(loss["total_loss"].item()))
            for name in LABELS:
                rp = out["recognition"]["continuous"][name]
                ry = orig_rec[name]
                fp = out["forecasting"]["continuous"][name]
                fy = target[name]
                rp = exact(rp, ry, f"recognition/{name}")
                fp = exact(fp, fy, f"forecasting/{name}")
                # Sensor-only, input-matched baseline: hold the model's own current recognition.
                hold = rp.unsqueeze(1).expand_as(fy)
                hold_records[name]["pred"].append(hold.detach().cpu().numpy())
                hold_records[name]["target"].append(fy.detach().cpu().numpy())
                # Future path shape relative to first predicted/true future point.
                change_records[name]["pred"].append((fp - fp[:, :1]).detach().cpu().numpy())
                change_records[name]["target"].append((fy - fy[:, :1]).detach().cpu().numpy())
                # Immediate step changes, sensitive to trajectory flatlining.
                step_records[name]["pred"].append((fp[:, 1:] - fp[:, :-1]).detach().cpu().numpy())
                step_records[name]["target"].append((fy[:, 1:] - fy[:, :-1]).detach().cpu().numpy())
                adjacent = (fp[:, 1:] - fp[:, :-1]).abs().detach().cpu()
                horizon_diversity[name]["abs_diff_sum"] += adjacent.sum().item()
                horizon_diversity[name]["diff_count"] += adjacent.numel()
                horizon_diversity[name]["max_abs_diff"] = max(
                    horizon_diversity[name]["max_abs_diff"], adjacent.max().item()
                )
                # Last observed VA is allowed as an autoregressive baseline
                # for *forecasting* but not for recognition at the endpoint.
                hist = batch["continuous_labels"][name]
                last = hist[:, -1].unsqueeze(1)
                persistence = last.expand_as(fy)
                for key, pred, truth in (
                    ("recognition_current", rp, ry),
                    ("forecasting", fp, fy),
                    ("oracle_persistence_reference", persistence, fy),
                ):
                    records[key][name]["pred"].append(pred.detach().cpu().numpy())
                    records[key][name]["target"].append(truth.detach().cpu().numpy())
            batches += 1
            print(f"Processed validation batch {batches}", flush=True) if batches <= 2 or batches % 100 == 0 else None
    if not batches:
        raise RuntimeError("No validation batches processed")

    result = {
        "checkpoint": str(run / "best.pt"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "recognition_definition": "last observed time t",
        "history_condition": "no ground-truth VA history input",
        "persistence_caveat": "Oracle history-label reference: not a fair input-matched baseline for physiology-only model",
        "validation_batches": batches,
        "partial_validation": bool(args.max_batches),
        "mean_batch_loss_original_definition": float(np.mean(losses)),
        "undefined_pcc_note": "Pearson correlation is null when a target or prediction has zero/negligible variance (e.g. first horizon of change-relative-to-H1).",
        "metrics": {},
        "within_sample_horizon_diversity": {
            name: {
                "mean_abs_adjacent_difference": v["abs_diff_sum"] / max(1, v["diff_count"]),
                "max_abs_adjacent_difference": v["max_abs_diff"],
            } for name, v in horizon_diversity.items()
        },
    }
    for task, names in records.items():
        result["metrics"][task] = {}
        for name, v in names.items():
            y = np.concatenate(v["target"], axis=0)
            p = np.concatenate(v["pred"], axis=0)
            entry = statistics(y, p)
            if y.ndim == 2:
                entry["per_horizon"] = [statistics(y[:, k], p[:, k]) for k in range(y.shape[1])]
            result["metrics"][task][name] = entry
    result["sensor_only_recognition_hold"] = {}
    result["trajectory_change_relative_to_h1"] = {}
    result["adjacent_step_change"] = {}
    for name in LABELS:
        def record_metrics(record):
            y = np.concatenate(record["target"], axis=0)
            p = np.concatenate(record["pred"], axis=0)
            out = statistics(y, p)
            out["per_horizon"] = [statistics(y[:, h], p[:, h]) for h in range(y.shape[1])]
            return out
        result["sensor_only_recognition_hold"][name] = record_metrics(hold_records[name])
        result["trajectory_change_relative_to_h1"][name] = record_metrics(change_records[name])
        result["adjacent_step_change"][name] = record_metrics(step_records[name])
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output:
        path = args.output if args.output.is_absolute() else ROOT / args.output
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite diagnostic output: {path}")
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Saved NEW diagnostic report: {path}")

if __name__ == "__main__":
    main()
