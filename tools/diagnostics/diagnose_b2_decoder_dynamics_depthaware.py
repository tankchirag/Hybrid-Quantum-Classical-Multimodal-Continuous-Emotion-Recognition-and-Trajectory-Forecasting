"""Read-only B2 decoder activation and gradient probe (one validation batch).

Place at tools/diagnostics/diagnose_b2_decoder_dynamics.py. Run from
repository root with PYTHONPATH set to that root, on a SLURM GPU compute node.
No optimizer step, no checkpoint modification, no test-set access.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from datasets.wrappers.case_training_dataset import CaseTrainingDataset
from datasets.loaders.collate import collate
from training.train_case_b2_fixed_no_history import FixedNoHistoryB2
from training.base_training_script import to_namespace


def move(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(move(v, device) for v in obj)
    return obj


def measure(x):
    """Quantify within-sample differences along the 20-step time axis."""
    x = x.detach().float()
    if x.ndim < 2 or x.shape[1] < 2:
        raise ValueError(f"Expected (batch, horizon, features...), got {tuple(x.shape)}")
    d = x[:, 1:] - x[:, :-1]
    d0 = x - x[:, :1]
    return {
        "shape": list(x.shape),
        "adjacent_rms": math.sqrt(torch.mean(d.square()).item()),
        "adjacent_max_abs": torch.max(torch.abs(d)).item(),
        "relative_first_rms": math.sqrt(torch.mean(d0.square()).item()),
        "value_rms": math.sqrt(torch.mean(x.square()).item()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.batch_size < 2:
        p.error("--batch-size must be at least 2")
    run = ROOT / args.run
    config = to_namespace(json.loads((run / "config_used.json").read_text()))
    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; submit with sbatch on GPU partition")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    layer_ids = sorted({int(k.split(".")[3]) for k in state
                        if k.startswith("temporal_model.decoder.layers.")
                        and k.split(".")[3].isdigit()})
    if layer_ids != list(range(len(layer_ids))) or not layer_ids:
        raise ValueError(f"Unexpected decoder checkpoint layers: {layer_ids}")
    model = FixedNoHistoryB2(config)
    if len(model.temporal_model.decoder.layers) < len(layer_ids):
        raise ValueError("Checkpoint decoder is deeper than configured model")
    model.temporal_model.decoder.layers = torch.nn.ModuleList(
        list(model.temporal_model.decoder.layers)[:len(layer_ids)])
    model.load_state_dict(state, strict=True)
    model = model.to(dev)
    print(f"Loaded {len(layer_ids)} decoder layers from checkpoint", flush=True)
    model.eval()
    data = CaseTrainingDataset(dataset_root=config.dataset.root_dir, split="val")
    batch = move(next(iter(DataLoader(data, batch_size=args.batch_size, shuffle=False,
                                      num_workers=0, collate_fn=collate))), dev)
    captured = {}
    handles = []

    def hook(name):
        def fn(module, inputs, output):
            if not torch.is_tensor(output):
                raise TypeError(f"Unexpected output at {name}: {type(output)}")
            captured[name] = measure(output)
        return fn

    handles.append(model.temporal_model.decoder.register_forward_hook(hook("decoder_final")))
    for i, layer in enumerate(model.temporal_model.decoder.layers):
        handles.append(layer.register_forward_hook(hook(f"decoder_layer_{i+1}")))
    handles.append(model.forecasting_head.register_forward_hook(
        lambda module, inputs, output: None))

    with torch.no_grad():
        out = model(batch)
        for label in ("valence", "arousal"):
            captured[f"forecast_{label}"] = measure(
                out["forecasting"]["continuous"][label].unsqueeze(-1))
            captured[f"target_{label}"] = measure(
                batch["forecast_targets"]["continuous"][label].unsqueeze(-1))
        captured["query_tokens"] = measure(model.temporal_model.query_tokens.unsqueeze(0))

    for handle in handles:
        handle.remove()

    # One diagnostic backward pass, no optimizer step or parameter update.
    model.zero_grad(set_to_none=True)
    out = model(batch)
    loss = sum(F.mse_loss(out["forecasting"]["continuous"][label],
                          batch["forecast_targets"]["continuous"][label])
               for label in ("valence", "arousal"))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite probe loss")
    loss.backward()
    gradients = {}
    for label, tensor in (
        ("query_tokens", model.temporal_model.query_tokens),
        ("forecast_valence_head", model.forecasting_head.continuous_heads["valence"][0].weight),
        ("forecast_arousal_head", model.forecasting_head.continuous_heads["arousal"][0].weight),
    ):
        grad = tensor.grad
        gradients[label] = ({"grad_present": False} if grad is None else {
            "grad_present": True,
            "grad_l2": grad.detach().float().norm().item(),
            "grad_max_abs": grad.detach().float().abs().max().item(),
            "all_finite": bool(torch.isfinite(grad).all().item()),
        })
    result = {"checkpoint": str(run / "best.pt"), "checkpoint_epoch": checkpoint.get("epoch"),
              "batch_size": args.batch_size, "probe_forecast_mse_sum": float(loss.item()),
              "activations": captured, "gradients": gradients,
              "notes": "Single validation batch; descriptive only. No parameter updates."}
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output:
        path = args.output if args.output.is_absolute() else ROOT / args.output
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Saved:", path)


if __name__ == "__main__":
    main()
