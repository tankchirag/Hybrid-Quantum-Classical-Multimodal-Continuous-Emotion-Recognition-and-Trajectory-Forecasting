"""Opt-in masked temporal model and globally evaluated bounded OMG CPU pilots."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml

from models.temporal.transformer_ed import TransformerEncoderDecoder
from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import MODS, json_out, metric, sha
from tools.diagnostics.omg_target_protocols import paired_data


class TemporalVA(nn.Module):
    """One shared temporal architecture with separate recognition and future heads."""
    def __init__(self, input_dim=16, width=16, heads=2):
        super().__init__()
        self.temporal = TransformerEncoderDecoder(
            d_model=width, nhead=heads, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=width*2, dropout=0., forecast_horizon=10)
        self.to_width = nn.Linear(input_dim, width) if input_dim != width else nn.Identity()
        self.recognition = nn.Linear(width, 2)
        self.forecast = nn.Linear(width, 2)

    def forward(self, history):
        if history.ndim != 3 or history.shape[1] != 10:
            raise ValueError("Expected 10 history steps")
        observed, future = self.temporal(self.to_width(history))
        return self.recognition(observed[:, -1]), self.forecast(future)


class MaskedTemporalVA(nn.Module):
    def __init__(self, dims, width=16):
        super().__init__()
        self.projectors = nn.ModuleList(nn.Linear(d, width) for d in dims)
        self.readout = TemporalVA(width, width)

    def forward(self, histories, masks):
        if len(histories) != len(self.projectors) or masks.ndim != 3 or masks.shape[-1] != len(histories) or masks.dtype != torch.bool:
            raise ValueError("Invalid history and observation mask dimensions")
        counts = masks.sum(-1, keepdim=True)
        if torch.any(counts == 0):
            raise ValueError("Fully missing time steps are outside this pilot's observation contract")
        embeddings = []
        for j, (project, history) in enumerate(zip(self.projectors, histories, strict=True)):
            keep = masks[:, :, j:j+1]
            if history.shape[:2] != keep.shape[:2]:
                raise ValueError("Mask is not aligned with history")
            transformed = project(torch.where(keep, history, 0.))
            embeddings.append(torch.where(keep, transformed, 0.))
        return self.readout(torch.stack(embeddings).sum(0) / counts)


def loss_for(pred, targets, objective):
    r, f = pred
    y, z = targets
    rec = (r-y).square().mean()
    if objective == "recognition":
        return rec
    if objective not in ("joint_level", "joint_change"):
        raise ValueError("Unknown neural objective")
    level = (f-z).square().mean()
    if objective == "joint_level":
        return rec + level
    delta = (f-r[:, None])-(z-y[:, None])
    return rec+level+delta.square().mean()


def optimizer_for(model, lr):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4)
    if {id(p) for g in optimizer.param_groups for p in g["params"]} != {id(p) for p in parameters}:
        raise ValueError("Optimizer parameter identity mismatch")
    return optimizer


def global_scores(predictions, target, groups):
    rec, fore = predictions
    y, z = target
    scores = {}
    for task, pred, actual in (
        ("recognition", rec, y), ("forecast", fore, z),
        ("current_displacement", fore-rec[:, None], z-y[:, None]),
    ):
        channels = []
        for channel in range(2):
            a, b = pred[..., channel], actual[..., channel]
            pooled = metric(a, b)
            source = [metric(a[groups == g], b[groups == g]) for g in np.unique(groups)]
            pooled["source_macro_mse"] = float(np.mean([m["mse"] for m in source]))
            ccc = [m["ccc"] for m in source if m["ccc"] is not None]
            pooled["source_macro_ccc"] = float(np.mean(ccc)) if ccc else None
            if task == "current_displacement":
                zero = float(np.square(b).mean())
                pooled["skill_vs_zero"] = 1-pooled["mse"]/zero if zero > 1e-15 else None
            channels.append(pooled)
        scores[task] = channels
    return scores


def selection_score(scores, objective):
    tasks = ["recognition"] if objective == "recognition" else ["recognition", "forecast"]
    if objective == "joint_change":
        tasks.append("current_displacement")
    return sum(float(np.mean([c["source_macro_mse"] for c in scores[t]])) for t in tasks)


def take(data, indices):
    return [x[indices] for x in data[0]], data[1][indices]


def run_arm(data, target, groups, fit, inner, config, objective):
    torch.manual_seed(config["seed"])
    x, mask = data
    model = MaskedTemporalVA([a.shape[-1] for a in x], config["width"])
    optimizer = optimizer_for(model, config["lr"])
    rng = np.random.default_rng(config["seed"])
    best = None
    history = []
    observed_grad = False
    for epoch in range(config["epochs"]):
        model.train()
        order = rng.permutation(fit)
        for indices in np.array_split(order, (len(order)+config["batch_size"]-1)//config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model(*take(data, indices)), (target[0][indices], target[1][indices]), objective)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(grad):
                raise ValueError("Nonfinite pilot gradient")
            observed_grad |= bool(grad > 0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            pred = [p.numpy() for p in model(*take(data, inner))]
        scores = global_scores(pred, [t[inner].numpy() for t in target], groups[inner])
        criterion = selection_score(scores, objective)
        history.append({"epoch":epoch+1, "selection_value":criterion})
        if best is None or criterion < best["selection_value"]:
            best = {"epoch": epoch+1, "selection_value": criterion, "metrics": scores}
    if objective == "recognition":
        # The decoder/forecast head did not receive any supervision in this arm.
        for key in ("forecast", "current_displacement"):
            del best["metrics"][key]
    return {"objective": objective, "best": best, "history": history, "nonzero_finite_gradient_seen": observed_grad,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "window-dir", "config", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    cfg = yaml.safe_load(args.config.read_text())
    pair, _, _, provenance, histories = paired_data(args.dataset_root, args.window_dir, raw_history=True)
    native, pchip = pair["train"]
    inner_mask = group_folds(native.source, seed=cfg["seed"])[0]
    fit, inner = np.flatnonzero(~inner_mask), np.flatnonzero(inner_mask)
    x, masks = histories["train"]
    data = [torch.as_tensor(a, dtype=torch.float32) for a in x], torch.from_numpy(masks)
    results = {}
    for name, split in zip(("N_native","P_midpoint_pchip"), (native,pchip), strict=True):
        target = torch.from_numpy(split.rec).float(), torch.from_numpy(split.future).float()
        results[name] = [run_arm(data, target, split.source, fit, inner, cfg, objective)
                         for objective in cfg["objectives"]]
        averaged = np.broadcast_to(split.rec[fit].mean(0), split.rec[inner].shape)
        future = np.broadcast_to(split.future[fit].mean((0,1)), split.future[inner].shape)
        results[name].append({"objective":"training_mean", "metrics":global_scores(
            [averaged,future], [split.rec[inner],split.future[inner]], split.source[inner])})
    args.out.mkdir(parents=True, exist_ok=False)
    json_out(args.out/"inner_source_cpu_neural.json", {
        "config_sha256":sha(args.config), "config":cfg, "diagnostic_code_sha256":sha(Path(__file__)),
        "input_sha256":provenance["input_sha256"],"window_manifest_sha256":provenance["window_manifest_sha256"],
        "outer_validation_used_for_fitting_or_selection":False,
        "training_windows":len(fit),"inner_validation_windows":len(inner),
        "training_sources":len(set(native.source[fit])),"inner_validation_sources":len(set(native.source[inner])),
        "results": results,
    })


if __name__ == "__main__":
    main()
