"""Numerical gradient audits and controlled observable synthetic trajectory learning."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.fusion.omg_circuit_controls import TREATMENTS, build_fusion, control_map
from quantum.unified_pqc import UnifiedPQC
from tools.diagnostics.omg_expressive_information import json_out, metric, sha
from training.omg_protocol_cpu_pilot import TemporalVA, loss_for, optimizer_for


def gradient_check(treatment):
    torch.manual_seed(4)
    module = control_map(UnifiedPQC(4, 3, device_name="default.qubit", diff_method="backprop"), treatment).double()
    x = torch.linspace(-.8, .7, 24, dtype=torch.float64).reshape(2, 3, 4).requires_grad_()
    weights = torch.linspace(-.7, 1., 24, dtype=torch.float64).reshape(x.shape)
    out = module(x)
    (out*weights).sum().backward()
    checks = {}
    for name, tensor in [("input", x), *module.named_parameters()]:
        if not tensor.requires_grad:
            assert tensor.grad is None
            checks[name] = {"frozen": True}
            continue
        if tensor.grad is None:
            raise ValueError("Unregistered gradient path")
        direction = torch.cos(torch.arange(tensor.numel(), dtype=tensor.dtype)).reshape(tensor.shape)
        direction = direction/direction.norm()
        theoretical = (tensor.grad*direction).sum().item()
        original = tensor.detach().clone()
        step = 1e-5
        with torch.no_grad():
            tensor.copy_(original + step*direction)
            plus = (module(x)*weights).sum().item()
            tensor.copy_(original - step*direction)
            minus = (module(x)*weights).sum().item()
            tensor.copy_(original)
        numeric = (plus-minus)/(2*step)
        checks[name] = {"autodiff": theoretical, "finite_difference": numeric,
                        "abs_error": abs(theoretical-numeric), "gradient_norm": tensor.grad.norm().item()}
        if not np.isclose(theoretical, numeric, atol=1e-7, rtol=1e-5):
            raise ValueError(f"{treatment}/{name}: finite difference disagreement")
    return {"output_variance": out.detach().var(unbiased=False).item(),
            "within_batch_output_variance": out.detach().var(dim=(0,1), unbiased=False).mean().item(),
            "directions":checks}


def toy(n=80):
    """Both level and velocity are observable from distinct complete history streams."""
    g = torch.Generator().manual_seed(7)
    center = (torch.rand(n, 2, generator=g)-.5)*.8
    slope = (torch.rand(n, 2, generator=g)-.5)*.45
    def latent(t):
        return center[:, None]+slope[:, None]*t[None,:,None]
    history = latent(torch.linspace(-1, 0, 10))
    forecast = latent(torch.linspace(.1, 1, 10))
    embedding = {}
    for idx, label in enumerate(("video", "audio", "text")):
        projection = torch.randn(2, 128, generator=g) / 2
        embedding[label] = history @ projection + .005*torch.randn(n,10,128,generator=g)
    return embedding, center, forecast


def evaluate(pred, now, future, hold):
    r, f = [x.detach().numpy() for x in pred]
    rec, fore = now.numpy(), future.numpy()
    delta, truth = f-r[:,None], fore-rec[:,None]
    return {"recognition_mse":metric(r,rec)["mse"], "forecast_mse":metric(f,fore)["mse"],
            "current_anchor_change_mse":metric(delta,truth)["mse"],
            "first_future_change_mse":metric(f[:,1:]-f[:,:1],fore[:,1:]-fore[:,:1])["mse"],
            "mse_vs_recognition_hold":metric(f,fore)["mse"]-metric(np.broadcast_to(r[:,None],fore.shape),fore)["mse"],
            "forecast_skill_vs_fit_mean": 1-metric(f,fore)["mse"]/metric(np.broadcast_to(hold,fore.shape),fore)["mse"]}


class EndToEnd(nn.Module):
    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        self.temporal = TemporalVA(input_dim=256, width=16)

    def forward(self, x):
        return self.temporal(self.fusion(x))


def synthetic_arm(topology, treatment, epochs, batch_size=8):
    data, rec, fore = toy()
    fusion, maps = build_fusion(topology, treatment)
    torch.manual_seed(31)
    model = EndToEnd(fusion)
    opt = optimizer_for(model, .004)
    gen = torch.Generator().manual_seed(19)
    cutoff = 56
    select = lambda idx: {m: a[idx] for m, a in data.items()}
    testing = select(slice(cutoff, None))
    mean = fore[:cutoff].mean(0).numpy()
    model.eval()
    with torch.inference_mode():
        initial = evaluate(model(testing), rec[cutoff:], fore[cutoff:], mean)
    grad_magnitudes = None
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(cutoff, generator=gen).split(batch_size):
            opt.zero_grad(set_to_none=True)
            loss = loss_for(model(select(ids)), (rec[ids], fore[ids]), "joint_change")
            loss.backward()
            if grad_magnitudes is None:
                grad_magnitudes = {}
                for name in maps:
                    params = getattr(model.fusion, name).parameters()
                    grad_magnitudes[name] = [p.grad.norm().item() if p.grad is not None else None for p in params]
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    model.eval()
    with torch.inference_mode():
        final = evaluate(model(testing), rec[cutoff:], fore[cutoff:], mean)
    return {"topology":topology,"treatment":treatment, "initial":initial, "final":final,
            "map_grad_norms_at_first_step":grad_magnitudes,
            "map_trainable_parameters":sum(p.numel() for name in maps for p in getattr(fusion, name).parameters() if p.requires_grad),
            "total_trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    if args.out.exists() or not 1 <= args.epochs <= 30:
        raise ValueError("Expected new output path and bounded epochs (1–30)")
    torch.set_num_threads(1)
    gradients = {t:gradient_check(t) for t in TREATMENTS}
    results = []
    for topology in ("b3","qsal"):
        for treatment in TREATMENTS:
            result = synthetic_arm(topology, treatment, args.epochs)
            results.append(result)
            print(topology, treatment, result["final"]["forecast_mse"], flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    json_out(args.out/"finite_difference_gradient_checks.json", gradients)
    json_out(args.out/"synthetic_fusion_training.json", {
        "device": "cpu/default.qubit", "epochs":args.epochs, "batch_size":8, "torch_version":torch.__version__,
        "train_examples":56,"held_examples":24, "no_labels_in_history":True,
        "diagnostic_sha256":sha(Path(__file__)), "results":results,
    })


if __name__ == "__main__":
    main()
