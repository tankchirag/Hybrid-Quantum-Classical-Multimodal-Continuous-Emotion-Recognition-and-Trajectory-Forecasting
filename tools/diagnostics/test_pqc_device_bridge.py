"""Read-only-on-repository differentiability regression for UnifiedPQC.

Runs a small actual PennyLane circuit on CPU and CUDA (when available),
verifying input and trainable quantum parameter gradients and finite values.
"""
from __future__ import annotations

import argparse
import json

import torch

from quantum.unified_pqc import UnifiedPQC


def check(device: torch.device, backend: str) -> dict:
    torch.manual_seed(1729)
    pqc = UnifiedPQC(num_qubits=4, depth=2, device_name=backend).to(device)
    angles = torch.randn(1, 2, 4, device=device, requires_grad=True)
    output = pqc(angles)
    assert output.shape == angles.shape, (device, output.shape)
    assert output.device == angles.device, (output.device, angles.device)
    assert torch.isfinite(output).all().item(), f"nonfinite output: {device}"
    weights = torch.tensor([0.3, -0.7, 0.5, 1.1], device=device)
    loss = (output * weights).square().mean()
    assert torch.isfinite(loss).item(), f"nonfinite loss: {device}"
    loss.backward()
    grads = {"angles": angles.grad, "theta": pqc.theta.grad, "phi": pqc.phi.grad}
    summary = {}
    for name, grad in grads.items():
        assert grad is not None, f"missing {name} gradient: {device}"
        assert torch.isfinite(grad).all().item(), f"nonfinite {name} gradient: {device}"
        magnitude = grad.abs().sum().item()
        assert magnitude > 1e-12, f"zero {name} gradient: {device}"
        summary[name + "_grad_l1"] = magnitude
    return {"device": str(device), "backend": backend,
            "loss": loss.item(), "shape": list(output.shape), **summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="default.qubit")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    for device in devices:
        print("PQC DEVICE GRADIENT PASS:", json.dumps(check(device, args.backend)), flush=True)
    print("PASS: differentiable PennyLane CPU-simulator boundary", flush=True)


if __name__ == "__main__":
    main()
