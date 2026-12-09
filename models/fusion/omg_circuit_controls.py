"""Opt-in circuit replacements that preserve the production fusion topology."""
from types import SimpleNamespace

import pennylane as qml
import torch
from torch import nn

from models.fusion.pqc_fusion import BaselineB3PQCFusion
from models.fusion.qsal_fusion import QSALFusion
from quantum.unified_pqc import UnifiedPQC


TREATMENTS = ("trainable", "frozen", "nonentangling", "classical")


class NonentanglingPQC(UnifiedPQC):
    """Same uploads, rotation weights and measurement without ring CNOTs."""
    def _circuit(self, angles, theta, phi):
        for i in range(self.num_qubits):
            qml.RY(angles[..., i], wires=i)
        for layer in range(self.depth):
            for i in range(self.num_qubits):
                qml.RY(angles[..., i], wires=i)
            for i in range(self.num_qubits):
                qml.RZ(phi[layer, i], wires=i)
                qml.RY(theta[layer, i], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(self.num_qubits)]


class ClassicalMap(nn.Module):
    """Four input and output coordinates, 24 trainable scalars per map."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 4)
        self.gain = nn.Parameter(torch.ones(4))

    def forward(self, x):
        return torch.tanh(self.projection(x)) * self.gain


def control_map(original, treatment):
    if treatment == "trainable":
        return original
    if treatment == "frozen":
        return original.requires_grad_(False)
    if original.num_qubits != 4 or original.depth != 3:
        raise ValueError("Controls use four qubits and depth three")
    # Keep the caller's RNG unchanged so the shared readout is initialized identically.
    with torch.random.fork_rng(devices=[]):
        if treatment == "nonentangling":
            replacement = NonentanglingPQC(4, 3, device_name="default.qubit", diff_method="backprop")
            replacement.load_state_dict(original.state_dict(), strict=True)
            return replacement
        if treatment == "classical":
            return ClassicalMap()
    raise ValueError("Unrecognized circuit control")


def build_fusion(topology, treatment, seed=42):
    if treatment not in TREATMENTS:
        raise ValueError("Unrecognized circuit treatment")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        sources = ["video", "audio", "text"]
        if topology == "b3":
            model = BaselineB3PQCFusion(SimpleNamespace(
                sources=sources,
                pqc={"num_qubits":4,"depth":3,"backend":"default.qubit","diff_method":"backprop"}))
            names = ["pqc"]
        elif topology == "qsal":
            model = QSALFusion(emb_dim=128, model_dim=256, fused_dim=64, num_qubits=4, circuit_depth=3,
                               backend="default.qubit", sources=sources, diff_method="backprop")
            names = ["q_pqc", "k_pqc", "v_pqc"]
        else:
            raise ValueError("Unrecognized fusion topology")
        for name in names:
            setattr(model, name, control_map(getattr(model, name), treatment))
    return model, names
