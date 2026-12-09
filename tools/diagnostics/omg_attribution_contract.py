"""One real development batch exercising complete production circuit controls."""
import argparse
import hashlib
from pathlib import Path
import time

import torch

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from models.fusion.omg_circuit_controls import TREATMENTS, control_map
from tools.diagnostics.omg_expressive_information import json_out, sha
from training.convergence_pilot import predict
from training.convergence_smoke import MODELS, config_for, model_inputs, split_omg, to_namespace, va_targets
from training.omg_optimizer_safety import assert_optimizer_complete, initialize_model_parameters
from training.omg_production_remediation import make_loader
from training.train_case_four_method_cv import check_model_no_history


CONTROLS = {"b3": ("pqc",), "qsal": ("q_pqc", "k_pqc", "v_pqc")}


def digest(named):
    h = hashlib.sha256()
    for name, value in named:
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def check(batch, topology, arm, cfg):
    started = time.monotonic()
    torch.manual_seed(42)
    model = MODELS[topology](to_namespace(cfg))
    names = CONTROLS.get(topology, ())
    for name in names:
        original = getattr(model.fusion, name)
        setattr(model.fusion, name, control_map(original, arm))
    check_model_no_history(model)
    initialize_model_parameters(model, model_inputs(batch))
    modules = [getattr(model.fusion, name) for name in names]
    prefixes = tuple(f"fusion.{name}." for name in names)
    shared = digest((n, p) for n, p in model.named_parameters() if not n.startswith(prefixes))
    before = [digest(m.named_parameters()) for m in modules]
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=cfg["optimizer"]["lr"],
                            weight_decay=cfg["optimizer"]["weight_decay"])
    assert_optimizer_complete(model, opt)
    trainable_counts = [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in modules]
    expected = 0 if arm == "frozen" else 24
    if trainable_counts != [expected] * len(modules):
        raise ValueError(f"{topology}/{arm} map parameter mismatch")
    model.train()
    prediction = predict(model, batch)
    truth = va_targets(batch)
    loss = sum((p - y).square().mean() for p, y in zip(prediction, truth, strict=True))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    opt.step()
    after = [digest(m.named_parameters()) for m in modules]
    changed = [a != b for a, b in zip(before, after, strict=True)]
    if not torch.isfinite(loss) or changed != [arm != "frozen"] * len(modules):
        raise ValueError(f"{topology}/{arm} optimizer update mismatch")
    return {"shared_initial_sha256": shared, "map_initial_sha256": before,
            "map_trainable_parameters": trainable_counts, "map_weights_changed": changed,
            "recognition_shape": list(prediction[0].shape), "forecast_shape": list(prediction[1].shape),
            "finite_gradient_l2": float(norm), "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = OMGNativeVAWindowDataset(args.windows, "train", verify_other_development_payloads=False)
    fit, held = split_omg(dataset)
    if fit & held:
        raise ValueError("Overlapping OMG groups")
    rows = []
    used = set()
    for i, (_, _, sid, _) in enumerate(dataset.items):
        if sid in fit and sid not in used:
            rows.append(i)
            used.add(sid)
        if len(rows) == 2:
            break
    if len(rows) != 2:
        raise ValueError("Expected two independent OMG fit sources")
    batch = next(iter(make_loader(dataset, rows, len(rows))))
    result = {}
    configs = {}
    for topology in ("b1", "b2", "b3", "qsal"):
        cfg, configs[topology] = config_for(Path("configs"), topology, "direct", {"lr": .0003})
        cases = {arm: check(batch, topology, arm, cfg)
                 for arm in (TREATMENTS if topology in CONTROLS else ("production",))}
        if len({r["shared_initial_sha256"] for r in cases.values()}) != 1:
            raise ValueError(f"{topology} shared initialization changed")
        if topology in CONTROLS:
            baseline = cases["trainable"]["map_initial_sha256"]
            if any(cases[arm]["map_initial_sha256"] != baseline for arm in ("frozen", "nonentangling")):
                raise ValueError(f"{topology} initial PQC rotations changed")
        result[topology] = cases
    json_out(args.out, {
        "scope": "Production wrapper and optimizer contract, one development update per treatment; no accuracy inference",
        "manifest_sha256": sha(args.windows / "window_manifest.csv"),
        "config_sha256": configs, "fit_groups": len(fit), "inner_groups": len(held),
        "batch_mask_fraction": {k: float(v.float().mean()) for k, v in batch["modality_masks"].items()},
        "treatments": result,
    })


if __name__ == "__main__":
    main()
