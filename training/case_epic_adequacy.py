"""Training-side EPiC sampling, convergence and frozen-circuit controls."""
import argparse
import copy
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from training.case_epic_official import (
    NAME, WaveDataset, batches, build, inspect_clip, model_batch, pool_errors, read, save, sha,
)
from training.case_epic_recognition import select_inner_checkpoint
from quantum.unified_pqc import UnifiedPQC


def prepare(archive, mapping, prior, out):
    manifest = read(prior / "manifest.json")
    if manifest["materialized_fold"] != 1 or sha(archive) != manifest["release_sha256"] or sha(mapping) != manifest["id_map_sha256"]:
        raise ValueError("Unexpected fold or release digest")
    reverse = {int(v): int(k) for k, v in read(mapping)["scenario_2"]["subjects"].items()}
    wanted = {(row["participant"], row["clip"]): row for row in manifest["pilot"] if row["role"] in ("fit", "inner")}
    members = {pair: {} for pair in wanted}
    output_manifest = {k: v for k, v in manifest.items() if k not in ("pilot", "clips")}
    output_manifest.update(pilot=[], source_manifest=sha(prior / "manifest.json"), anchor_spacing_ms=1000)
    out.mkdir()
    with ZipFile(archive) as release:
        for record in release.infolist():
            match = NAME.fullmatch(record.filename)
            if not match:
                continue
            fold, split, kind, person, clip = match.groups()
            if fold == "1" and split == "train":
                pair = reverse[int(person)], int(clip)
                if kind in members[pair]:
                    raise ValueError(f"Duplicate stream {pair} {kind}")
                members[pair][kind] = record
        for pair, row in wanted.items():
            wave, label, index, enabled, _ = inspect_clip(release, members[pair])
            selected = np.flatnonzero(enabled)[::20]
            name = row["name"]
            with np.load(prior / (name + ".npz"), allow_pickle=False) as old:
                np.testing.assert_array_equal(old["time"], label[selected[::5], 0])
                np.testing.assert_array_equal(old["target"], label[selected[::5], 1:])
            np.save(out / (name + ".npy"), wave, allow_pickle=False)
            wave_sha = sha(out / (name + ".npy"))
            if wave_sha != row["waveform_sha256"]:
                raise ValueError(f"Original waveform mismatch for {name}")
            np.savez(out / (name + ".npz"), time=label[selected, 0], target=label[selected, 1:], index=index[selected])
            output_manifest["pilot"].append(dict(row, windows=len(selected), key_sha256=sha(out / (name + ".npz"))))
    save(out / "manifest.json", output_manifest)


def circuits(model):
    selected = {}
    for prefix, module in model.fusion.named_modules():
        if isinstance(module, UnifiedPQC):
            for name, parameter in module.named_parameters(recurse=True):
                selected[id(parameter)] = (f"{prefix}.{name}", parameter)
    return dict(selected.values())


def train(prepared, sparse, method, seed, arm, out, config):
    config = read(config)
    if [arm, seed] not in config["configurations"][method]:
        raise ValueError("Training arm must be in the frozen matrix")
    start = time.monotonic()
    manifest = read(prepared / "manifest.json")
    sparse_manifest = read(sparse / "manifest.json")
    if manifest["materialized_fold"] != 1 or any(r["role"] == "test" for r in manifest["pilot"]):
        raise ValueError("Development manifest may contain only fold 1 fit and inner rows")
    fit = WaveDataset(sparse, sparse_manifest, "fit") if arm == "sparse" else WaveDataset(prepared, manifest, "fit")
    inner = WaveDataset(prepared, manifest, "inner")
    if set(x[1] for x in fit.items) & set(x[1] for x in inner.items):
        raise ValueError("Participant split intersects")
    out.mkdir()
    device = torch.device("cuda")
    torch.manual_seed(seed)
    model, optimizer, _ = build(seed, "case", method, None, device, None)
    quantum = circuits(model)
    if bool(quantum) != (method in ("b3", "qsal")):
        raise ValueError(f"Unexpected quantum parameter structure for {method}")
    if arm == "frozen":
        if not quantum:
            raise ValueError("Frozen-circuit arm requires a circuit")
        for weight in quantum.values():
            weight.requires_grad_(False)
    initial = {name: p.detach().clone() for name, p in model.fusion.named_parameters()}
    fit_values = np.concatenate([wave[:, :, -1] for wave, *_ in batches(fit, 64)]).astype(np.float64)
    center = torch.tensor(fit_values.mean((0, 1)), dtype=torch.float32, device=device)
    scale = torch.tensor(np.maximum(fit_values.std((0, 1)), 1e-6), dtype=torch.float32, device=device)
    history, selection = [], {}
    best = None
    limit = config["maximum_epochs"]
    for epoch in range(limit + 1):
        train_losses = []
        first_gradient = None
        if epoch:
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(len(fit))
            for wave, y, *_ in batches(fit, config["batch_size"], order):
                optimizer.zero_grad(set_to_none=True)
                output = model_batch(model, wave, center, scale, device)
                loss = (output - torch.as_tensor((y-5)/4.5, dtype=torch.float32, device=device)).square().mean()
                loss.backward()
                if not train_losses:
                    first_gradient = {n: (float(p.grad.detach().norm()) if p.grad is not None else None) for n, p in quantum.items()}
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
                train_losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            validation = [(model_batch(model, x, center, scale, device).cpu().numpy()*4.5+5, y, p)
                          for x, y, p, *_ in batches(inner, config["batch_size"])]
        scores = pool_errors(*(np.concatenate(v) for v in zip(*validation, strict=True)))
        value = sum(v["participant_macro_mse"] for v in scores.values())
        row = dict(epoch=epoch, selection=value, train_loss=float(np.mean(train_losses)) if train_losses else None,
                   steps=len(train_losses), first_circuit_gradient_norm=first_gradient,
                   scores={c: s["pooled"] for c, s in scores.items()}, elapsed=time.monotonic()-start)
        history.append(row)
        save(out / f"epoch_{epoch}.json", row)
        print(method, seed, arm, epoch, row['train_loss'], value, flush=True)
        if epoch:
            selection[epoch] = value
            if select_inner_checkpoint(selection) == epoch:
                best = copy.deepcopy(model.state_dict())
            if epoch >= config["minimum_epochs"] and epoch - select_inner_checkpoint(selection) >= config["patience"]:
                break
    checkpoint = out / "selected.pt"
    torch.save(best, checkpoint)
    after = {n: float((p-initial[n]).detach().norm()) for n, p in model.fusion.named_parameters()}
    save(out / "result.json", dict(method=method, seed=seed, arm=arm, fit=len(fit), inner=len(inner), history=history,
        fusion_parameter_deltas=after, quantum_param_count=sum(p.numel() for p in quantum.values()),
        checkpoint_sha256=sha(checkpoint), selected_epoch=select_inner_checkpoint(selection), gpu=torch.cuda.get_device_name(0),
        seconds=time.monotonic()-start, prep_manifest_sha256=sha(prepared / "manifest.json"),
        sparse_manifest_sha256=sha(sparse / "manifest.json"), center=center.tolist(), scale=scale.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    for option in ("archive", "mapping", "prior", "out"):
        prep.add_argument("--"+option, type=Path, required=True)
    fit = stages.add_parser("train")
    for option in ("prepared", "sparse", "out", "config"):
        fit.add_argument("--"+option, type=Path, required=True)
    fit.add_argument("--method", choices=("b1","b2","b3","qsal"), required=True)
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--arm", choices=("dense","sparse","frozen"), required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(1)
    stage = args.pop("stage")
    (prepare if stage == "prepare" else train)(**args)


if __name__ == "__main__":
    main()
