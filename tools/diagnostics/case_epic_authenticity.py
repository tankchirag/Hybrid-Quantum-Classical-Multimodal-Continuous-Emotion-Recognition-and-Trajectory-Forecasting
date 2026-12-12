"""Audit historical EPiC checkpoints and released-label dynamics without retraining."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from training.case_epic_official import VA, WaveDataset, build, model_batch, read, save, sha
from training.case_epic_adequacy import circuits
from tools.diagnostics.case_epic_four_results import METHODS, BASELINES


def shape_schema(weights):
    return {name: (p.shape, p.dtype) for name, p in weights.items()}


def array_digest(weights):
    digest = hashlib.sha256()
    for name, weight in weights.items():
        digest.update(name.encode())
        digest.update(weight.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def changes(before, after, names):
    sq = base = 0.0
    count = 0
    for name in names:
        a, b = before[name].double(), after[name].double()
        sq += float((a-b).square().sum())
        base += float(a.square().sum())
        count += int(not torch.equal(a, b))
    return dict(tensors=len(names), changed_tensors=count, l2=sq**.5, relative_l2=(sq/base)**.5 if base else None)


def audit_checkpoints(historical, out):
    torch.set_num_threads(1)
    records, init_audit, gradients = [], {}, {}
    manifests = read(historical / "summary/fold_manifest_provenance.json")
    provenance = {(v["fold"], v["method"]): v for v in read(historical / "summary/checkpoint_manifest.json")}
    for method in METHODS:
        torch.manual_seed(42)
        model, _, _ = build(42, "case", method, None, torch.device("cpu"), None)
        initial = {n: p.detach().clone() for n,p in model.state_dict().items()}
        circuit_names = [f"fusion.{name}" for name in circuits(model)]
        named = set(dict(model.named_parameters()))
        fusion_names = sorted(n for n in named if n.startswith("fusion."))
        shared = {"encoders": "extractors.encoders.", "temporal": "temporal_model.", "head": "recognition_head."}
        init_audit[method] = {k: array_digest({n:p for n,p in initial.items() if n.startswith(prefix)})
                              for k,prefix in shared.items()}
        for fold in range(5):
            directory = historical / f"train_f{fold}_{method}"
            lock = read(directory / "lock.json")
            prep = historical / f"prepared_f{fold}"
            manifest_hash = sha(prep / "manifest.json")
            manifest = read(prep / "manifest.json")
            reference = provenance[fold, method]
            assert manifest_hash == lock["preparation_manifest_sha256"] == manifests[fold]["sha256"]
            official = manifest["folds"][str(fold)]
            assert set(official["train"]["participants"]).isdisjoint(official["test"]["participants"])
            fit_n = sum(row["windows"] for row in manifest["pilot"] if row["role"] == "fit")
            inner_n = sum(row["windows"] for row in manifest["pilot"] if row["role"] == "inner")
            assert (fit_n, inner_n) == (lock["fit_windows"], lock["inner_windows"]) == (2880,576)
            assert all(row["steps"] == 120 for row in lock["curves"].values())
            epochs = []
            prior = initial
            for epoch in range(1,4):
                path = directory / f"epoch_{epoch}.pt"
                weights = torch.load(path, map_location="cpu", weights_only=True)
                assert shape_schema(weights) == shape_schema(initial)
                assert all(torch.isfinite(v).all() for v in weights.values())
                weight_hash = sha(path)
                row = dict(epoch=epoch, path=str(path.relative_to(historical)), bytes=path.stat().st_size,
                           sha256=weight_hash, fit_steps=lock["curves"][str(epoch)]["steps"],
                           fusion_from_previous=changes(prior, weights, fusion_names),
                           circuit_from_previous=changes(prior, weights, circuit_names))
                for label,prefix in shared.items():
                    row[label+"_from_previous"] = changes(prior, weights, sorted(n for n in named if n.startswith(prefix)))
                epochs.append(row)
                assert row["fusion_from_previous"]["l2"] > 0
                assert not circuit_names or row["circuit_from_previous"]["l2"] > 0
                prior = weights
            selected = epochs[lock["epoch"]-1]
            assert selected["sha256"] == lock["selected_sha256"] == reference["selected_sha256"]
            assert lock["epoch"] == int(min(lock["curves"], key=lambda e:(lock["curves"][e]["selection"],int(e))))
            records.append(dict(method=method, fold=fold, parameters=sum(p.numel() for p in model.parameters()),
                                circuit_names=circuit_names, selected_epoch=lock["epoch"], epochs=epochs))
            if fold == 1:
                selected_weights = torch.load(directory / f"epoch_{lock['epoch']}.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(selected_weights)
                fit = WaveDataset(prep, manifest, "fit")
                wave, y, *_ = fit.batch(np.arange(24))
                model.train()
                output = model_batch(model, wave, torch.tensor(lock["center"]), torch.tensor(lock["scale"]), torch.device("cpu"))
                (output-torch.tensor((y-5)/4.5, dtype=torch.float32)).square().mean().backward()
                gradients[method] = {n: float(p.grad.norm()) if p.grad is not None else None
                                     for n,p in model.named_parameters() if n in fusion_names}
                assert any(v is not None and np.isfinite(v) and v>0 for v in gradients[method].values())
                assert all(gradients[method][n] is not None and np.isfinite(gradients[method][n]) and gradients[method][n]>0
                           for n in circuit_names)
    save(out,dict(records=records,initialization_sha256=init_audit,fold1_training_batch_fusion_gradient_norms=gradients))


def correlation(x, y):
    if x.std() < 1e-10 or y.std() < 1e-10:
        return None
    return float(np.corrcoef(x, y)[0,1])


def dynamics(historical, out):
    rows = []
    for fold in range(5):
        for method in (*METHODS, *BASELINES):
            directory = historical / f"evaluate_f{fold}_{method if method in METHODS else 'b1'}"
            with np.load(directory / "predictions_private.npz", allow_pickle=False) as data:
                names, times = data["keys"].T
                groups = [np.flatnonzero(names==n) for n in np.unique(names)]
                for ix in groups:
                    np.testing.assert_array_equal(times[ix].astype(int), np.arange(10000, 40001, 50))
                target, prediction = data["truth"], data[method]
                if not np.isfinite(prediction).all():
                    raise ValueError(f"Nonfinite prediction for {fold}/{method}")
            for k, channel in enumerate(VA):
                x = np.stack([prediction[ix,k] for ix in groups]).astype(np.float64)
                y = np.stack([target[ix,k] for ix in groups]).astype(np.float64)
                pbar, ybar = x.mean(axis=1), y.mean(axis=1)
                xc, yc = x-pbar[:,None], y-ybar[:,None]
                error = np.mean((x-y)**2)
                level_mse = np.mean((pbar-ybar)**2)
                within_mse = np.mean((xc-yc)**2)
                np.testing.assert_allclose(error, level_mse+within_mse, atol=1e-10, rtol=0)
                lag = 20  # 1 s at the 50-ms native grid
                delta_x = x[:,lag:]-x[:,:-lag]
                delta_y = y[:,lag:]-y[:,:-lag]
                rows.append(dict(fold=fold, method=method, channel=channel, clip_mean_mse=float(level_mse),
                                 within_clip_mse=float(within_mse), target_within_sd=float(yc.std()),
                                 predicted_within_sd=float(xc.std()), target_total_sd=float(y.std()),
                                 predicted_total_sd=float(x.std()), clip_mean_correlation=correlation(pbar,ybar),
                                 within_clip_correlation=correlation(xc,yc), one_second_delta_correlation=correlation(delta_x,delta_y),
                                 delta_sd_ratio=float(delta_x.std()/delta_y.std()),
                                 expected_shuffle_mse_cost=float(2*np.mean(xc*yc))))
    save(out, rows)


def participants(historical, out):
    """Report person-level error and centered temporal tracking across held folds."""
    rows = []
    for fold in range(5):
        for method in (*METHODS, *BASELINES):
            directory = historical / f"evaluate_f{fold}_{method if method in METHODS else 'b1'}"
            with np.load(directory / "predictions_private.npz", allow_pickle=False) as data:
                names = data["keys"][:,0]
                for person in np.unique(data["participants"]):
                    use = data["participants"] == person
                    clip_indices = [np.flatnonzero(names==n) for n in np.unique(names[use])]
                    for k, channel in enumerate(VA):
                        x = np.stack([data[method][ix,k] for ix in clip_indices]).astype(np.float64)
                        y = np.stack([data["truth"][ix,k] for ix in clip_indices]).astype(np.float64)
                        xc = x-x.mean(axis=1,keepdims=True)
                        yc = y-y.mean(axis=1,keepdims=True)
                        rows.append(dict(method=method,person=int(person),fold=fold,channel=channel,
                                         rmse=float(np.sqrt(np.mean((x-y)**2))),
                                         within_correlation=correlation(xc,yc)))
    save(out, rows)

def replay(historical, repeated, out):
    rows = []
    for fold in range(5):
        for method in METHODS:
            name = f"evaluate_f{fold}_{method}"
            first, again = historical/name, repeated/name
            assert read(first/"receipt.json") == read(again/"receipt.json")
            with np.load(first/"predictions_private.npz") as a, np.load(again/"predictions_private.npz") as b:
                for key in ("truth","keys","participants",*BASELINES):
                    np.testing.assert_array_equal(a[key],b[key])
                delta = np.abs(a[method].astype(np.float64)-b[method])
                a_mse = ((a[method]-a["truth"])**2).mean(axis=0)
                b_mse = ((b[method]-b["truth"])**2).mean(axis=0)
                rows.append(dict(fold=fold,method=method,exact=bool((delta==0).all()),
                                 max_abs_delta=float(delta.max()),mean_abs_delta=float(delta.mean()),
                                 max_pooled_rmse_delta=float(np.max(np.abs(np.sqrt(a_mse)-np.sqrt(b_mse))))))
    save(out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("weights","dynamics","replay","participants"))
    parser.add_argument("--historical",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--repeated",type=Path)
    args = parser.parse_args()
    if args.stage=="replay":
        replay(args.historical,args.repeated,args.out)
    else:
        {"weights": audit_checkpoints, "dynamics": dynamics, "participants": participants}[args.stage](args.historical,args.out)


if __name__ == "__main__":
    main()
