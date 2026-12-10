"""Indexed guarded CASE waveforms and matched coverage experiments."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.case_raw_representation import DEVELOPMENT, MAIN, OFFSET, SCALE, allowed_raw, history, sequence_boundaries
from tools.diagnostics.omg_expressive_information import json_out, ridge, sha
from training import case_v2_causal_h0_h2 as matched
from training import convergence_pilot as pilot
from training.case_guarded_waveform import support
from training.final_multiseed import detailed_metrics


def eligible(valid, labels, history_frames):
    """Eligibility uses availability masks alone."""
    return np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(valid, history_frames).all(1)[:-20]
        & np.lib.stride_tricks.sliding_window_view(labels, 21).all(1)[history_frames-1:]
    ) + history_frames - 1


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(raw, historical, out):
    old = json.loads((historical / "provenance.json").read_text())
    old_keys = {tuple(key) for key in old["keys"]}
    reference_wave = np.load(historical / "waveforms.npy", mmap_mode="r")
    with np.load(historical / "supervision.npz", allow_pickle=False) as data:
        old_now, old_future = data["now"], data["future"]
    row_by_key = {tuple(key): i for i, key in enumerate(old["keys"])}
    order, duration = (raw / "metadata" / name for name in ("seqs_order.txt", "videos_duration.txt"))
    with order.open() as stream:
        if [x.strip().strip('"') for x in stream.readline().split("\t", 25)[:25]] != [f"seq_sub{i}" for i in DEVELOPMENT]:
            raise ValueError("Unexpected CASE schedule ordering")
    seq = np.loadtxt(order, delimiter="\t", quotechar='"', skiprows=1, usecols=range(25), dtype=str)
    with duration.open(newline="") as stream:
        durations = {row["video_name"]: float(row["video_duration"]) for row in csv.DictReader(stream, delimiter="\t")}
    sources = {p.name: sha(p) for p in (order, duration)}
    rows, labels, futures, coverage, checks, ledger = [], [], [], [], [], []
    assets = {}
    recovered = set()
    for person in DEVELOPMENT:
        paths = [allowed_raw(raw, person, stream) for stream in ("physiological", "annotations")]
        daq, js = [np.loadtxt(path, ndmin=2) for path in paths]
        for data, width in ((daq,9),(js,3)):
            if data.shape[1] != width or not np.isfinite(data).all() or np.any(np.diff(data[:,0]) <= 0):
                raise ValueError(f"Bad raw stream for development participant {person}")
            data[:,0] *= 1000
        sources.update({p.name: sha(p) for p in paths})
        if any(sources[p.name] != old["sources_sha256"][p.name] for p in paths):
            raise ValueError("Source changed since reference preparation")
        phys, annot = [list(sequence_boundaries(seq[:,person-1], durations, rate)) for rate in (1, 50)]
        spacing = np.diff(daq[:,0])
        for (clip,start,end), (_, label_start,label_end) in zip(phys, annot, strict=True):
            if clip not in MAIN:
                continue
            lo, hi = max(start,label_start)+5000, min(end,label_end)-5000
            ticks = np.arange(np.ceil((lo+500)/500)*500, hi+1, 500)
            idx, valid = support(daq[:,0], ticks, lo)
            j = np.searchsorted(js[:,0], ticks, side="right")-1
            label_valid = (j>=0) & (js[j,0]>=lo) & (ticks-js[j,0]<=250)
            target = (js[j,1:]/26225).astype(np.float32)
            full = eligible(valid, label_valid, 120)
            old_grid = [i for i in eligible(valid, label_valid, 125) if (i-124)%10 == 0]
            picked = {old_grid[k] for k in np.linspace(0, len(old_grid)-1, 4, dtype=int)}
            broad = set(range(int(full[0]), int(full[-1])+1, 10)) | picked | {int(full[-1])}
            wave = (daq[idx,1:]*SCALE+OFFSET).astype(np.float32)
            name = f"sub{person}_{clip}.npy"
            np.save(out/name, wave, allow_pickle=False)
            assets[name] = sha(out/name)
            for i in full:
                key = (person,clip,int(ticks[i]))
                is_old = i in picked
                if is_old != (key in old_keys):
                    raise ValueError(f"Historical key recovery mismatch: {key}")
                if is_old:
                    old_index = row_by_key[key]
                    if not (np.array_equal(wave[i-119:i+1], reference_wave[old_index])
                            and np.array_equal(target[i], old_now[old_index])
                            and np.array_equal(target[i+1:i+21], old_future[old_index])):
                        raise ValueError(f"Historical waveform/target mismatch: {key}")
                    recovered.add(key)
                rows.append([*key, name, int(i), bool(is_old), bool(i in broad)])
                labels.append(target[i])
                futures.append(target[i+1:i+21])
            if person in (1,10,25):
                for i in (full[0], full[-1]):
                    cutoff = ticks[i]
                    raw_end = np.searchsorted(daq[:,0], cutoff, side="right")
                    a, mask = support(daq[:raw_end,0], ticks[i-119:i+1], lo)
                    prefix = (daq[a,1:]*SCALE+OFFSET).astype(np.float32)
                    if not mask.all() or not np.array_equal(prefix, wave[i-119:i+1]):
                        raise ValueError("Removal of all future rows changed input")
                    checks.append(dict(participant=person, clip=clip, cutoff_ms=int(cutoff),
                                       removed_future_rows=int(len(daq)-raw_end), max_difference=0.0,
                                       varying_fraction=float(np.mean(prefix!=prefix[:,-1:]))))
            full_set = set(full)
            for i,tick in enumerate(ticks):
                status = ("eligible" if i in full_set else "guard_edge" if i<119 or i+20>=len(ticks)
                          else "waveform_support" if not valid[i-119:i+1].all() else "annotation_support")
                ledger.append(dict(participant=person, clip=clip, cutoff_ms=int(tick),
                                   window_start_ms=int(tick)-60000, status=status,
                                   historical=i in picked, broad=i in broad and i in full_set))
            full_set = set(full)
            # Compare historical and dense cutoffs on the same target scale.
            phase = (ticks[full]-lo)/(hi-lo)
            old_phase = (ticks[sorted(picked)]-lo)/(hi-lo)
            motion = np.abs(target[full+20]-target[full]).mean(axis=1)
            old_motion = np.abs(target[np.array(sorted(picked))+20]-target[sorted(picked)]).mean(axis=1)
            coverage.append(dict(participant=person, clip=clip, raw_recording_ms=daq[-1,0]-daq[0,0],
                                 median_daq_interval_ms=float(np.median(spacing)), max_daq_gap_ms=float(spacing.max()),
                                 start_ms=start, end_ms=end, guard_lo_ms=lo, guard_hi_ms=hi,
                                 waveform_valid=int(valid.sum()), annotation_valid=int(label_valid.sum()),
                                 invalid_waveform_frames=int((~valid).sum()), candidate_ticks=len(ticks),
                                 max_valid_sample_age_ms=float((ticks[:,None]-np.arange(499,-1,-1)-daq[idx,0])[valid].max()),
                                 full=len(full), broad=len(set(full)&broad), historical=len(picked),
                                 previous_candidate_grid=len(old_grid), first_cutoff_ms=int(ticks[full[0]]),
                                 last_cutoff_ms=int(ticks[full[-1]]), full_phase_mean=float(phase.mean()),
                                 old_phase_mean=float(old_phase.mean()), full_abs_change_mean=float(motion.mean()),
                                 old_abs_change_mean=float(old_motion.mean())))
        print("prepared",person,flush=True)
    if recovered != old_keys or len({tuple(row[:3]) for row in rows}) != len(rows) or sources != old["sources_sha256"]:
        raise ValueError("Dataset identity or historical provenance mismatch")
    np.savez(out/"labels.npz",now=np.stack(labels),future=np.stack(futures))
    json_out(out/"index.json",rows)
    json_out(out/"provenance.json",dict(source_commit=matched.revision(), source_hashes=sources,
        waveform_hashes=assets,index_sha256=sha(out/"index.json"),label_sha256=sha(out/"labels.npz"),
        frozen_scale=old["scale"], historical_preparation=str(historical),
        historical_provenance_sha256=sha(historical/"provenance.json"), sealed_access=False,
        historical_parity=len(recovered), splits={k:old["config"][k] for k in ("fit","inner","confirmation")}))
    json_out(out/"causal_checks.json",checks)
    write_csv(out/"participant_video_coverage.csv",coverage)
    write_csv(out/"causal_window_eligibility.csv",ledger)


class IndexedWaveforms:
    def __init__(self, directory, rows):
        self.rows = rows
        self.clips = {name: np.load(directory/name, mmap_mode="r") for name in {r[3] for r in rows}}

    def __getitem__(self, index):
        *_, name, tick, old, broad = self.rows[index]
        return self.clips[name][tick-119:tick+1]


def rotated_pool(pool, seed, width, epoch):
    """Randomized circular exposure visits all pool rows before repeating."""
    order = np.random.default_rng(seed).permutation(pool)
    return order[(np.arange(width) + (epoch-1)*width) % len(order)]


def score_checkpoint(path, view, rows, parts, groups, method, seed):
    model, _, _ = matched.build(seed, "case", method, None, pilot.DEVICE, None)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    results = {}
    for split in ("inner", "confirmation"):
        ids = parts[split]
        prediction, truth = pilot.collect(view, ids, "case", model)
        stats = matched.research_metrics(prediction, truth, groups[ids])
        stats["stimulus_forecast_mse"] = {name: np.square(prediction[1][mask]-truth[1][mask]).mean((0,1)).tolist()
            for name in sorted({rows[i][1] for i in ids})
            for mask in [np.array([rows[i][1]==name for i in ids])]}
        results[split] = stats
    return results


def references(view, rows, parts, groups, data, out):
    ids = np.concatenate(tuple(parts.values()))
    fit = np.arange(len(parts["fit"]))
    x = np.stack([history(view.waveforms[i][:,-1,2:3]) for i in ids])
    descriptors = np.stack([matched.waveform_features(view.waveforms[i],10)[-1] for i in ids])
    y, f = data["now"][ids], data["future"][ids]
    group = groups[ids]
    clips = np.array([rows[i][1] for i in ids])
    def score(train, held):
        lower, upper = np.quantile(descriptors[train],(.01,.99),axis=0)
        clipped = descriptors.clip(lower,upper)
        ans = {}
        for name, features in (("eda",x),("robust_waveform",clipped)):
            now = ridge(features[train],y[train],features[held],group[train],alpha=100.)
            future = ridge(features[train],f[train],features[held],group[train],alpha=100.)
            hold = np.broadcast_to(now[:,None],future.shape)
            for tag, curve in (("direct",future),("persistence",hold)):
                ans[f"{name}_{tag}"] = matched.research_metrics((now,curve),(y[held],f[held]),group[held])
        mean = (np.broadcast_to(y[train].mean(0),y[held].shape),
                np.broadcast_to(f[train].mean(0),f[held].shape))
        ans["train_mean"] = matched.research_metrics(mean,(y[held],f[held]),group[held])
        return ans
    fixed = {}
    for split,start in (("inner",len(fit)),("confirmation",len(fit)+len(parts["inner"]))):
        held = np.arange(start,start+len(parts[split]))
        fixed[split] = score(fit,held)
    json_out(out/"baselines.json",fixed)
    crossed = {}
    held = np.arange(len(fit)+len(parts["inner"]),len(ids))
    for clip in sorted(MAIN):
        crossed[clip] = score(fit[clips[fit]!=clip],held[clips[held]==clip])
    json_out(out/"crossed_baselines.json",crossed)


def execute(args):
    torch.set_num_threads(1)
    directory = args.prepared
    prov = json.loads((directory/"provenance.json").read_text())
    rows = json.loads((directory/"index.json").read_text())
    with np.load(directory/"labels.npz",allow_pickle=False) as data:
        labels = dict(data)
    groups = np.array([row[0] for row in rows])
    old = np.array([row[-2] for row in rows])
    broad = np.array([row[-1] for row in rows])
    parts = {split: np.flatnonzero(np.isin(groups, cohort)&(broad if split=="fit" else old))
             for split,cohort in prov["splits"].items()}
    reference_fit = np.flatnonzero(np.isin(groups,prov["splits"]["fit"])&old)
    view = matched.View(IndexedWaveforms(directory,rows),labels,prov["frozen_scale"],False)
    if args.stage=="baselines":
        references(view,rows,parts,groups,labels,args.out)
        return
    if not torch.cuda.is_available():
        raise ValueError("GPU allocation required")
    deadline = time.monotonic()+args.minutes*60
    json_out(args.out/"run.json",dict(source_commit=matched.revision(), prepared=str(directory),
        provenance_sha256=sha(directory/"provenance.json"), fit_pool=len(parts["fit"]),
        epochs=args.epochs, seed=args.seed, method=args.method, torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0), training_windows_per_epoch=480,
        scale_source="historical frozen fit-participant scaler", train_curve_reference_windows=len(reference_fit)))
    if args.reference:
        old_dir = args.reference
        ckpt = old_dir/"best.pt"
        selection = json.loads((old_dir/"selection.json").read_text())
        if sha(ckpt)!=selection["checkpoint_sha256"]:
            raise ValueError("Historical checkpoint hash mismatch")
        json_out(args.out/"historical.json",score_checkpoint(ckpt,view,rows,parts,groups,args.method,args.seed))
        json_out(args.out/"historical_checkpoint.json",dict(path=str(ckpt),**selection))
    arm = args.out/"broad"
    pool = parts["fit"]
    if len(pool)<480:
        raise ValueError("Broad pool is smaller than matched exposure")
    schedule = partial(rotated_pool,pool,args.seed,480)
    fit_visits = np.concatenate([schedule(epoch) for epoch in range(1,args.epochs+1)])
    json_out(args.out/"exposure.json",dict(distinct_windows=len(set(map(int,fit_visits))),
        scheduled_visits=len(fit_visits), planned_optimizer_updates=len(fit_visits)//8,
        windows_each_epoch=[list(map(int,schedule(ep))) for ep in range(1,args.epochs+1)]))
    pilot.fit("case",args.method,"direct",view,view,reference_fit,parts["inner"],
              groups[reference_fit],groups[parts["inner"]],args.epochs,arm,
              seed=args.seed,deadline=deadline,metric_fn=detailed_metrics,
              model_optimizer_fn=partial(matched.build,args.seed),fit_rows_for_epoch=schedule,
              archive_epoch_weights=args.fixed_checkpoints)
    selected = arm/"best.pt"
    result = json.loads((arm/"selection.json").read_text())
    if sha(selected)!=result["checkpoint_sha256"]:
        raise ValueError("New checkpoint hash mismatch")
    json_out(args.out/"broad_checkpoint.json",dict(path=str(selected),**result))
    json_out(args.out/"broad.json",score_checkpoint(selected,view,rows,parts,groups,args.method,args.seed))
    for epoch in args.fixed_checkpoints:
        weights = arm/f"model_{epoch:02d}.pt"
        tag = f"fixed_{epoch:02d}"
        json_out(args.out/f"{tag}_checkpoint.json",dict(path=str(weights),epoch=epoch,
                 checkpoint_sha256=sha(weights),distinct_windows=len(set(map(int,fit_visits[:480*epoch])))))
        json_out(args.out/f"{tag}.json",score_checkpoint(weights,view,rows,parts,groups,args.method,args.seed))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","baselines","train"))
    for arg in ("raw","historical","out"):
        parser.add_argument(f"--{arg}",type=Path,required=arg=="out")
    parser.add_argument("--prepared",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--method",choices=("b1","b2","b3","qsal"),default="b2")
    parser.add_argument("--epochs",type=int,default=9)
    parser.add_argument("--minutes",type=float,default=25)
    parser.add_argument("--fixed-checkpoints", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if any(epoch < 1 or epoch > args.epochs for epoch in args.fixed_checkpoints):
        parser.error("--fixed-checkpoints must lie within the completed epoch range")
    args.out.mkdir()
    if args.stage=="prepare":
        prepare(args.raw.resolve(strict=True),args.historical,args.out)
    else:
        execute(args)


if __name__ == "__main__":
    main()
