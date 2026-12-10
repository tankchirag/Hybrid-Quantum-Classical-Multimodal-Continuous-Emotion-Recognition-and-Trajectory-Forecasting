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
                                       removed_future_rows=len(daq)-raw_end, max_difference=0.0,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare",))
    for arg in ("raw","historical","out"):
        parser.add_argument(f"--{arg}",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir()
    prepare(args.raw.resolve(strict=True),args.historical,args.out)


if __name__ == "__main__":
    main()
