import csv
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from datasets.preprocessing.case_causal import CHANNELS, VERSION
from tools.case_causal.generalization import paired_group_interval
from tools.case_causal.information import (
    Observations, align_predictions, baselines, digest, evaluate, hold, manifest_groups,
)


def observations(subjects):
    n = len(subjects)
    keys = np.column_stack((subjects, np.ones(n, int), np.arange(n) + 1, np.arange(n)*500+60000))
    features = np.arange(n, dtype=float)[:, None]
    now = np.repeat(features, 2, axis=1)
    future = hold(now).copy()
    return Observations(keys, features, features[:,0], now, future, "synthetic_causal")


def test_baseline_validation_targets_are_oracle_only():
    train, val = observations([6, 6, 7]), observations([1, 1, 2])
    initial = baselines(train, val)
    val.current[:] += 1000
    val.future[:] -= 3000
    changed = baselines(train, val)
    for name in initial:
        if name.startswith("oracle"):
            assert initial[name][0] is None
            assert not np.array_equal(initial[name][1], changed[name][1])
        else:
            for a, b in zip(initial[name], changed[name]):
                np.testing.assert_array_equal(a, b)
    train.keys[0,0] = 1
    with pytest.raises(ValueError, match="splits"):
        baselines(train, val)


def test_alignment_and_first_future_step_convention():
    data = observations([1, 2])
    future = data.future + np.arange(20)[None,:,None]
    rec, pred = align_predictions(data.keys, data.keys[::-1], data.current[::-1], future[::-1])
    np.testing.assert_array_equal(pred, future)
    corrupt = data.keys.copy()
    corrupt[0,-1] += 500
    with pytest.raises(ValueError, match="misaligned"):
        align_predictions(data.keys, corrupt, rec, pred)
    _, horizons, _ = evaluate(data, {"trend": (rec, pred)})
    assert not any(row["task"] == "first_future_displacement" and row["step"] == 1 for row in horizons)
    row = next(r for r in horizons if (r["task"], r["step"]) == ("current_anchor_displacement", 20))
    assert row["mse"] == 19**2 and row["skill_vs_zero_change"] is None


def test_pooled_macro_and_degenerate_groups():
    data = observations([1, 1, 1, 2])
    data.current[:] = 0
    data.future[:] = 0
    rec = data.current.copy()
    rec[-1] = 2
    rows, _, groups = evaluate(data, {"candidate": (rec, hold(rec)), "zero": (data.current, data.future)})
    row = next(r for r in rows if (r["method"],r["channel"],r["task"]) == ("candidate", "valence", "recognition"))
    assert row["mse"] == 1 and row["macro_mse"] == 2 and row["macro_ccc_defined_subjects"] == 1
    assert row["pcc"] is None
    paired = paired_group_interval(groups, "candidate", "zero", "recognition", "valence")
    assert paired["groups"] == 2 and paired["macro_mse_difference"] == 2


def test_sealed_manifest_rejected_before_sources_are_accessed(tmp_path):
    path = tmp_path / "processed_v2/manifests/fold1_train.csv"
    path.parent.mkdir(parents=True)
    path.write_text("subject_id,video_id,v1_window_start\n26,1,1\n")
    with pytest.raises(ValueError, match="Fold 1"):
        manifest_groups(tmp_path, "train")


def test_four_arm_preflight_on_versioned_synthetic_payloads(tmp_path, monkeypatch):
    from training.case_causal_matched_b2 import preflight
    project = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(project)
    v1, v2, causal = (tmp_path / name for name in ("v1", "v2", "causal") )
    for folder in (v1/"samples", v1/"manifests", v2/"processed/samples", v2/"processed_v2/sequences",
                   v2/"processed_v2/manifests", causal):
        folder.mkdir(parents=True)
    entries = []
    w = np.zeros((120, 8, 500), dtype=np.float32)
    x = np.zeros((2, 120, 8), dtype=np.float32)
    history = np.zeros((2, 120, 2), dtype=np.float32)
    future = np.zeros((2, 20, 2), dtype=np.float32)
    ticks = np.arange(1,121)*500
    for split, subjects in (("train", range(6,26)), ("validation", range(1,6))):
        rows = []
        for s in subjects:
            name = f"sub_{s:02d}_vid_01.npz"
            scalar = v1/"samples"/name
            linked = v2/"processed/samples"/name
            timing = v2/"processed_v2/sequences"/name
            prospective = causal/name
            np.savez_compressed(scalar, X=x, label_history=history, y=future, subject_id=s, video_id=1)
            linked.write_bytes(scalar.read_bytes())
            np.savez_compressed(timing, timestamps_ms=ticks, physiology=w, subject_id=s, video_id=1,
                                v1_frame_index_offset=1, channel_names=CHANNELS)
            np.savez_compressed(prospective, waveform=w, timestamps_ms=ticks, latest_support_ms=ticks,
                                valid=np.ones(120, bool), starts=[1], label_history=history[1:], y=future[1:])
            entries.append(dict(subject_id=s, video_id=1, split=split, start_ms=0, end_ms=60500,
                                file=name, windows=1, candidate_windows=1, sha256=digest(prospective),
                                legacy_targets_sha256=digest(linked), legacy_timing_sha256=digest(timing)))
            rows.append(dict(subject_id=s, video_id=1, v1_window_start=1, frame_start=0, split=split,
                             observation_steps=120, forecast_steps=20, sequence_path=name, v1_target_path=name))
        with (v2/"processed_v2/manifests"/f"fold1_{split}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (v1/"manifests"/f"{split}_manifest.csv").touch()
    manifest = causal/"manifest.json"
    manifest.write_text(json.dumps({
        "config": {"version": VERSION, "normalization": "train_fitted_fixed", "max_sample_age_ms": 10,
                   "train_subjects": list(range(6,26)), "validation_subjects": list(range(1,6))},
        "channels": CHANNELS, "sequences": entries,
        "scaler": {"fitted_subjects": list(range(6,26)), "count": 2400, "ddof": 1,
                   "mean": [0]*8, "sd": [1]*8},
    }))
    args = Namespace(config=project/"configs/experiments/case_causal_matched_b2_v1.yaml",
                     v1_fold=v1, v2_root=v2, causal_root=causal, seed=42)
    _, _, _, report = preflight(args)
    assert report["status"] == "four_arm_preflight_pass"
    assert report["splits"]["validation"]["matched_windows"] == 5
    assert report["causal_manifest_sha256"] == digest(manifest)
    assert report["arms"]["causal_v1"]["trainable_parameters"] == report["arms"]["offline_v1"]["trainable_parameters"]
    assert report["arms"]["causal_v2"]["trainable_parameters"] == report["arms"]["offline_v2"]["trainable_parameters"]
    with (v2/"processed/samples/sub_01_vid_01.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="historical payloads"):
        preflight(args)


def test_missing_recording_inventory_is_read_only(tmp_path, monkeypatch):
    from tools.case_causal import acquisition_audit

    marker = tmp_path / "manifest.csv"
    marker.write_text("synthetic")
    monkeypatch.setattr(acquisition_audit, "manifest_groups", lambda root, split: (marker, {(1, 1): [1]}))
    missing = tmp_path / "missing_raw"
    result = acquisition_audit.inventory(tmp_path, [missing], None)
    assert result["status"] == "blocked" and not result["raw_recordings_opened"]
    assert result["candidate_raw_locations"][0]["development_daq_paths_present"] == 0
    assert not missing.exists()
