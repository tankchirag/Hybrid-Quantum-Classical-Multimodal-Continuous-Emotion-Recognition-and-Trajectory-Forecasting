import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from datasets.preprocessing.case_causal import (
    CHANNELS, VERSION, fit_training_scaler, normalize_frames, past_only_frames,
)
from datasets.preprocessing.subject_normalizer import SubjectNormalizer
from datasets.wrappers.case_causal_dataset import CaseCausalDataset
from tools.case_causal.build import build, read_acquisition


def frames(times, values, ticks, start=0, end=5000, age=2):
    return past_only_frames(times, values, ticks, start_ms=start, end_ms=end, max_age_ms=age)


def values(times):
    return np.asarray(times)[:, None] * np.arange(1, 9)[None, :] / 500


def normalize(data, scaler, method="train_fitted_fixed", minimum=2):
    return normalize_frames(data, scaler, method=method, epsilon=1e-6, prefix_min_count=minimum)


def test_cutoff_gap_uses_past_support_and_rejects_stale_frames():
    times = np.delete(np.arange(1002), 500)
    first = frames(times, values(times), [500, 1000])
    changed = values(times)
    changed[times > 500] += 100
    second = frames(times, changed, [500, 1000])
    truncated = frames(times[times < 501], changed[times < 501], [500])
    np.testing.assert_array_equal(first.values[0], second.values[0])
    np.testing.assert_array_equal(first.values[0], truncated.values[0])
    assert first.latest_support_ms[0] == 499
    assert not frames(times, changed, [500], age=0).valid[0]


def test_no_cross_video_boundary_or_extrapolation():
    times = np.arange(2001)
    x = values(times)
    later = frames(times, x, [1000, 1500], start=1000, end=2000)
    assert later.valid.tolist() == [False, True]
    earlier = frames(times, x, [500, 1000], start=0, end=1000)
    assert earlier.valid.tolist() == [True, False]
    x[times < 1000] += 999
    np.testing.assert_array_equal(later.values, frames(times, x, [1000, 1500], start=1000, end=2000).values)
    assert not frames([1100], values([1100]), [500]).valid[0]


def test_train_only_fitting_and_prospective_normalization():
    times = np.arange(2002)
    raw = values(times)
    ticks = [500, 1000, 1500, 2000]
    train = frames(times, raw, ticks)
    scaler = fit_training_scaler([6, 7], [1], [(6, train), (7, train)])
    assert scaler.fitted_subjects == (6, 7)
    assert scaler.count == 8
    expected = np.tile(train.values[:, :, -1], (2, 1))
    np.testing.assert_allclose(scaler.mean, expected.mean(axis=0))
    np.testing.assert_allclose(scaler.sd, expected.std(axis=0, ddof=1))
    with pytest.raises(ValueError, match="non-training"):
        fit_training_scaler([6], [1], [(6, train), (1, train)])
    with pytest.raises(ValueError, match="overlap"):
        fit_training_scaler([6], [6], [])
    state = vars(scaler).copy()
    changed = raw.copy()
    changed[times > 1000] *= 3
    for method in ("train_fitted_fixed", "causal_prefix"):
        baseline = normalize(train, scaler, method)
        perturbed = normalize(frames(times, changed, ticks), scaler, method)
        truncated = normalize(frames(times[:1001], changed[:1001], ticks[:2]), scaler, method)
        np.testing.assert_array_equal(baseline[:2], perturbed[:2])
        np.testing.assert_array_equal(baseline[:2], truncated)
        assert not np.array_equal(baseline[2:], perturbed[2:])
    prefix = normalize(train, scaler, "causal_prefix")
    np.testing.assert_array_equal(prefix[0], normalize(train, scaler)[0])
    np.testing.assert_allclose(prefix[1, :, -1], np.sqrt(0.5))
    assert vars(scaler) == state


def test_legacy_full_record_is_explicit_and_still_uses_entire_record():
    original = pd.DataFrame(values([500, 1000, 1500]), columns=CHANNELS)
    changed = original.copy()
    changed.iloc[-1] += 10
    legacy = SubjectNormalizer()
    expected = (original - original.mean()) / (original.std() + legacy.epsilon)
    pd.testing.assert_frame_equal(legacy.normalize(original), expected)
    assert not legacy.normalize(original).iloc[:2].equals(legacy.normalize(changed).iloc[:2])


@pytest.fixture
def inputs(tmp_path):
    raw = tmp_path / "raw"
    legacy = tmp_path / "legacy"
    for folder in (raw / "physiological", legacy / "processed/samples", legacy / "processed_v2/sequences"):
        folder.mkdir(parents=True)
    t = np.arange(61_001)
    ticks = np.arange(500, 60_501, 500)
    history = np.arange(3 * 120 * 2, dtype=np.float32).reshape(3, 120, 2) / 1000
    future = np.arange(3 * 20 * 2, dtype=np.float32).reshape(3, 20, 2) / 100
    for subject in (1, 6):
        voltage = 2.8 + t[:, None] / 61000 + np.arange(8) / 100 + subject / 10
        pd.DataFrame(np.column_stack((t / 1000, voltage))).to_csv(
            raw / "physiological" / f"sub{subject}_DAQ.txt",
            index=False, header=False, sep="\t",
        )
        name = f"sub_{subject:02d}_vid_01.npz"
        np.savez(legacy / "processed/samples" / name, subject_id=subject, video_id=1,
                 label_history=history, y=future)
        np.savez(legacy / "processed_v2/sequences" / name, subject_id=subject, video_id=1,
                 v1_frame_index_offset=1, timestamps_ms=ticks)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "version": VERSION, "fold": "synthetic", "train_subjects": [6], "validation_subjects": [1],
        "normalization": "train_fitted_fixed", "max_sample_age_ms": 2,
        "epsilon": 1e-6, "prefix_min_count": 20,
    }))
    acquisition = tmp_path / "acquisition.json"
    acquisition.write_text(json.dumps([
        {"subject_id": subject, "video_id": 1, "start_ms": 0, "end_ms": 61_001}
        for subject in (1, 6)
    ]))
    return config, acquisition, raw, legacy, history, future


@pytest.mark.parametrize("method", ["train_fitted_fixed", "causal_prefix"])
def test_builder_loader_alignment_targets_and_heldout_invariance(inputs, tmp_path, method):
    config, acquisition, raw, legacy, history, future = inputs
    cfg = yaml.safe_load(config.read_text())
    cfg["normalization"] = method
    config.write_text(yaml.safe_dump(cfg))
    output = build(config, acquisition, raw, legacy, tmp_path / "out")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["scaler"]["fitted_subjects"] == [6]
    assert manifest["scaler"]["count"] == 121
    assert manifest["scaler"]["fit_endpoint_counts"] == {"sub_06_vid_01.npz": 121}
    manifest_hash = hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest()
    scalar = CaseCausalDataset(output, "validation", "v1", expected_manifest_sha256=manifest_hash)
    wave = CaseCausalDataset(output, "validation", "v2")
    assert len(scalar) == len(wave) == 2
    for i, (s, w) in enumerate(zip(scalar, wave), 1):
        for name in CHANNELS:
            assert s["modalities"][name].shape == (120, 1)
            assert w["modalities"][name].shape == (120, 500)
            np.testing.assert_array_equal(s["modalities"][name][:, 0], w["modalities"][name][:, -1])
        assert w["continuous_labels"] == {}
        assert w["metadata"]["v1_window_start"] == i
        assert w["metadata"]["cutoff_ms"] == 59_500 + i * 500
        np.testing.assert_array_equal(w["forecast_targets"]["continuous"]["arousal"], future[i, :, 1])
        assert w["recognition_targets"]["continuous"]["valence"].item() == history[i, -1, 0]

    # Modify only synthetic held-out raw data after the first window cutoff.
    path = raw / "physiological/sub1_DAQ.txt"
    data = pd.read_csv(path, sep="\t", header=None)
    data.loc[data[0] > 60, 1] += 1
    data.to_csv(path, sep="\t", header=False, index=False)
    variant = build(config, acquisition, raw, legacy, tmp_path / "variant")
    variant_manifest = json.loads((variant / "manifest.json").read_text())
    assert variant_manifest["scaler"] == manifest["scaler"]
    altered = CaseCausalDataset(variant, "validation", "v2")
    for name in CHANNELS:
        np.testing.assert_array_equal(altered[0]["modalities"][name], wave[0]["modalities"][name])
    assert not np.array_equal(altered[1]["modalities"]["ecg"], wave[1]["modalities"]["ecg"])
    with pytest.raises(FileExistsError):
        build(config, acquisition, raw, legacy, tmp_path / "out")
    with pytest.raises(ValueError, match="manifest digest"):
        CaseCausalDataset(output, "validation", "v1", expected_manifest_sha256="wrong")
    with pytest.raises(ValueError, match="sequences? digest"):
        payload = output / "sub_01_vid_01.npz"
        with payload.open("ab") as stream:
            stream.write(b"altered synthetic artifact")
        CaseCausalDataset(output, "validation", "v1")[0]


def test_causal_artifacts_feed_existing_case_models_on_cpu(inputs, tmp_path):
    import torch

    from datasets.loaders.collate import collate
    from models.wrappers.case_v2_b2 import CaseV2B2
    from training.base_training_script import to_namespace
    from training.train_case_b2_fixed_no_history import FixedNoHistoryB2, build_ablation_config

    config, acquisition, raw, legacy, *_ = inputs
    output = build(config, acquisition, raw, legacy, tmp_path / "out")
    model_config = build_ablation_config()
    for representation, model_type in (("v1", FixedNoHistoryB2), ("v2", CaseV2B2)):
        dataset = CaseCausalDataset(output, "validation", representation)
        model = model_type(to_namespace(model_config)).eval()
        assert not model.history_enabled
        with torch.inference_mode():
            predictions = model(collate([dataset[0]]))
        for task, shape in (("recognition", (1,)), ("forecasting", (1, 20))):
            for channel in ("valence", "arousal"):
                values = predictions[task]["continuous"][channel]
                assert values.shape == shape and torch.isfinite(values).all()


@pytest.mark.parametrize("subject", range(26, 31))
def test_sealed_ids_fail_before_accessing_sources(inputs, tmp_path, subject):
    config, acquisition, raw, legacy, _, _ = inputs
    cfg = yaml.safe_load(config.read_text())
    rows = json.loads(acquisition.read_text())
    acquisition.write_text(json.dumps(rows + [{"subject_id": subject, "video_id": 1}]))
    with pytest.raises(ValueError, match="sealed"):
        read_acquisition(acquisition, cfg)
    cfg["train_subjects"].append(subject)
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="development subjects"):
        build(config, acquisition, tmp_path / "nonexistent", legacy, tmp_path / "no-output")
    assert not (tmp_path / "no-output").exists()


def test_acquisition_manifest_rejects_overlapping_videos(inputs):
    config, acquisition, *_ = inputs
    rows = json.loads(acquisition.read_text())
    rows.append({"subject_id": 1, "video_id": 2, "start_ms": 2000, "end_ms": 3000})
    acquisition.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Overlapping"):
        read_acquisition(acquisition, yaml.safe_load(config.read_text()))


def test_degenerate_training_statistics_and_missing_raw_support():
    t = np.arange(1501)
    raw = np.full((len(t), 8), 3.25)
    valid = frames(t, raw, [500, 1000, 1500])
    scaler = fit_training_scaler([6], [1], [(6, valid)])
    assert scaler.sd == (0,) * 8
    for method in ("train_fitted_fixed", "causal_prefix"):
        np.testing.assert_array_equal(normalize(valid, scaler, method), 0)
    raw[500, 2] = np.nan
    missing = frames(t, raw, [500, 1000, 1500])
    assert missing.valid.tolist() == [False, True, True]
    assert np.isnan(missing.latest_support_ms[0])
    np.testing.assert_array_equal(missing.values[0], 0)


@pytest.mark.parametrize("timestamps", [[0, 0, 500], [0, 501, 500], [0, np.nan, 500]])
def test_raw_timestamps_must_be_strictly_increasing_and_finite(timestamps):
    with pytest.raises(ValueError, match="strictly increasing"):
        frames(timestamps, values(timestamps), [500])


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("train_subjects", 6, "subject lists"),
        ("train_subjects", [[6]], "development subjects"),
        ("normalization", ["causal_prefix"], "normalization"),
        ("epsilon", True, "sample age"),
        ("max_sample_age_ms", "10", "sample age"),
        ("prefix_min_count", 1, "prefix_min_count"),
    ],
)
def test_malformed_config_rejected(field, value, error):
    from tools.case_causal.build import parse_config

    config = {
        "version": VERSION, "fold": "synthetic", "train_subjects": [6],
        "validation_subjects": [1], "normalization": "train_fitted_fixed",
        "prefix_min_count": 20, "epsilon": 1e-6, "max_sample_age_ms": 10,
    }
    config[field] = value
    with pytest.raises(ValueError, match=error):
        parse_config(yaml.safe_dump(config))


@pytest.mark.parametrize("payload", ["{}", "[]", '["not a record"]', '[{"subject_id": 6}]'])
def test_malformed_acquisition_rejected(payload):
    from tools.case_causal.build import parse_acquisition

    with pytest.raises(ValueError, match="acquisition"):
        parse_acquisition(payload, {"train_subjects": [6], "validation_subjects": [1]})


def test_loader_rejects_nonfinite_scaler_provenance(inputs, tmp_path):
    config, acquisition, raw, legacy, *_ = inputs
    output = build(config, acquisition, raw, legacy, tmp_path / "out")
    path = output / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["scaler"]["sd"][0] = float("nan")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="scaler provenance"):
        CaseCausalDataset(output, "validation", "v2")
