import numpy as np
import pytest
import torch

from datasets.loaders.collate import collate
from training.case_v2_causal_h0_h2 import View, build, crossfit, predicted_history, waveform_features
from training.convergence_pilot import predict


def test_history_uses_previous_tick_and_local_waveform_only():
    rng = np.random.default_rng(42)
    wave = rng.normal(size=(120, 500, 8))
    features = waveform_features(wave, 10)
    coefficients = rng.normal(size=(32, 2))
    original = predicted_history(features, np.zeros(2), coefficients, 120)
    wave[50:] += 1000
    perturbed = predicted_history(waveform_features(wave, 10), np.zeros(2), coefficients, 120)
    np.testing.assert_array_equal(original[:51], perturbed[:51])
    np.testing.assert_array_equal(original[:10], 0)
    np.testing.assert_allclose(original[-1], features[-2] @ coefficients, rtol=1e-6)


@pytest.mark.parametrize("clip_quantiles", (None, (.01, .99)))
def test_out_of_subject_history_ignores_scoring_labels(clip_quantiles):
    rng = np.random.default_rng(42)
    groups = np.arange(1, 26)
    features = rng.normal(size=(25, 111, 32))
    labels = rng.normal(size=(25, 2))
    config = {"fit": list(range(11, 26)), "inner": list(range(6, 11)),
              "confirmation": list(range(1, 6)), "ridge_alpha": 100}
    original, _, _, models = crossfit(features, labels, groups, config, clip_quantiles=clip_quantiles)
    held_labels = labels.copy()
    held_labels[:10] += 1000
    changed, _, _, _ = crossfit(features, held_labels, groups, config, clip_quantiles=clip_quantiles)
    np.testing.assert_array_equal(original, changed)
    labels[10:13] += 1000
    changed, _, _, _ = crossfit(features, labels, groups, config, clip_quantiles=clip_quantiles)
    np.testing.assert_array_equal(original[10:13], changed[10:13])
    for model in models:
        assert not set(model["fit_groups"]) & set(model["excluded_prediction_groups"])


@pytest.mark.parametrize("method", ("b1", "b2", "b3", "qsal"))
def test_model_only_reads_waveform_and_predicted_history(method):
    rng = np.random.default_rng(42)
    wave = rng.normal(size=(1, 120, 500, 8)).astype(np.float32)
    data = {"predicted": np.ones((1, 120, 2), np.float32), "now": np.zeros((1, 2), np.float32),
            "future": np.zeros((1, 20, 2), np.float32)}
    model, _, _ = build(42, "case", method, None, torch.device("cpu"), None)
    model.eval()
    h0 = View(wave, data, [np.zeros(8), np.ones(8)], False)
    h2 = View(wave, data, [np.zeros(8), np.ones(8)], True)
    a, b = [collate([view[0]]) for view in (h0, h2)]
    torch.testing.assert_close(a["modalities"]["ecg"][..., :500], b["modalities"]["ecg"][..., :500])
    with torch.inference_mode():
        previous = predict(model, b)
        data["now"] += 17
        data["future"] += 21
        current = predict(model, collate([h2[0]]))
        for before, after in zip(previous, current, strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert not torch.equal(previous[0], predict(model, a)[0])
