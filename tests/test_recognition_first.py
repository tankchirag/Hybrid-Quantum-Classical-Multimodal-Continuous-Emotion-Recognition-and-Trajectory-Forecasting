import numpy as np
import pytest

from tools.diagnostics.recognition_first import blend, crossfit_states, modality_predict, state_forecast


def test_reliability_blend_reduces_the_weight_of_limited_coverage():
    pred = np.array([[[0., 0.], [1., 1.], [1., 1.]]])
    cover = np.array([[.5, 1., 1.]])
    bias = np.zeros((3, 2))
    prec = np.ones((3, 2))
    np.testing.assert_allclose(blend(pred, cover, bias, prec, False), [[2/3, 2/3]])
    np.testing.assert_allclose(blend(pred, cover, bias, prec, True), [[.8, .8]])


def test_nested_state_generation_excludes_prediction_source_targets():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(12), 2)
    pools = [rng.normal(size=(24, 4)) for _ in range(3)]
    y = rng.normal(size=(24, 2))
    cover = np.ones((24, 3))
    fit, held = np.arange(18), np.arange(18, 24)
    plan = {"modality_alpha": 10, "crossfit_folds": 3, "precision_mse_floor": .001}
    a, b, _, _ = crossfit_states(pools, cover, y, groups, fit, held, 13, plan)
    altered = y.copy()
    altered[held] += 1000
    c, d, _, _ = crossfit_states(pools, cover, altered, groups, fit, held, 13, plan)
    for k in a:
        np.testing.assert_array_equal(a[k], c[k])
        np.testing.assert_array_equal(b[k], d[k])
    altered[:2] += 1000
    e, _, _, _ = crossfit_states(pools, cover, altered, groups, fit, held, 13, plan)
    for k in a:
        np.testing.assert_array_equal(a[k][:2], e[k][:2])
    with pytest.raises(ValueError, match="disjoint"):
        modality_predict(pools, y, groups, fit, np.array([1, 21]), 10)


def test_state_dynamics_is_identity_on_persistent_training_target():
    states = np.arange(12).reshape(6, 2) / 20
    future = np.repeat(states[:, None], 3, axis=1)
    estimate = state_forecast(states, future, states[:2], np.arange(6), 1000)
    np.testing.assert_array_equal(estimate, future[:2])


def test_centered_forecast_preserves_within_future_change_and_decomposes_mse():
    from tools.diagnostics.recognition_shape import center_shape, error_terms

    state = np.array([[.2, -.3], [.1, -.4]])
    raw = np.arange(12).reshape(2, 3, 2) / 10
    recentered = center_shape(state, raw)
    np.testing.assert_allclose(recentered.mean(1), state)
    np.testing.assert_allclose(np.diff(recentered, axis=1), np.diff(raw, axis=1))
    mean, shape = error_terms(recentered, raw)
    np.testing.assert_allclose(mean + shape, ((recentered - raw) ** 2).mean(1))
