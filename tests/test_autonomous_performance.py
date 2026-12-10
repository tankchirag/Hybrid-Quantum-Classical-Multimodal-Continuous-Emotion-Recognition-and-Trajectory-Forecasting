import numpy as np

from tools.diagnostics.autonomous_performance import phase_design, residual_model, shuffled_observations


def test_shuffle_keeps_observed_value_multiset_and_missing_locations():
    vals = np.arange(60).reshape(2, 10, 3)
    mask = np.array([[True] * 8 + [False] * 2, [False] * 2 + [True] * 8])
    vals[~mask] = 0
    out = shuffled_observations(vals, mask, 7)
    assert np.array_equal(out[~mask], vals[~mask])
    assert np.array_equal(np.sort(out, axis=1), np.sort(vals, axis=1))
    assert not np.array_equal(out, vals)


def test_unseen_clip_has_no_clip_id_feature():
    design = phase_design(np.array(["scary-1", "scary-2"]), np.array([60., 60.]), ["scary-1"], 120)
    assert np.array_equal(design[0, :-2], design[1, :-2])
    np.testing.assert_array_equal(design[:, -2:], [[1., .5], [0., 0.]])


def test_no_residual_information_reduces_to_schedule_only():
    phase = np.arange(20).reshape(-1, 1)
    groups = np.repeat(np.arange(4), 5)
    y = phase * .2 + .3
    physiology = np.ones_like(phase)
    a = residual_model(phase, phase[:5], physiology, physiology[:5], y, groups, 100)
    from tools.diagnostics.omg_expressive_information import ridge
    np.testing.assert_allclose(a, ridge(phase, y, phase[:5], groups, alpha=100))


def test_feature_bounds_depend_on_fit_values_only():
    from tools.diagnostics.autonomous_case_extrapolation import fit_clip

    fit = np.arange(10).reshape(-1, 1)
    held = np.array([[-100], [5], [1000]])
    clipped_fit, clipped_held, exceeded = fit_clip(fit, held, [.1, .9])
    np.testing.assert_allclose(clipped_held[:, 0], [.9, 5, 8.1])
    np.testing.assert_allclose(clipped_fit[[0, -1], 0], [.9, 8.1])
    np.testing.assert_array_equal(exceeded[:, 0], [True, False, True])


def test_breadth_probe_matches_exact_count_with_no_duplicate_windows():
    from tools.diagnostics.autonomous_omg_breadth import balanced_rows

    groups = np.repeat(np.arange(4), 6)
    pool = np.arange(len(groups))
    a = balanced_rows(pool, groups, [1, 0], 10)
    b = balanced_rows(pool, groups, [1, 0, 3, 2], 10)
    assert len(set(a)) == len(set(b)) == 10
    assert len(set(groups[a])) == 2
    assert len(set(groups[b])) == 4
