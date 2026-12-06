import numpy as np
import pytest

from tools.diagnostics.omg_expressive_grouped_pilot import group_folds
from tools.diagnostics.omg_expressive_information import (
    MODS, Split, feature_blocks, metric, probes, score, transition_summary, utterance_owners,
    verify_partitions,
)


def toy(sources, *, seed=1):
    rng = np.random.default_rng(seed)
    n = len(sources)
    feats = {m: rng.normal(size=(n, 3)) for m in MODS}
    now = rng.normal(size=(n, 2))
    owners = np.zeros((n, 20), int)
    owners[0, 10:] = 1
    return Split([(s, "sequence", i, 5.) for i, s in enumerate(sources)], np.array(sources),
                 now, np.repeat(now[:, None], 10, axis=1), owners, feats, feats,
                 np.ones((n, 3, 10), bool))


def test_utterance_owner_right_closed_and_gap_rejection():
    utterances = [{"start": 0., "end": 1.}, {"start": 1., "end": 3.}]
    np.testing.assert_array_equal(utterance_owners(np.array([[.5, 1., 1.5]]), utterances), [[0, 0, 1]])
    with pytest.raises(ValueError, match="ownership"):
        utterance_owners(np.array([[0.]]), utterances)
    with pytest.raises(ValueError, match="ownership"):
        utterance_owners(np.array([[.5]]), utterances + [{"start": 0., "end": 1.}])


def test_constant_future_label_and_boundary_are_distinct():
    motifs = transition_summary(toy(["source", "other"]))
    assert motifs["constant_future_va"] == 2
    assert motifs["single_utterance_cutoff_and_future"] == 1
    assert motifs["single_utterance_future_only"] == 2
    assert motifs["constant_va_despite_boundary_after_cutoff"] == 1
    assert motifs["by_horizon"][0]["different_va_from_cutoff"] == 0


def test_feature_blocks_require_mask_and_use_only_observed_points():
    x = np.arange(10., dtype=float).reshape(1, 10, 1)
    mask = np.array([[False]*5+[True]*5])
    x[~mask] = 0
    mean, trend = feature_blocks(x, mask)
    np.testing.assert_array_equal(mean, [[7]])
    np.testing.assert_array_equal(trend, [[7]])
    x[0, 0] = 10
    with pytest.raises(ValueError, match="missing"):
        feature_blocks(x, mask)


@pytest.mark.parametrize("partition", ["test", "held_out", "train"])
def test_split_manifest_rejects_nondev_and_cross_source(partition):
    rows = [{"partition": partition, "source_id": "s", "sequence_id": "a"},
            {"partition": "validation", "source_id": "s", "sequence_id": "b"}]
    with pytest.raises(ValueError, match="Nondevelopment|overlap"):
        verify_partitions(rows)


def test_no_validation_va_leakage_to_deployable_predictors():
    train = toy(["T0", "T1", "T1"])
    val = toy(["V0", "V1"])
    before = probes(train, val)
    val.future[:] = 99
    val.rec[:] = -99
    after = probes(train, val)
    for name in before:
        if name.startswith("oracle"):
            assert before[name][0] is None
            assert not np.array_equal(before[name][1], after[name][1])
        else:
            for a, b in zip(before[name], after[name]):
                np.testing.assert_array_equal(a, b)


def test_source_macro_and_degenerate_zero_change_metrics():
    data = toy(["A", "A", "A", "B"])
    data.rec[:] = data.future[:] = 0
    f = data.future.copy()
    f[-1] = 2
    pooled, horizons, _, strata = score(data, {"probe": (np.zeros_like(data.rec), f)})
    row = next(r for r in pooled if (r["task"], r["channel"]) == ("forecast", "valence"))
    assert row["mse"] == 1 and row["source_macro_mse"] == 2
    assert row["source_macro_ccc_defined"] == 1 and row["pcc"] is None
    diff = [r for r in horizons if r["task"] == "first_future_displacement"]
    assert {r["step"] for r in diff} == set(range(2, 11))
    assert all(r["skill_vs_zero"] is None for r in diff)
    assert not any(r["stratum"] == "video_partial" for r in strata)


def test_level_error_decomposition():
    values = metric(np.array([1., 2., 4.]), np.array([3., 1., 3.]))
    assert values["association_error"] > 0
    assert np.isclose(values["mse"], sum(values[k] for k in
                      ("association_error", "mean_bias_squared", "sd_gap_squared")))


def test_group_cv_has_no_source_overlap():
    groups = np.repeat(["a", "b", "c", "d", "e"], [1, 3, 2, 5, 10])
    folds = group_folds(groups)
    np.testing.assert_array_equal(np.sum(folds, axis=0), np.ones(len(groups)))
    for test in folds:
        assert not set(groups[test]) & set(groups[~test])
