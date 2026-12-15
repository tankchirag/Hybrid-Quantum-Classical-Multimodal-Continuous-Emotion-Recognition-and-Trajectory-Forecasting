import numpy as np

from tools.visualization.case_evaluation_videos import ccc, load_replay, select_examples


def test_ccc_perfect_tracking():
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(ccc(truth, truth) - 1.0) < 1e-12


def test_replay_cutoffs_and_prediction_shapes_exist(tmp_path):
    replay_dir = tmp_path
    for method in ("b1", "b2", "b3", "qsal"):
        np.savez(
            replay_dir / f"{method}.npz",
            rec=np.zeros((160, 2), dtype=np.float32),
            future=np.zeros((160, 20, 2), dtype=np.float32),
            now=np.zeros((160, 2), dtype=np.float32),
            target=np.zeros((160, 20, 2), dtype=np.float32),
            groups=np.arange(160, dtype=np.int64),
            indices=np.arange(160, dtype=np.int64),
        )
    replay = load_replay(replay_dir)
    assert np.array_equal(replay["b1"]["indices"], replay["qsal"]["indices"])


def test_selection_returns_distinct_expected_categories():
    replay = {}
    target = np.zeros((160, 20, 2), dtype=np.float32)
    now = np.zeros((160, 2), dtype=np.float32)
    target[:, :, 0] = np.linspace(0, 0.1, 160)[:, None]
    target[:, :, 1] = np.linspace(0, 0.2, 160)[:, None]
    for method in ("b1", "b2", "b3", "qsal"):
        replay[method] = {
            "target": target,
            "now": now,
            "future": target + 0.01,
        }
    keys = [(participant, "clip", 1000 * i) for i, participant in enumerate(range(1, 161))]
    for method in replay:
        replay[method]["target"] = np.asarray(replay[method]["target"])
        replay[method]["now"] = np.asarray(replay[method]["now"])
        replay[method]["future"] = np.asarray(replay[method]["future"])
    selected = select_examples(replay, keys)
    names = {name for name, _ in selected}
    assert {"median_movement", "strong_valence", "strong_arousal", "poor_mean_forecast"} <= names


def test_replay_reveal_obeys_inclusive_target_timestamp():
    from tools.visualization.case_replay_v2 import LEADS, reveal

    cutoff = 100000
    ticks = cutoff + np.r_[0, LEADS]
    assert reveal(ticks, cutoff).sum() == 1
    assert reveal(ticks, cutoff+499).sum() == 1
    assert reveal(ticks, cutoff+500).sum() == 2
    assert ticks[[5,10,20]].tolist() == [102500,105000,110000]


def test_own_current_persistence_and_lead_aggregation():
    from tools.visualization.case_replay_v2 import score

    rec = np.array([[.2, .4], [.4, .6]])
    future = np.repeat(rec[:,None],20,axis=1)
    target = np.concatenate((rec[:,None],future+.1),axis=1)
    for result in score(rec,future,target).values():
        assert abs(result['hold_mse_delta']) < 1e-12
        assert abs(result['displacement_skill']) < 1e-12
        assert result['recognition']['rmse'] == 0
        assert abs(result['forecast_leads']['10.0']['rmse']-.1) < 1e-12


def test_overlapping_target_alignment_is_verified():
    import pytest
    from tools.visualization.case_replay_render_v2 import observations

    times = np.array([[0,500],[500,1000]])
    truth = np.array([[[0,0],[1,1]],[[1,1],[2,2]]])
    np.testing.assert_array_equal(observations(times,truth)[0], [0,500,1000])
    truth[1,0] = 3
    with pytest.raises(AssertionError):
        observations(times,truth)
