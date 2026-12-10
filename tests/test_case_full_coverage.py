import numpy as np

from training.case_full_coverage import eligible, rotated_pool


def test_window_eligibility_checks_full_past_and_future_availability():
    signal = np.ones(180, dtype=bool)
    labels = signal.copy()
    signal[100] = False
    assert not eligible(signal, labels, 120).size
    signal[100] = True
    labels[140] = False
    expected = [119, *range(141, 160)]
    np.testing.assert_array_equal(eligible(signal, labels, 120), expected)


def test_matched_updates_cover_broad_pool_without_early_repeats():
    pool = np.arange(1200)
    a = np.concatenate([rotated_pool(pool, 42, 480, epoch) for epoch in range(1, 4)])
    assert len(set(a[:1200])) == 1200
    np.testing.assert_array_equal(a[:240], a[1200:])
