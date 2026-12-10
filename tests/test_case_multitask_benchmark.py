import numpy as np

from training.case_multitask_benchmark import eda_loso


def test_eda_loso_fit_excludes_entire_prediction_participant_even_for_unsorted_rows():
    x = np.arange(12, dtype=float).reshape(6, 2)
    groups = np.array([3, 1, 2, 1, 3, 2])
    y = x / 10
    altered = y.copy()
    altered[groups == 1] += 100
    a = eda_loso(x, y, groups)
    b = eda_loso(x, altered, groups)
    np.testing.assert_array_equal(a[groups == 1], b[groups == 1])
    order = np.argsort(groups)
    np.testing.assert_allclose(a[order], eda_loso(x[order], y[order], groups[order]))


def test_forecast_only_export_excludes_unsupervised_recognition_and_its_hold():
    from tools.diagnostics.assemble_case_multitask_benchmark import valid_metrics

    values = {"recognition": {}, "anchored_displacement": {}, "forecast": {
        "valence": {"mse": 1, "mse_minus_recognition_hold": -1, "hold": {}}
    }}
    assert valid_metrics(values, ("forecast",)) == {"forecast": {"valence": {"mse": 1}}}
