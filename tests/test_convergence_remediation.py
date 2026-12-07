import numpy as np
import pytest
import torch

from tools.diagnostics.convergence_history import classify
from tools.diagnostics.convergence_results import paired_interval
from training.convergence_pilot import identity, joint, metrics, model_inputs


def test_identical_global_and_macro_metric_across_partitions():
    current = np.zeros((3,2))
    truth = np.zeros((3,4,2))
    prediction = truth.copy()
    prediction[2] = 3
    pooled = metrics((current,prediction),(current,truth),np.array([0,0,1]))
    assert joint(pooled,"mse") == pytest.approx(6.)
    assert joint(pooled,"group_macro_mse") == pytest.approx(9.)
    assert pooled["first_future_displacement"]["valence"]["skill_vs_zero"] is None


def test_forecast_level_offset_is_not_future_shape():
    now = np.zeros((2,2))
    true = np.broadcast_to(np.arange(4)[None,:,None],(2,4,2))
    predicted = true+2
    measured = metrics((now,predicted),(now,true),np.array([0,1]))
    assert measured["forecast"]["valence"]["mse"] == 4.
    assert measured["first_future_displacement"]["valence"]["mse"] == 0.
    assert measured["first_future_displacement"]["valence"]["skill_vs_zero"] == 1.


def test_repeatable_frozen_keys_and_forbidden_model_fields():
    ids = {0:("x",1),1:("x",2)}
    groups = np.array([4,4])
    result = identity([0,1],ids,groups)
    assert result == identity([0,1],ids,groups)
    assert result != identity([1,0],ids,groups)
    with pytest.raises(ValueError,match="Duplicate"):
        identity([1,1],ids,groups)
    raw = {"modalities":{"audio":torch.ones(1)},"modality_masks":{},"recognition_targets":{}, "forecast_targets":{}}
    assert set(model_inputs(raw)) == {"modalities","modality_masks"}


def test_paired_group_estimate_and_historical_selection():
    paired = paired_interval([2.,4.,6.],[3.,5.,7.])
    assert paired["groups_favoring_model"] == 3
    assert paired["lower95"] == paired["upper95"] == -1.
    with pytest.raises(ValueError,match="paired"):
        paired_interval([1.],[2.,3.])
    assert "rebounded" in classify([4.,3.,1.],[3.,2.,4.],2)
    assert "single epoch" in classify([1.],[2.],1)
