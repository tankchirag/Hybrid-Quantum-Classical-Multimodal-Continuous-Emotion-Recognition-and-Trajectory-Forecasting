import numpy as np
import pytest

from tools.diagnostics.final_multiseed_results import aggregate_group_effects
from training.final_multiseed import detailed_metrics


def test_seeds_are_paired_within_groups():
    result=aggregate_group_effects([[1,4],[4,1]],[[2,2],[2,2]])
    assert result["groups"]==2
    assert result["lower95"]==result["upper95"]==.5
    with pytest.raises(ValueError):
        aggregate_group_effects([[1,2]],[[1,2],[1,2]])


def test_detailed_hold_and_displacement_preserve_horizons():
    rec=np.zeros((4,2))
    target=np.broadcast_to(np.array([1.,2.,3.])[None,:,None],(4,3,2))
    scores=detailed_metrics((rec,target+1),(rec,target),np.array([0,0,1,1]))
    assert [r["mse"] for r in scores["forecast"]["valence"]["horizon_metrics"]]==[1.,1.,1.]
    assert scores["forecast"]["valence"]["hold"]["mse"]==pytest.approx(14/3)
    assert scores["first_future_displacement"]["valence"]["skill_vs_zero"]==1.
    assert scores["anchored_displacement"]["valence"]["worst_group_mse"]==1.


def test_case_gate_requires_completed_omg(tmp_path):
    import json
    from tools.diagnostics.final_case_gate import verify

    (tmp_path/"inputs.json").write_text(json.dumps({"domain":"omg"}))
    (tmp_path/"complete.json").write_text(json.dumps({"runs":11}))
    with pytest.raises(ValueError,match="did not finish"):
        verify(tmp_path)
