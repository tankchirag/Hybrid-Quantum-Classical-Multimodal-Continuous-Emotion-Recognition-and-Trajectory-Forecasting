import numpy as np
import pytest
import torch
from training.case_epic_official import exact_timestamps, mean_fold_rmse, pool_errors, model_batch
from training.case_guarded_waveform import build
from training.train_case_four_method_cv import check_registration


def test_native_scoring_and_fold_aggregation():
    y=np.zeros((3,2))
    p=np.array([[3.,0.],[3.,0.],[0.,4.]])
    out=pool_errors(p,y,np.array([1,1,2]))
    assert out["valence"]["pooled"]["rmse"]==pytest.approx(np.sqrt(6))
    assert out["valence"]["participant_macro_rmse"]==1.5
    assert mean_fold_rmse({i:out for i in range(5)})["arousal"]==pytest.approx(4/np.sqrt(3))
    with pytest.raises(ValueError):
        mean_fold_rmse({0:out})
    with pytest.raises(ValueError,match="timestamps"):
        exact_timestamps(np.array([0,51]),np.array([0,50]))


@pytest.mark.parametrize("method",["b1","b2","b3","qsal"])
def test_short_context_genuine_fusion_and_reload(method):
    torch.manual_seed(42)
    device=torch.device("cpu")
    model,opt,_=build(42,"case",method,None,device,None)
    check_registration(model,opt)
    wave=np.random.default_rng(42).normal(size=(2,4,500,8)).astype(np.float32)
    model.eval()
    prediction=model_batch(model,wave,torch.zeros(8),torch.ones(8),device)
    assert prediction.shape==(2,2)
    prediction.square().mean().backward()
    gradients=[p.grad for p in model.fusion.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) for g in gradients)
    assert all(p.grad is None for p in model.forecasting_head.parameters())
    model.load_state_dict(model.state_dict())
    torch.testing.assert_close(model_batch(model,wave,torch.zeros(8),torch.ones(8),device),prediction)


def test_cli_exposes_fold_and_method_flags():
    import subprocess
    import sys

    result = subprocess.check_output([sys.executable,"-m","training.case_epic_official","--help"],text=True)
    assert all(flag in result for flag in ("--fold","--inner-people","--method"))
