import numpy as np
import pytest
import torch

from models.wrappers.case_waveform_interface import CHANNELS
from training.case_guarded_waveform import build
from training.case_epic_recognition import (
    check_development_split, current_target, fit_endpoint_scale, frame_prefix,
    recognition, recognition_scores, select_inner_checkpoint,
)


def test_current_target_needs_no_future_annotation():
    t = np.array([0,50,100])
    y = np.array([[0,0],[.4,.1],[.5,.9]])
    np.testing.assert_array_equal(current_target(t,y,75),[.4,.1])
    np.testing.assert_array_equal(current_target(t[:2],y[:2],75),[.4,.1])
    with pytest.raises(ValueError,match="unavailable"):
        current_target(t,y,151)


def test_eight_waveforms_are_prefix_invariant():
    time = np.arange(1200)
    wave = time[:,None]+np.arange(8)[None,:]
    value = frame_prefix(time,wave,1000,0,frames=2)
    wave[1001:] += 100000
    np.testing.assert_array_equal(frame_prefix(time[:1001],wave[:1001],1000,0,frames=2),value)
    np.testing.assert_array_equal(value[-1,-1],np.arange(8)+1000)
    assert value.shape==(2,500,8)


def test_fit_scale_and_split_isolation():
    check_development_split([1,2],[3],[4])
    with pytest.raises(ValueError,match="overlap"):
        check_development_split([1,2],[2],[4])
    with pytest.raises(ValueError,match="1–25"):
        check_development_split([1,2],[3],[26])
    wave=np.array([0.,2.,47.])[:,None,None,None]*np.ones((3,2,500,8))
    def fit(): return fit_endpoint_scale(wave,np.array([1,2,3]),[1,2])
    before=fit()
    wave[2] *=100
    np.testing.assert_array_equal(fit(),before)
    np.testing.assert_array_equal(before,np.ones((2,8)))


def test_original_scale_and_inner_selection():
    scores = recognition_scores(np.array([[.25,.5],[-.25,.5]]),np.zeros((2,2)))
    assert scores["valence"]["rmse"]==pytest.approx(6556.25)
    assert scores["arousal"]["mae"]==pytest.approx(13112.5)
    assert select_inner_checkpoint({3:.2,2:.2,1:.3})==2


@pytest.mark.parametrize("method",("b1","b2","b3","qsal"))
def test_genuine_fusion_recognition_backward(method):
    torch.manual_seed(42)
    model, _, _ = build(42,"case",method,None,torch.device("cpu"),None)
    inputs={channel:torch.randn(1,120,500) for channel in CHANNELS}
    predicted=recognition(model,inputs)
    assert predicted.shape==(1,2)
    (predicted-torch.tensor([[.2,-.4]])).square().mean().backward()
    gradients=[param.grad for param in model.fusion.parameters() if param.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    assert any(torch.count_nonzero(grad) for grad in gradients)
    assert all(param.grad is None for param in model.forecasting_head.parameters())
