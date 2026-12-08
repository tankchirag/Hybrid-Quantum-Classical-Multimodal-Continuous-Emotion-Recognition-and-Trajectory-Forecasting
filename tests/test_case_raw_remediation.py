from types import SimpleNamespace
import numpy as np
import pytest
import torch

from models.wrappers.case_waveform_interface import CHANNELS, make_waveform_model
from tools.diagnostics.case_raw_representation import allowed_raw, frame_features, history, sequence_boundaries
from training.base_training_script import to_namespace
from training.omg_optimizer_safety import assert_optimizer_complete
from training.train_case_four_method_cv import build_configuration


def test_sealed_ids_fail_before_access(tmp_path):
    with pytest.raises(ValueError,match="development"):
        allowed_raw(tmp_path,26,"physiological")


def test_cutoff_invariance_and_nominal_grid():
    ticks=np.array([500,1000])
    daq=np.column_stack((np.arange(1501),np.ones((1501,8))))
    original=frame_features(daq,ticks,0)
    daq[1001:,1:]+=200
    changed=frame_features(daq,ticks,0)
    for a,b in zip(original,changed,strict=True):
        np.testing.assert_array_equal(a,b)
    assert original[2].all()
    assert list(sequence_boundaries(["a","a"],{"a":12.5},1))==[("a",0.,12.),("a",13.,24.)]
    x=np.arange(120.)[:,None]
    np.testing.assert_allclose(history(x,centered=True),history(x+1000,centered=True))


@pytest.mark.parametrize("method",["b1","b2","b3","qsal"])
def test_production_case_waveform_interface(method):
    torch.set_num_threads(1)
    args=SimpleNamespace(batch_size=1,epochs=3,clip=.5,lr=.0001,weight_decay=.0001,seed=42,fold=1)
    cfg=build_configuration(method,{"fold_root":"unused"},args)
    model=make_waveform_model(method,to_namespace(cfg))
    optimizer=torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    inputs={m:torch.randn(1,120,500) for m in CHANNELS}
    outputs=model({"modalities":inputs})
    y=outputs["forecasting"]["continuous"]["valence"]
    assert y.shape==(1,20) and torch.isfinite(y).all()
    y.square().mean().backward()
    assert_optimizer_complete(model,optimizer)
    assert any(p.grad is not None and torch.count_nonzero(p.grad)
               for p in model.extractors.encoders["ecg"].parameters())


def test_direction_metrics_without_utterance_boundaries():
    from tools.diagnostics.omg_signal_probe import transition_errors

    now=np.zeros((3,2))
    future=np.repeat(np.array([[[0.,0.],[.1,-.1],[.2,-.2]]]),3,axis=0)
    future[1]*=-1
    future[2]=0
    values=transition_errors((now,future),(now,future))
    assert set(values["valence"])=={"rising","falling","stable"}
    assert all(v["n"]==1 and v["first_future_mse"]==0 for v in values["valence"].values())
