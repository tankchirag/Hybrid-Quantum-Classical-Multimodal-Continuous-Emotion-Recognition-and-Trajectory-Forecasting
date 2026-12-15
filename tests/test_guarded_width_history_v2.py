import numpy as np
import pytest
import torch

from quantum.unified_pqc import UnifiedPQC
from training.guarded_width_history_v2 import accelerated, delayed, RecurrentHistory
from models.encoders.waveform_frame_encoder import WaveformFrameEncoder


@pytest.mark.parametrize('width',[4,6,8])
def test_accelerated_circuit_derivatives(width):
    torch.manual_seed(43)
    circuit=UnifiedPQC(width,3,'default.qubit','backprop')
    x=torch.randn(2,3,width,requires_grad=True)
    ref=circuit(x)
    fast=accelerated(circuit,x)
    v=torch.randn_like(x)
    params=(x,circuit.theta,circuit.phi)
    for expected,actual in zip((ref,*torch.autograd.grad((ref*v).sum(),params)),
                               (fast,*torch.autograd.grad((fast*v).sum(),params)),strict=True):
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=2e-5)


def test_delayed_schedule():
    values=np.arange(22).reshape(11,2)
    result=delayed(values)
    assert not result[:10].any()
    for i in range(11):
        np.testing.assert_array_equal(result[(i+1)*10:(i+2)*10],np.tile(values[i],(10,1)))
    changed=values.copy()
    changed[6:]+=70
    np.testing.assert_array_equal(delayed(changed)[:70],result[:70])


@pytest.mark.parametrize('ratio',[2,4,8])
def test_history_is_active(ratio):
    model=RecurrentHistory(WaveformFrameEncoder(500,128),256//ratio,128).eval()
    x=torch.zeros(1,120,502)
    y=model(x)
    x[:,-1,-2:]=1.
    z=model(x)
    assert z.shape==y.shape==(1,120,128)
    assert not torch.allclose(y,z)
    z.square().mean().backward()
    assert model.history_encoder.gru.weight_ih_l0.grad.norm()>0
