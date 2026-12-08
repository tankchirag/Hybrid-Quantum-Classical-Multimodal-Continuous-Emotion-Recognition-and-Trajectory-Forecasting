import torch
import pytest

from training.omg_decoder_depth import build
from training.convergence_pilot import predict
from training.omg_optimizer_safety import assert_optimizer_complete


def test_decoder_ablation_changes_only_removed_blocks():
    torch.set_num_threads(1)
    dims={"video":512,"audio":768,"text":384}
    batch={"modalities":{k:torch.zeros(2,10,v) for k,v in dims.items()},
           "modality_masks":{k:torch.ones(2,10,dtype=torch.bool) for k in dims},
           "recognition_targets":{"continuous":{k:torch.zeros(2) for k in ("valence","arousal")}},
           "forecast_targets":{"continuous":{k:torch.zeros(2,10) for k in ("valence","arousal")}}}
    torch.manual_seed(42)
    full,opt_full,clip_full=build(4,"omg","b2",batch,torch.device("cpu"),None)
    torch.manual_seed(42)
    small,opt_small,clip_small=build(1,"omg","b2",batch,torch.device("cpu"),None)
    expected=full.state_dict()
    retained=small.state_dict()
    removed=expected.keys()-retained.keys()
    assert removed and all(k.startswith(("temporal_model.decoder.layers.1.",
                                         "temporal_model.decoder.layers.2.",
                                         "temporal_model.decoder.layers.3.")) for k in removed)
    for k,value in retained.items():
        torch.testing.assert_close(value,expected[k],rtol=0,atol=0)
    assert clip_full==clip_small and opt_full.defaults==opt_small.defaults
    assert_optimizer_complete(small,opt_small)
    r,f=predict(small,batch)
    assert r.shape==(2,2) and f.shape==(2,10,2)
    f.square().mean().backward()
    opt_small.step()
    assert_optimizer_complete(small,opt_small)
    with pytest.raises(ValueError):
        build(0,"omg","b2",batch,torch.device("cpu"),None)
