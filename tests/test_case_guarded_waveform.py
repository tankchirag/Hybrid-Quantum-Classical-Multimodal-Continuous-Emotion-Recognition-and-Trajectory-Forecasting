import numpy as np
from training.case_guarded_waveform import View, scaler, support


def test_support_is_past_only_and_never_crosses_start():
    times=np.arange(2000)+.01
    ticks=np.array([501.,1001.])
    ids,valid=support(times,ticks,0)
    assert valid.all()
    assert (times[ids] <= ticks[:,None]-np.arange(499,-1,-1)).all()
    truncated,_=support(times[times<=1001],ticks,0)
    np.testing.assert_array_equal(ids,truncated)
    assert not support(times,ticks,501)[1][0]


def test_two_views_share_cutoff_labels_and_train_only_scale():
    frame=np.random.default_rng(42).normal(size=(125,500,8)).astype(np.float32)
    rows=[((6,"a",500),frame,np.zeros(2),np.zeros((20,2))),
          ((1,"a",500),frame+100,np.ones(2),np.ones((20,2)))]
    scale=scaler(rows,[0])
    np.testing.assert_allclose(scale[0],frame[-120:,-1].mean(0),atol=1e-6)
    a=View(rows,scale,False)[1]
    b=View(rows,scale,True)[1]
    assert a["metadata"]==b["metadata"]
    for k in a["modalities"]:
        np.testing.assert_array_equal(a["modalities"][k][:,-1],b["modalities"][k][:,-1])
        np.testing.assert_array_equal(a["modalities"][k],np.repeat(a["modalities"][k][:,-1:].numpy(),500,1))
    np.testing.assert_array_equal(a["forecast_targets"]["continuous"]["valence"],
                                  b["forecast_targets"]["continuous"]["valence"])
    from datasets.loaders.collate import collate
    for sample in (a,b):
        batch=collate([sample,sample])
        assert batch["modalities"]["ecg"].shape==(2,120,500)
        assert batch["forecast_targets"]["continuous"]["valence"].shape==(2,20)
