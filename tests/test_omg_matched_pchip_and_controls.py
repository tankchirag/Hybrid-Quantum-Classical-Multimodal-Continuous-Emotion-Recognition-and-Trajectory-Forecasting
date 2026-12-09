from dataclasses import replace

import numpy as np
import pytest
import torch

from datasets.preprocessing.omg.matched_pchip_protocol import reconstruct, with_reconstructed_targets
from models.fusion.omg_circuit_controls import build_fusion
from tools.diagnostics.omg_circuit_control_pilot import gradient_check
from tools.diagnostics.omg_expressive_information import MODS, Split
from tools.diagnostics.omg_target_protocols import anchor_decomposition
from training.omg_protocol_cpu_pilot import MaskedTemporalVA, global_scores, loss_for, optimizer_for


def utterances(bounds):
    return [{"source_id":"s","sequence_id":"q","sample_id":str(i),"start":start,"end":end}
            for i,(start,end) in enumerate(bounds)]


@pytest.mark.parametrize("targets", [[-.2,.1,.8], [-.3,.5,-.4]])
def test_pchip_preserves_anchors_and_local_ranges(targets):
    spans = utterances([(0,2),(2,4),(4,6)])
    query = np.arange(0.,6.5,.5)
    y = np.column_stack([targets, [.1,.7,.5]])
    r = reconstruct(query, spans, y, valid=[1,1,1])
    np.testing.assert_allclose(r.values[[2,6,10]], y)
    for left,right in ((2,6),(6,10)):
        lo,hi = np.minimum(r.values[left],r.values[right]), np.maximum(r.values[left],r.values[right])
        assert (r.values[left:right+1] >= lo-1e-12).all()
        assert (r.values[left:right+1] <= hi+1e-12).all()
    assert np.isnan(r.values[[0,1,-1,-2]]).all()
    assert r.anchor_end[3] == 6 and r.anchor_end[2] == 2


def test_pauses_invalid_spans_and_overlap_break_support():
    t = np.arange(0., 12.5,.5)
    va = [[0,.1],[.3,.5],[.4,.7],[.5,.8],[.8,.9]]
    r = reconstruct(t, utterances([(0,2),(2,4),(5.5,6.),(7,9),(9,12)]), va,
                    valid=[1,1,0,1,1])
    assert np.isnan(r.values[(t>3)&(t<8)]).all()
    spans = utterances([(0,2),(2,4),(4,6),(6,8),(8,10)])
    r = reconstruct(t, spans, va, valid=[1,1,0,1,1])
    assert np.isnan(r.values[(t>3)&(t<7)]).all()
    spans[2]["start"] = 3.5
    r = reconstruct(t, spans, va, valid=[1]*5)
    assert np.isnan(r.values[(t>3)&(t<4.75)]).all()


def test_source_isolation_repeated_annotations_and_single_anchor():
    t = np.arange(4.)/2
    spans = utterances([(0,2),(2,4)])
    spans[1]["source_id"] = "other"
    with pytest.raises(ValueError, match="source"):
        reconstruct(t, spans, [[0,0],[1,1]], valid=[1,1])
    spans[1]["source_id"] = "s"
    spans[1]["sample_id"] = spans[0]["sample_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        reconstruct(t, spans, [[0,0],[1,1]], valid=[1,1])
    assert np.isnan(reconstruct(t, spans[:1], [[0,0]], valid=[1]).values).all()


def test_reconstruction_changes_targets_not_inputs_or_keys():
    x = {m:np.ones((2,3)) for m in MODS}
    data = Split([("s","q",0,5.),("s","q",1,5.5)], np.array(["s","s"]),
                 np.zeros((2,2)), np.zeros((2,10,2)), np.zeros((2,20),int), x,x,np.ones((2,3,10),bool))
    labels = np.zeros((2,20,2))
    labels[0,10:] = 1
    labels[1,0] = np.nan
    native,pchip,mask = with_reconstructed_targets(data, labels)
    assert native.keys == pchip.keys == data.keys[:1]
    assert mask.tolist() == [True,False]
    np.testing.assert_array_equal(native.masks,pchip.masks)
    for m in MODS:
        np.testing.assert_array_equal(native.features[m], pchip.features[m])
    assert native.future.shape == pchip.future.shape == (1,10,2)
    assert (native.future == 0).all() and (pchip.future == 1).all()
    result = anchor_decomposition(pchip, {"mean": (np.ones((1,2)), np.zeros((1,10,2)))})
    assert result[0]["cutoff_displacement_mse"] == 4


def test_mask_semantics_and_h0_signatures():
    torch.manual_seed(0)
    model = MaskedTemporalVA([3,5]).eval()
    x = [torch.randn(2,10,d) for d in (3,5)]
    mask = torch.ones(2,10,2,dtype=torch.bool)
    mask[:, :2,0] = False
    r,f = model(x,mask)
    x[0][:,:2] = 100
    rr,ff = model(x,mask)
    torch.testing.assert_close(rr,r)
    torch.testing.assert_close(ff,f)
    assert r.shape == (2,2) and f.shape == (2,10,2)
    mask[:,0] = False
    with pytest.raises(ValueError, match="Fully missing"):
        model(x,mask)
    with pytest.raises(TypeError):
        model(x,mask,torch.zeros(2,10,2))


def test_global_scoring_and_recognition_only_gradient():
    now, future = torch.zeros(4,2),torch.zeros(4,10,2)
    rec, fore = now.clone().requires_grad_(),future.clone().requires_grad_()
    loss_for((rec,fore),(now,future),"recognition").backward()
    assert fore.grad is None
    biased = future.numpy().copy()
    biased[-1] = 2.
    s = global_scores((now.numpy(), biased), (now.numpy(), future.numpy()), np.array(["a","a","a","b"]))
    assert s["forecast"][0]["mse"] == 1. and s["forecast"][0]["source_macro_mse"] == 2.
    assert s["current_displacement"][0]["skill_vs_zero"] is None


@pytest.mark.parametrize("treatment", ["trainable","frozen","nonentangling","classical"])
def test_circuit_finite_differences_and_registration(treatment):
    scores = gradient_check(treatment)
    assert scores["within_batch_output_variance"] > 0
    assert scores["directions"]["input"]["abs_error"] < 1e-7
    model,maps = build_fusion("qsal", treatment)
    optimizer = optimizer_for(model, .001)
    ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    count = sum(p.numel() for m in maps for p in getattr(model,m).parameters() if id(p) in ids)
    assert count == (0 if treatment == "frozen" else 72)


def test_protocol_refuses_existing_native_output(tmp_path, monkeypatch):
    from tools.diagnostics import omg_target_protocols

    native = tmp_path / "historical_native"
    native.mkdir()
    original = native / "immutable.json"
    original.write_text('{"status":"native"}')
    monkeypatch.setattr("sys.argv", ["protocol", "--dataset-root", str(tmp_path),
                                   "--window-dir", str(tmp_path), "--out", str(native)])
    with pytest.raises(FileExistsError):
        omg_target_protocols.main()
    assert original.read_text() == '{"status":"native"}'
