import csv
import json

import numpy as np
import pytest
import torch
from torch import nn

from datasets.loaders.omg_native_va_window_dataset import OMGNativeVAWindowDataset
from tools.diagnostics.omg_expressive_information import MODS, CHANNELS, sha
from tools.diagnostics.omg_protocol_coverage import scored_support
from training.omg_production_remediation import (
    AnchoredForecast, objective, predictor_inputs, select_global,
)


@pytest.fixture
def train_cache(tmp_path):
    t = np.arange(1,21,dtype=float)*.5
    arrays = {"history_timestamps":t[None,:10], "future_timestamps":t[None,10:],
              "cutoff_times":np.array([t[9]]),"start_indices":np.array([0]),
              "recognition_targets":np.zeros((1,10,2),np.float32),
              "forecast_targets":np.zeros((1,10,2),np.float32)}
    for m in MODS:
        arrays[m+"_history"] = np.ones((1,10,4),np.float32)
        arrays[m+"_mask"] = np.ones((1,10),bool)
    np.savez(tmp_path/"train.npz",**arrays)
    marker = "PILOT_CANDIDATE_NOT_APPROVED_FOR_TRAINING"
    rows = [{"partition":"train","status":marker,"source_id":"A","sequence_id":"a",
             "npz_path":"train.npz","npz_sha256":sha(tmp_path/"train.npz"),"window_count":1},
            {"partition":"validation","status":marker,"source_id":"B","sequence_id":"b",
             "npz_path":"missing_outer.npz","npz_sha256":"not_opened","window_count":1}]
    manifest = tmp_path/"window_manifest.csv"
    with manifest.open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (tmp_path/"summary.json").write_text(json.dumps({
        "status":marker,"configuration_sha256":"fixture","window_manifest_sha256":sha(manifest),
        "target_policy":"retrospective_utterance_span_assignment_no_PCHIP",
        "input_policy":"history_features_and_masks_only_no_VA_history_no_future_features",
        "per_partition":{"train":{"windows":1},"validation":{"windows":1}},
    }))
    (tmp_path/"effective_config.json").write_text(json.dumps({
        "configuration_sha256":"fixture","effective_configuration":{
            "windows":{"T":10,"H":10,"K_input":0,"sampling_hz":2,"min_valid_history_steps_per_modality":5},
            "source_split_policy":"candidate_source_disjoint_development_only","stage":"development_pilot",
        },
    }))
    return tmp_path


def test_training_only_mode_does_not_open_outer_payload(train_cache):
    ds = OMGNativeVAWindowDataset(train_cache,"train",verify_other_development_payloads=False)
    assert len(ds)==1 and ds[0]["metadata"]["source_id"]=="A"
    with pytest.raises(FileNotFoundError):
        OMGNativeVAWindowDataset(train_cache,"train")


def test_manifest_overlap_rejected_before_payload_open_in_training_mode(train_cache):
    p = train_cache/"window_manifest.csv"
    p.write_text(p.read_text().replace(",B,b,", ",A,b,"))
    with pytest.raises(ValueError,match="multiple"):
        OMGNativeVAWindowDataset(train_cache,"train",verify_hashes=False,verify_other_development_payloads=False)


class ToyProduction(nn.Module):
    def __init__(self):
        super().__init__()
        self.forecasting_head = nn.Module()
        self.forecasting_head.continuous_heads = nn.ModuleDict({c:nn.Sequential(nn.Linear(1,1)) for c in CHANNELS})
        self.anchor = nn.Parameter(torch.tensor([.1,.2]))

    def forward(self,batch):
        assert set(batch)=={"modalities","modality_masks"}
        x = batch["modalities"]["video"]
        return {"recognition":{"continuous":{c:self.anchor[j].expand(len(x)) for j,c in enumerate(CHANNELS)}},
                "forecasting":{"continuous":{c:head(x).squeeze(-1)
                                             for c,head in self.forecasting_head.continuous_heads.items()}}}


def test_residual_begins_at_predicted_va_and_receives_learning_signal():
    model = AnchoredForecast(ToyProduction())
    batch = {"modalities":{"video":torch.ones(2,10,1)}, "modality_masks":{},
             "recognition_targets":{"continuous":{"valence":torch.full((2,),999.)}}}
    r,f = model(predictor_inputs(batch))
    torch.testing.assert_close(f,r[:,None].expand_as(f))
    loss = objective((r,f),(torch.zeros_like(r),torch.ones_like(f)),"residual")
    loss.backward()
    assert model.base.forecasting_head.continuous_heads["valence"][0].weight.grad.abs().item()>0


def test_selection_uses_global_report_not_batch_ccc_or_forecast_for_recognition_only():
    rows = [{"task":"recognition","source_macro_mse":.2,"mse":.7,"ccc":.21},
            {"task":"forecast","source_macro_mse":.4,"mse":.1,"ccc":.13}]
    assert select_global(rows,"recognition")==pytest.approx(.2)
    assert select_global(rows,"direct")==pytest.approx(.6)


def test_scored_support_can_retain_window_without_history_targets_but_not_bridge_gap():
    t = np.arange(1.,11.,.5)[None]
    u = [{"source_id":"s","sequence_id":"q","sample_id":str(i),"start":a,"end":b}
         for i,(a,b) in enumerate([(3,7),(7,11),(11,14)])]
    values = [[0,.5],[.5,.4],[.2,.3]]
    _, full, scored = scored_support(t,u,values,np.ones(3,bool))
    assert not full[0] and scored[0]
    u[1]["start"]=8
    _, full, scored = scored_support(t,u,values,np.ones(3,bool))
    assert not full[0] and not scored[0]


def test_decoded_shard_cache_preserves_samples_and_avoids_redecode(train_cache, monkeypatch):
    manifest = train_cache / "window_manifest.csv"
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    same_data = train_cache / "second.npz"
    same_data.write_bytes((train_cache / "train.npz").read_bytes())
    rows.insert(1, {**rows[0], "source_id":"C", "sequence_id":"c", "npz_path":same_data.name})
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = train_cache / "summary.json"
    values = json.loads(summary.read_text())
    values["window_manifest_sha256"] = sha(manifest)
    values["per_partition"]["train"]["windows"] = 2
    summary.write_text(json.dumps(values))
    one,two = [OMGNativeVAWindowDataset(train_cache,"train",verify_other_development_payloads=False,
                                       decoded_cache_shards=cap) for cap in (1,2)]
    loads = []
    original = np.load

    def counted(path, **kwargs):
        loads.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(np,"load",counted)
    expected = [one[i] for i in (0,1,0)]
    assert loads == ["train.npz","second.npz","train.npz"]
    loads.clear()
    actual = [two[i] for i in (0,1,0)]
    assert loads == ["train.npz","second.npz"]
    for a,b in zip(actual,expected,strict=True):
        assert a["metadata"] == b["metadata"]
        for block in ("inputs","targets"):
            for name in a[block]:
                torch.testing.assert_close(a[block][name],b[block][name],rtol=0,atol=0)
    actual[0]["inputs"]["video"].zero_()
    assert torch.count_nonzero(two[0]["inputs"]["video"]) > 0
    with pytest.raises(ValueError,match="positive integer"):
        OMGNativeVAWindowDataset(train_cache,"train",decoded_cache_shards=0)
