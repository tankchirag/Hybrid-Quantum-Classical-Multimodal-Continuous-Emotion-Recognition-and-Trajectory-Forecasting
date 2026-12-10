import numpy as np
import torch

from training.autonomous_case_resolution import View, center_shape
from training.case_guarded_waveform import View as GuardedView
from tools.diagnostics.audit_research_registry import weight_paths


def test_controls_preserve_within_future_change_and_current_mean():
    p = np.array([[.2, .4]])
    d = np.array([[[0., 0.], [.03, .04], [.02, .10]]])
    f = center_shape(p, d)
    np.testing.assert_allclose(f.mean(1), p)
    np.testing.assert_allclose(np.diff(f, axis=1), np.diff(d, axis=1))


def test_input_ablation_modifies_only_declared_modalities(monkeypatch):
    def item(_self, _index):
        return {"modalities": {"ecg": torch.tensor([2.]), "gsr": torch.tensor([3.])}, "future": 42}
    monkeypatch.setattr(GuardedView, "__getitem__", item)
    b = np.array([[-1., -2.], [1., 2.]])
    for name, ecg, gsr in (("reference", 2, 3), ("winsor", 1, 2), ("eda", 0, 3)):
        view = View([], [0, 1], name, b)
        actual = view[0]
        assert actual["modalities"]["ecg"].item() == ecg
        assert actual["modalities"]["gsr"].item() == gsr
        assert actual["future"] == 42


def test_registry_recovers_absolute_checkpoint_records_only():
    data = {"notes": "model.pt", "checkpoints": ["/private/model.pt", "/data/raw.csv", {"path": "/p/x.ckpt"}]}
    assert set(weight_paths(data)) == {"/private/model.pt", "/p/x.ckpt"}


def test_recovery_verifies_historical_weight_bytes(tmp_path):
    import json
    from tools.diagnostics.audit_research_registry import recover
    from tools.diagnostics.omg_expressive_information import sha

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fixture")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"epoch": 2, "checkpoint_sha256": sha(weights)}]))
    config = [{"id": "trial", "manifest": manifest.name, "root": str(tmp_path), "template": weights.name}]
    assert recover(tmp_path, config)["trial"][0]["epoch"] == 2

    import pytest
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        recover(tmp_path, config)
