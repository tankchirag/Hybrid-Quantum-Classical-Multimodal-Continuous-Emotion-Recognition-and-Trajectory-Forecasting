import numpy as np
import torch

from training.omg_production_remediation import objective
from training.training_quantum_attribution import horizon_adjustment, score


def test_horizon_weighting_preserves_recognition_and_mean_forecast_weight():
    now = torch.ones((2, 2))
    truth = torch.zeros_like(now), torch.zeros((2, 3, 2))
    constant = now, torch.ones_like(truth[1])
    assert horizon_adjustment(constant, truth, .5, 1.5).item() == 0
    early, late = [torch.zeros_like(truth[1]) for _ in range(2)]
    early[:, 0] = 1
    late[:, -1] = 1
    for forecast, expected in ((early, 1 / 6), (late, 1 / 2)):
        prediction = now, forecast
        loss = objective(prediction, truth, "direct") + horizon_adjustment(prediction, truth, .5, 1.5)
        torch.testing.assert_close(loss, torch.tensor(1 + expected))


def test_constant_native_targets_have_undefined_terminal_skill_and_signed_group_bias():
    truth = np.zeros((2, 2)), np.zeros((2, 3, 2))
    pred = np.array([[.2, -.3], [.1, -.4]]), np.zeros_like(truth[1])
    values = score(pred, truth, np.array(["first", "second"]))
    assert values["terminal_displacement"]["valence"]["skill_vs_zero"] is None
    assert values["recognition"]["valence"]["anonymous_group_bias"] == [.2, .1]


def test_reporting_preserves_an_underscored_treatment_name(tmp_path):
    import json

    from tools.diagnostics.assemble_training_quantum_attribution import collect_runs
    from tools.diagnostics.omg_expressive_information import sha

    folder = tmp_path / "b2"
    trial = folder / "case_b2_late_weight_42"
    trial.mkdir(parents=True)
    checkpoint = trial / "best.pt"
    checkpoint.write_bytes(b"fixture")
    records = {
        "selection.json": {"epoch": 1, "checkpoint_sha256": sha(checkpoint)},
        "epoch_00.json": {"epoch": 0, "criterion": 2},
        "epoch_01.json": {"epoch": 1, "criterion": 1},
        "confirmation.json": {},
        "run_contract.json": {},
    }
    for name, value in records.items():
        (trial / name).write_text(json.dumps(value))
    (folder / "complete.json").write_text("{}")
    runs, _, _ = collect_runs(tmp_path)
    assert set(runs) == {("case", "b2", "late_weight", 42)}
