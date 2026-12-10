import torch

from training.case_integrated_program import interior_change, offset_batch


def test_offset_is_constant_over_each_history_and_leaves_targets_unchanged():
    modalities = {"sensor": torch.zeros((2, 4, 5))}
    targets = {"label": object()}
    batch = {"modalities": modalities, "recognition_targets": targets}
    generator = torch.Generator().manual_seed(42)
    augmented = offset_batch(batch, generator, .25)
    x = augmented["modalities"]["sensor"]
    assert torch.equal(x, x[:, :1, :1].expand_as(x))
    assert x[0, 0, 0] != x[1, 0, 0]
    assert torch.count_nonzero(modalities["sensor"]) == 0
    assert augmented["recognition_targets"] is targets


def test_interior_change_is_invariant_to_current_va_and_constant_future_offset():
    current = torch.zeros((2, 2))
    future = torch.zeros((2, 20, 2))
    truth = current, future
    assert interior_change((current + 42, future + 7), truth).item() == 0
    ramp = torch.arange(20).reshape(1, 20, 1).expand_as(future)
    assert interior_change((current, ramp), truth).item() == 13
