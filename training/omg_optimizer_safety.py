"""Optimizer initialization safeguards for OMG models.

Initialize lazily created model parameters before optimizer creation.
Never use a dummy forward to justify benchmark approval.
"""

from __future__ import annotations

import torch


def initialize_model_parameters(model, example_batch):
    """Run a no-gradient initialization forward before creating an optimizer.

    The caller must move the model and batch to the desired device first.
    The original model training/evaluation state is restored afterward.
    """
    was_training = model.training

    try:
        model.eval()
        with torch.no_grad():
            model(example_batch)
    finally:
        model.train(was_training)

    return model


def optimizer_parameter_coverage(model, optimizer):
    """Identify missing, extra, or duplicate optimizer parameter references."""
    trainable = {
        id(param): name
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    optimizer_ids = [
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    ]

    optimizer_set = set(optimizer_ids)

    missing = sorted(
        name
        for param_id, name in trainable.items()
        if param_id not in optimizer_set
    )

    extra = sorted(
        param_id
        for param_id in optimizer_set
        if param_id not in trainable
    )

    duplicate_count = len(optimizer_ids) - len(optimizer_set)

    return {
        "trainable_parameter_tensors": len(trainable),
        "optimizer_parameter_tensors": len(optimizer_ids),
        "missing_parameters": missing,
        "extra_parameter_ids": extra,
        "duplicate_parameter_references": duplicate_count,
        "complete": not missing and not extra and duplicate_count == 0,
    }


def assert_optimizer_complete(model, optimizer):
    result = optimizer_parameter_coverage(model, optimizer)

    if not result["complete"]:
        raise RuntimeError(
            "Optimizer parameter registration incomplete: "
            f"{result}"
        )

    return result
