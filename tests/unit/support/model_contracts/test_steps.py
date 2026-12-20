"""Staged optimizers retain frozen tensors while connectivity changes by phase."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.support.model_contracts.parameters import (
    OptimizerContract,
    ParameterContract,
    assert_optimizer_coverage,
)


def test_frozen_optimizer_ownership_must_be_explicit():
    model = nn.ParameterDict(
        {
            "encoder": nn.Parameter(torch.ones(2), requires_grad=False),
            "head": nn.Parameter(torch.ones(2)),
        }
    )
    parameters = ParameterContract(
        frozenset({"head"}), frozenset({"encoder"}), frozenset()
    )
    contract = OptimizerContract(
        "generator", frozenset({"encoder", "head"}), {"head": frozenset({"head"})}
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(AssertionError, match="optimizer union.*unexpected=.*encoder"):
        assert_optimizer_coverage(model, parameters, [optimizer], [contract])
    assert_optimizer_coverage(
        model,
        replace(parameters, optimizer_frozen=parameters.frozen),
        [optimizer],
        [contract],
    )
    with pytest.raises(AssertionError, match="optimizer_frozen must be frozen"):
        replace(parameters, optimizer_frozen=frozenset({"head"})).validate(model)
