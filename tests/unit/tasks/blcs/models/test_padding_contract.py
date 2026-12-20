"""Public padding-mask contract tests for standard BLCS model families."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from tests.support.tasks.blcs.models.padding_contract_fixtures import (
    _axial_model,
    _multiview_inputs,
)


@pytest.mark.parametrize(
    ("build_model", "build_inputs"),
    [(_axial_model, _multiview_inputs)],
)
def test_padding_values_cannot_change_valid_standard_outputs(
    build_model: Callable[[], nn.Module],
    build_inputs: Callable[[], dict[str, Tensor]],
) -> None:
    torch.manual_seed(4)
    model = build_model().eval()
    inputs = build_inputs()
    changed: dict[str, Any] = {name: value.clone() for name, value in inputs.items()}
    padding_mask = inputs["padding_mask"]
    changed["ball_uv"][padding_mask] = 0.99
    if padding_mask.ndim == 3:
        court_padding = padding_mask.unsqueeze(-1).expand_as(inputs["court_vis"])
        changed["court_kp"][court_padding] = 0.01

    with torch.no_grad():
        baseline: dict[str, Tensor] = model(**inputs)
        modified: dict[str, Tensor] = model(**changed)

    frame_valid = ~padding_mask
    if frame_valid.ndim == 3:
        frame_valid = frame_valid.any(dim=1)
    torch.testing.assert_close(
        baseline["position"][frame_valid],
        modified["position"][frame_valid],
    )
