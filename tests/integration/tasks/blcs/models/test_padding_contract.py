from __future__ import annotations

import inspect
from collections.abc import Callable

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
def test_standard_model_uses_exact_five_tensor_padding_contract(
    build_model: Callable[[], nn.Module],
    build_inputs: Callable[[], dict[str, Tensor]],
) -> None:
    model = build_model()
    assert list(inspect.signature(model.forward).parameters) == [
        "ball_uv",
        "ball_vis",
        "court_kp",
        "court_vis",
        "padding_mask",
    ]

    inputs = build_inputs()
    model.eval()
    with torch.no_grad():
        output: dict[str, Tensor] = model(**inputs)

    frame_valid = ~inputs["padding_mask"]
    if frame_valid.ndim == 3:
        frame_valid = frame_valid.any(dim=1)
    assert torch.isfinite(output["position"]).all()
    assert not output["position"][~frame_valid].any()
