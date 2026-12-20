"""New query artifacts are explicit; original T is validated before transfer."""

from unittest.mock import patch

import pytest
import torch

from src.tasks.ball_detection.model_io.mdd_temporal import (
    build_temporal_model,
    temporal_forward,
)
from src.tasks.ball_detection.models.mdd import (
    DeepMDDQueryDetector,
)
from tests.support.tasks.ball_detection.temporal import small_mhc_model, small_model


def test_mhc_configuration_cannot_instantiate_a_legacy_single_query_detector() -> None:
    with pytest.raises(ValueError, match="mHC"):
        DeepMDDQueryDetector(small_mhc_model())


@pytest.mark.parametrize("architecture", ["dpt", "query"])
def test_rejects_wrong_external_input_before_forward(architecture: str) -> None:
    model = build_temporal_model(small_model(architecture, frames=64))
    timestamps = torch.arange(64)[None].float()
    rgb = torch.zeros(1, 64, 3, 8, 8, dtype=torch.uint8)
    with patch.object(model, "forward") as forward:
        with pytest.raises(ValueError, match="RGB"):
            temporal_forward(model, rgb.float(), timestamps)
        with pytest.raises(ValueError, match="increase"):
            temporal_forward(model, rgb, timestamps.flip(1))
        forward.assert_not_called()
