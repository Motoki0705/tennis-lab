"""Construction guards of the BLCS predictor."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from src.tasks.base.generate_dataset import (
    CourtKeypointContract,
    CourtKeypointContractMismatchError,
    resolve_court_keypoint_contract,
)
from src.tasks.blcs.inference.predictor import BLCSPredictor
from src.tasks.blcs.model_io import TrajectoryBoundModelIO


@pytest.mark.parametrize(
    "court_keypoint_contract",
    ["camera_view_v2", resolve_court_keypoint_contract("camera_view_v2")],
    ids=["selector", "contract"],
)
def test_predictor_rejects_non_physical_court_keypoint_contract(
    court_keypoint_contract: CourtKeypointContract | str,
) -> None:
    # The contract is checked before the model is touched, so no model is built.
    model_io = cast(TrajectoryBoundModelIO, object())
    with pytest.raises(
        CourtKeypointContractMismatchError, match="only supports physical_v1"
    ):
        BLCSPredictor(
            model_io,
            torch.device("cpu"),
            court_keypoint_contract=court_keypoint_contract,
        )
