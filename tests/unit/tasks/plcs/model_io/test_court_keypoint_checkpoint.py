from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from src.tasks.base.generate_dataset import (
    MissingCourtKeypointMetadataError,
    resolve_court_keypoint_contract,
)
from src.tasks.plcs.model_io.court_keypoint_checkpoint import (
    prepare_plcs_checkpoint_court_keypoint_config,
    write_plcs_checkpoint_court_keypoints,
)


def test_checkpoint_marker_and_saved_selector_must_match_exactly() -> None:
    physical = resolve_court_keypoint_contract("physical_v1")
    checkpoint: dict[str, object] = {}
    write_plcs_checkpoint_court_keypoints(checkpoint, physical)
    config = OmegaConf.create({"court_keypoints": {"selector": "physical_v1"}})
    resolved, restored = prepare_plcs_checkpoint_court_keypoint_config(
        checkpoint, config, physical
    )
    assert resolved.court_keypoints.selector == "physical_v1"
    assert restored == physical
    wrong = OmegaConf.create({"court_keypoints": {"selector": "camera_view_v2"}})
    with pytest.raises(ValueError, match="physical_v1"):
        prepare_plcs_checkpoint_court_keypoint_config(checkpoint, wrong, physical)


def test_metadata_free_checkpoint_requires_explicit_physical_runtime() -> None:
    legacy_config = OmegaConf.create({"model": {"name": "legacy"}})
    with pytest.raises(MissingCourtKeypointMetadataError):
        prepare_plcs_checkpoint_court_keypoint_config({}, legacy_config, None)

    resolved, contract = prepare_plcs_checkpoint_court_keypoint_config(
        {},
        legacy_config,
        resolve_court_keypoint_contract("physical_v1"),
    )
    assert resolved.court_keypoints.selector == "physical_v1"
    assert contract.selector == "physical_v1"
