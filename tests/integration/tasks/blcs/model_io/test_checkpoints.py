from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.tasks.base.generate_dataset import (
    MissingCourtKeypointMetadataError,
    resolve_court_keypoint_contract,
)
from src.tasks.blcs.model_io.checkpoints import (
    load_checkpoint_config,
    load_checkpoint_runtime,
)
from tests.support.tasks.blcs.model_io.checkpoints_fixtures import (
    _axial_model_config,
    _contract,
)


def test_checkpoint_returns_the_recorded_composition_config(tmp_path: Path) -> None:
    checkpoint = tmp_path / "configured.ckpt"
    config = {"model": _axial_model_config()}
    torch.save({"hyper_parameters": {"config": config}, **_contract()}, checkpoint)

    assert load_checkpoint_config(checkpoint) == config


def test_metadata_free_court_checkpoint_is_explicit_physical_v1_only(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "legacy_court.ckpt"
    torch.save(
        {
            "hyper_parameters": {"config": {"model": _axial_model_config()}},
            **_contract(),
        },
        checkpoint,
    )
    checkpoint_bytes = checkpoint.read_bytes()

    with pytest.raises(MissingCourtKeypointMetadataError, match="metadata is absent"):
        load_checkpoint_runtime(checkpoint)
    with pytest.raises(MissingCourtKeypointMetadataError, match="physical_v1"):
        load_checkpoint_runtime(
            checkpoint,
            runtime_court_keypoints="camera_view_v2",
        )

    runtime = load_checkpoint_runtime(
        checkpoint,
        runtime_court_keypoints="physical_v1",
    )
    assert runtime.legacy_metadata_free is True
    assert runtime.court_keypoint_contract == resolve_court_keypoint_contract(
        "physical_v1"
    )
    assert runtime.config["court_keypoints"]["selector"] == "physical_v1"
    assert checkpoint.read_bytes() == checkpoint_bytes
