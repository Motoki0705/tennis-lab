"""Tests for fail-closed BLCS checkpoint composition metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.tasks.base.generate_dataset import (
    CourtKeypointContractMismatchError,
    MissingCourtKeypointMetadataError,
    resolve_court_keypoint_contract,
)
from src.tasks.base.model_io import write_model_artifact_court_keypoint_contract
from src.tasks.blcs.model_io.checkpoints import (
    load_checkpoint_config,
    load_checkpoint_runtime,
)
from tests.support.tasks.blcs.model_io.checkpoints_fixtures import (
    _axial_model_config,
    _contract,
)


def test_checkpoint_requires_explicit_composition_config(tmp_path: Path) -> None:
    checkpoint = tmp_path / "missing_config.ckpt"
    torch.save({"state_dict": {}, **_contract()}, checkpoint)

    with pytest.raises(RuntimeError, match=r"hyper_parameters\.config is required"):
        load_checkpoint_config(checkpoint)


def test_checkpoint_rejects_missing_normalization_contract(tmp_path: Path) -> None:
    checkpoint = tmp_path / "old.ckpt"
    torch.save({"hyper_parameters": {"config": {}}}, checkpoint)

    with pytest.raises(ValueError, match="missing.*court_coordinate_normalization"):
        load_checkpoint_config(checkpoint)


def test_checkpoint_rejects_retired_court_keypoint_contract(tmp_path: Path) -> None:
    path = tmp_path / "retired.ckpt"
    contract = resolve_court_keypoint_contract("camera_view_v2")
    checkpoint: dict[str, object] = {
        "hyper_parameters": {
            "config": {
                "model": _axial_model_config(),
                "court_keypoints": {"selector": "camera_view_v2"},
            }
        },
        **_contract(),
    }
    write_model_artifact_court_keypoint_contract(checkpoint, contract)
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="physical_v1"):
        load_checkpoint_runtime(path)
    with pytest.raises(CourtKeypointContractMismatchError):
        load_checkpoint_runtime(path, runtime_court_keypoints="physical_v1")


def test_camera_view_checkpoint_never_accepts_missing_marker(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "missing_court_view.ckpt"
    checkpoint: dict[str, object] = {
        "hyper_parameters": {
            "config": {
                "court_keypoints": {"selector": "camera_view_v2"},
            }
        },
        **_contract(),
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(MissingCourtKeypointMetadataError, match="metadata is absent"):
        load_checkpoint_runtime(checkpoint_path)
