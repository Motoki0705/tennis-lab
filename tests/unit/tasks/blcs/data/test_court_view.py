"""Court-frame resolution of BLCS samples."""

from __future__ import annotations

import pytest

from src.tasks.base.generate_dataset import (
    build_physical_court_provenance,
    resolve_court_keypoint_contract,
)
from src.tasks.blcs.data.court_view import resolve_blcs_sample_court_frame


def test_physical_sample_frame_uses_identity_provenance() -> None:
    frame = resolve_blcs_sample_court_frame(
        selected_camera_indices=(),
        court_views=(),
        contract=resolve_court_keypoint_contract("physical_v1"),
    )
    assert frame.selected_views == ()
    assert frame.provenance == build_physical_court_provenance()


def test_sample_frame_rejects_non_physical_court_keypoint_contract() -> None:
    with pytest.raises(ValueError, match="only support physical_v1"):
        resolve_blcs_sample_court_frame(
            selected_camera_indices=(),
            court_views=(),
            contract=resolve_court_keypoint_contract("camera_view_v2"),
        )
