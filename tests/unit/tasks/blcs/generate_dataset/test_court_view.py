"""BLCS generator and artifact tests for the shared CourtKP20 contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.base.generate_dataset import (
    CAMERA_VIEW_V2_SELECTOR,
    PHYSICAL_V1_SELECTOR,
    CourtKeypointContractMismatchError,
    resolve_court_keypoint_contract,
)
from src.tasks.blcs.generate_dataset.io.dataset_io import (
    BLCSDatasetWriter,
)
from src.tasks.blcs.generate_dataset.scene_generator import (
    BLCSSceneGenerator,
    GeneratorConfig,
)
from src.utils.schema.court import COURT_KP20_HALF_TURN_INDEX
from tests.support.tasks.blcs.generate_dataset.court_view_fixtures import _scene, _view


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (PHYSICAL_V1_SELECTOR, tuple(range(20))),
        (CAMERA_VIEW_V2_SELECTOR, COURT_KP20_HALF_TURN_INDEX),
    ],
)
def test_camera_data_applies_selected_mapping_once(
    selector: str,
    expected: tuple[int, ...],
) -> None:
    generator = BLCSSceneGenerator.__new__(BLCSSceneGenerator)
    generator.config = cast(
        GeneratorConfig,
        SimpleNamespace(
            court_keypoint_contract=resolve_court_keypoint_contract(selector)
        ),
    )
    physical = _view(12.0)

    camera = generator._camera_view_to_data(physical, camera_id="cam_0")

    np.testing.assert_array_equal(
        camera.court_kp_uv,
        physical.court_kp_uv.numpy()[np.asarray(expected)],
    )
    np.testing.assert_array_equal(
        camera.court_kp_vis,
        physical.court_kp_vis.numpy()[np.asarray(expected)],
    )
    assert camera.court_view is not None
    assert camera.court_view.semantic_to_physical == expected


def test_writer_contract_mismatch_does_not_publish_partial_scene(
    tmp_path: Path,
) -> None:
    physical_contract = resolve_court_keypoint_contract(PHYSICAL_V1_SELECTOR)
    generator = BLCSSceneGenerator.__new__(BLCSSceneGenerator)
    generator.config = cast(
        GeneratorConfig,
        SimpleNamespace(court_keypoint_contract=physical_contract),
    )
    physical_camera = generator._camera_view_to_data(_view(12.0), camera_id="cam_0")
    writer = BLCSDatasetWriter(
        tmp_path,
        court_keypoint_contract=resolve_court_keypoint_contract(
            CAMERA_VIEW_V2_SELECTOR
        ),
    )
    root_metadata_before = (tmp_path / "meta.json").read_bytes()

    with pytest.raises(CourtKeypointContractMismatchError, match="uses"):
        writer.save_scene(_scene(physical_camera))

    assert (tmp_path / "meta.json").read_bytes() == root_metadata_before
    assert not (tmp_path / "scenes" / "scene_000000").exists()
    assert writer.scene_records == []
    assert writer.scene_counter == 0
