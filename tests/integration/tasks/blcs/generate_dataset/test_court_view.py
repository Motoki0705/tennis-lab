from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.base.generate_dataset import (
    CAMERA_VIEW_V2_SELECTOR,
    COURT_VIEW_METADATA_KEY,
    CourtKeypointContract,
    CourtViewRecord,
    resolve_court_keypoint_contract,
)
from src.tasks.blcs.generate_dataset.io.dataset_io import (
    BLCSDatasetWriter,
    load_scene,
)
from src.tasks.blcs.generate_dataset.scene_generator import (
    BLCSSceneGenerator,
    GeneratorConfig,
)
from tests.support.tasks.blcs.generate_dataset.court_view_fixtures import _scene, _view


def _write_v2_scene(
    tmp_path: Path,
) -> tuple[Path, CourtKeypointContract, CourtViewRecord]:
    generator = BLCSSceneGenerator.__new__(BLCSSceneGenerator)
    contract = resolve_court_keypoint_contract(CAMERA_VIEW_V2_SELECTOR)
    generator.config = cast(
        GeneratorConfig,
        SimpleNamespace(court_keypoint_contract=contract),
    )
    camera = generator._camera_view_to_data(_view(12.0), camera_id="cam_0")
    assert camera.court_view is not None
    writer = BLCSDatasetWriter(tmp_path, court_keypoint_contract=contract)
    scene_path = writer.save_scene(_scene(camera))
    writer.save_meta_json()
    return scene_path, contract, camera.court_view


def test_v2_writer_reader_publish_and_validate_camera_record(tmp_path: Path) -> None:
    scene_path, contract, expected_view = _write_v2_scene(tmp_path)

    loaded = load_scene(scene_path, court_keypoint_contract=contract)
    assert loaded["court_keypoint_contract"] == contract
    assert loaded["cameras"][0]["court_view"] == expected_view

    metadata = json.loads((scene_path / "meta.json").read_text(encoding="utf-8"))
    metadata.pop(COURT_VIEW_METADATA_KEY)
    (scene_path / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="court_keypoint_views"):
        load_scene(scene_path, court_keypoint_contract=contract)


def test_v2_reader_rejects_scalar_camera_count_mismatch(tmp_path: Path) -> None:
    scene_path, contract, _ = _write_v2_scene(tmp_path)
    scalars_path = scene_path / "scalars.json"
    scalars = json.loads(scalars_path.read_text(encoding="utf-8"))
    scalars["num_cameras"] = 2
    scalars_path.write_text(json.dumps(scalars), encoding="utf-8")

    with pytest.raises(ValueError, match="num_cameras must exactly match"):
        load_scene(scene_path, court_keypoint_contract=contract)


def test_v2_reader_rejects_scene_header_camera_count_mismatch(tmp_path: Path) -> None:
    scene_path, contract, _ = _write_v2_scene(tmp_path)
    metadata_path = scene_path / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["num_cameras"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="num_cameras must exactly match"):
        load_scene(scene_path, court_keypoint_contract=contract)


def test_v2_reader_rejects_unstable_camera_slot_id(tmp_path: Path) -> None:
    scene_path, contract, _ = _write_v2_scene(tmp_path)
    metadata_path = scene_path / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    court_views = metadata[COURT_VIEW_METADATA_KEY]
    assert isinstance(court_views, list)
    assert isinstance(court_views[0], dict)
    court_views[0]["camera_id"] = "camera_from_another_scene"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="camera slot 0 requires stable ID 'cam_0'"):
        load_scene(scene_path, court_keypoint_contract=contract)


def test_v2_reader_rejects_camera_center_mismatch_before_array_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene_path, contract, _ = _write_v2_scene(tmp_path)
    scalars_path = scene_path / "scalars.json"
    scalars = json.loads(scalars_path.read_text(encoding="utf-8"))
    camera_params = scalars["cam_0_params"]
    assert isinstance(camera_params, dict)
    camera_params["C"] = [3.0, 13.0, 5.0]
    scalars_path.write_text(json.dumps(scalars), encoding="utf-8")

    def _forbid_array_payload(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("BLCS arrays were read before CourtKP20 headers.")

    monkeypatch.setattr(np, "load", _forbid_array_payload)

    with pytest.raises(ValueError, match="camera center does not exactly match"):
        load_scene(scene_path, court_keypoint_contract=contract)
