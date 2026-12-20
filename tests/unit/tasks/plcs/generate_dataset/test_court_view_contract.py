from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.base.generate_dataset import (
    CourtKeypointContractMismatchError,
    resolve_court_keypoint_contract,
)
from src.tasks.plcs.court_keypoint_contract import (
    PLCSCourtKeypointRuntimeConfig,
)
from src.tasks.plcs.generate_dataset.io.dataset_io import PLCSDatasetWriter
from tests.support.tasks.plcs.generate_dataset.court_view_contract_fixtures import (
    _scene_for_selector,
    _writer_for_selector,
    make_camera_view_scene,
)


def test_runtime_config_requires_explicit_court_selector() -> None:
    with pytest.raises(ValueError, match="court_keypoints"):
        PLCSCourtKeypointRuntimeConfig.from_config({})


def test_writer_rejects_camera_center_mismatch_before_array_payload(
    tmp_path: Path,
) -> None:
    contract = resolve_court_keypoint_contract("camera_view_v2")
    scene = make_camera_view_scene()
    scene.cameras[0].camera_params["C"] = [2.0, -15.0, 4.0]
    writer = PLCSDatasetWriter(
        tmp_path,
        court_keypoint_contract=contract,
    )
    writer.save_meta_json(config={})

    with pytest.raises(CourtKeypointContractMismatchError, match="does not match"):
        writer.save_scene(scene)

    assert not (tmp_path / "scenes" / "scene_000000").exists()


@pytest.mark.parametrize("explicit_none", [False, True])
def test_writer_requires_an_explicit_output_mode_for_v2_scene(
    tmp_path: Path,
    explicit_none: bool,
) -> None:
    scene = make_camera_view_scene()

    with pytest.raises(
        CourtKeypointContractMismatchError,
        match="requires an explicit CourtKP20 contract",
    ):
        if explicit_none:
            PLCSDatasetWriter(tmp_path, court_keypoint_contract=None)
        else:
            PLCSDatasetWriter(tmp_path)

    assert scene.court_keypoint_contract == resolve_court_keypoint_contract(
        "camera_view_v2"
    )
    assert list(tmp_path.iterdir()) == []


def test_writer_rejects_contract_mismatch_before_creating_scene(
    tmp_path: Path,
) -> None:
    writer = PLCSDatasetWriter(
        tmp_path,
        court_keypoint_contract=resolve_court_keypoint_contract("physical_v1"),
    )
    writer.save_meta_json(config={})

    with pytest.raises(CourtKeypointContractMismatchError, match="does not match"):
        writer.save_scene(make_camera_view_scene())

    assert not (tmp_path / "scenes" / "scene_000000").exists()


@pytest.mark.parametrize("selector", ["physical_v1", "camera_view_v2"])
def test_explicit_writer_rejects_scene_before_root_contract_publication(
    tmp_path: Path,
    selector: str,
) -> None:
    writer = _writer_for_selector(tmp_path, selector)

    with pytest.raises(
        CourtKeypointContractMismatchError,
        match="root metadata to be published before saving a scene",
    ):
        writer.save_scene(_scene_for_selector(selector, "scene_000000"))

    assert not (tmp_path / "meta.json").exists()
    assert not (tmp_path / "scenes" / "scene_000000").exists()
    assert writer.scene_records == []
    assert writer.scene_counter == 0


def test_legacy_writer_rejects_scene_and_camera_contract_records_atomically(
    tmp_path: Path,
) -> None:
    scene_with_contract = make_camera_view_scene()
    writer = PLCSDatasetWriter(tmp_path, legacy_metadata_free_v1=True)

    with pytest.raises(
        CourtKeypointContractMismatchError,
        match="scene CourtKP20 contract to be absent",
    ):
        writer.save_scene(scene_with_contract)
    assert not (tmp_path / "scenes" / "scene_000000").exists()

    scene_with_camera_record = make_camera_view_scene("scene_000001")
    scene_with_camera_record.court_keypoint_contract = None
    with pytest.raises(
        CourtKeypointContractMismatchError,
        match="every camera CourtKP20 record to be absent",
    ):
        writer.save_scene(scene_with_camera_record)
    assert not (tmp_path / "scenes" / "scene_000001").exists()


def test_writer_modes_are_mutually_exclusive_without_filesystem_side_effects(
    tmp_path: Path,
) -> None:
    with pytest.raises(CourtKeypointContractMismatchError, match="mutually exclusive"):
        PLCSDatasetWriter(
            tmp_path,
            court_keypoint_contract=resolve_court_keypoint_contract("physical_v1"),
            legacy_metadata_free_v1=True,
        )

    assert not (tmp_path / "scenes").exists()


@pytest.mark.parametrize(
    ("existing_selector", "requested_selector"),
    [
        ("physical_v1", "camera_view_v2"),
        ("camera_view_v2", "physical_v1"),
        ("physical_v1", None),
        ("camera_view_v2", None),
        (None, "physical_v1"),
        (None, "camera_view_v2"),
    ],
)
def test_writer_rejects_cross_contract_append_without_mutating_dataset(
    tmp_path: Path,
    existing_selector: str | None,
    requested_selector: str | None,
) -> None:
    _writer_for_selector(tmp_path, existing_selector).save_meta_json()
    root_metadata_before = (tmp_path / "meta.json").read_bytes()

    with pytest.raises(CourtKeypointContractMismatchError):
        _writer_for_selector(tmp_path, requested_selector)

    assert (tmp_path / "meta.json").read_bytes() == root_metadata_before
    assert not (tmp_path / "scenes" / "scene_000000").exists()


@pytest.mark.parametrize("selector", ["camera_view_v2", "physical_v1", None])
@pytest.mark.parametrize("nonempty_field", ["scenes", "stats"])
def test_writer_rejects_nonempty_root_metadata_without_scene_files(
    tmp_path: Path,
    selector: str | None,
    nonempty_field: str,
) -> None:
    _writer_for_selector(tmp_path, selector).save_meta_json()
    root_path = tmp_path / "meta.json"
    root_metadata = json.loads(root_path.read_text(encoding="utf-8"))
    if nonempty_field == "scenes":
        root_metadata["scenes"] = [{"scene_id": "missing_scene"}]
    else:
        root_metadata["stats"]["total_scenes"] = 1
    root_path.write_text(json.dumps(root_metadata, indent=2), encoding="utf-8")
    root_metadata_before = root_path.read_bytes()

    with pytest.raises(FileExistsError, match="does not support reopening"):
        _writer_for_selector(tmp_path, selector)

    assert root_path.read_bytes() == root_metadata_before
    assert list((tmp_path / "scenes").iterdir()) == []
