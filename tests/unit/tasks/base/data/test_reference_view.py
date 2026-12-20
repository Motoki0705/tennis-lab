"""Stable camera ID and reference-view selection contract tests."""

from __future__ import annotations

from copy import deepcopy

import pytest

from src.tasks.base.data.reference_view import (
    ReferenceViewSelection,
    ReferenceViewSelectionError,
    StableCameraIdTable,
    StableCameraIdTableError,
)
from src.tasks.base.generate_dataset.court_view import (
    CAMERA_VIEW_V2_SELECTOR,
    CameraCourtViewError,
    build_court_view_record,
    resolve_court_keypoint_contract,
)


def _views() -> tuple[object, ...]:
    contract = resolve_court_keypoint_contract(CAMERA_VIEW_V2_SELECTOR)
    return (
        build_court_view_record(
            camera_id="camera_10",
            camera_center_court_m=(1.0, -4.0, 2.0),
            contract=contract,
        ),
        build_court_view_record(
            camera_id="camera_2",
            camera_center_court_m=(-1.0, 5.0, 2.0),
            contract=contract,
        ),
    )


def test_complete_scene_table_is_collision_free_and_not_subset_ranked() -> None:
    table = StableCameraIdTable.from_complete_scene_camera_ids(
        ("z_unused", "camera_2", "camera_10")
    )

    assert table.camera_ids == ("camera_10", "camera_2", "z_unused")
    assert table.encode_many(("camera_2", "z_unused")) == (1, 2)
    assert table.decode(1) == "camera_2"
    assert StableCameraIdTable.from_mapping(table.to_dict()) == table


@pytest.mark.parametrize(
    "camera_ids",
    [(), ("",), ("camera_0", "camera_0")],
)
def test_complete_scene_table_rejects_invalid_canonical_ids(
    camera_ids: tuple[str, ...],
) -> None:
    with pytest.raises(StableCameraIdTableError):
        StableCameraIdTable.from_complete_scene_camera_ids(camera_ids)


def test_table_rejects_unsorted_direct_construction_unknown_and_padding() -> None:
    with pytest.raises(StableCameraIdTableError, match="lexicographic"):
        StableCameraIdTable(("camera_2", "camera_10"))
    table = StableCameraIdTable.from_complete_scene_camera_ids(("a", "b"))
    with pytest.raises(StableCameraIdTableError, match="absent"):
        table.encode("c")
    with pytest.raises(StableCameraIdTableError, match="Camera rank"):
        table.decode(-1)


def test_table_mapping_is_exact_and_does_not_infer_order() -> None:
    document = StableCameraIdTable.from_complete_scene_camera_ids(("b", "a")).to_dict()
    document["extra"] = True
    with pytest.raises(StableCameraIdTableError, match="exactly"):
        StableCameraIdTable.from_mapping(document)

    unsorted = deepcopy(document)
    del unsorted["extra"]
    unsorted["camera_ids"] = ["b", "a"]
    with pytest.raises(StableCameraIdTableError, match="lexicographic"):
        StableCameraIdTable.from_mapping(unsorted)

    invalid_version = deepcopy(unsorted)
    invalid_version["camera_ids"] = ["a", "b"]
    invalid_version["schema_version"] = True
    with pytest.raises(StableCameraIdTableError, match="schema_version"):
        StableCameraIdTable.from_mapping(invalid_version)


def test_selection_resolves_reference_after_reorder_without_changing_identity() -> None:
    raw_views = _views()
    first, second = raw_views
    table = StableCameraIdTable.from_complete_scene_camera_ids(
        ("camera_2", "unused", "camera_10")
    )
    selection = ReferenceViewSelection.create(
        stable_camera_id_table=table,
        selected_views=(first, second),  # type: ignore[arg-type]
        reference_camera_id="camera_2",
    )
    reordered = ReferenceViewSelection.create(
        stable_camera_id_table=table,
        selected_views=(second, first),  # type: ignore[arg-type]
        reference_camera_id="camera_2",
    )

    assert selection.reference_camera_id == reordered.reference_camera_id == "camera_2"
    assert selection.selected_camera_ids == ("camera_10", "camera_2")
    assert reordered.selected_camera_ids == ("camera_2", "camera_10")
    assert selection.provenance.reference_camera_local_index == 1
    assert reordered.provenance.reference_camera_local_index == 0
    assert selection.provenance.reference_from_physical == (
        reordered.provenance.reference_from_physical
    )


def test_selection_rejects_reference_missing_from_selected_or_complete_table() -> None:
    first, second = _views()
    table = StableCameraIdTable.from_complete_scene_camera_ids(
        ("camera_10", "camera_2")
    )
    with pytest.raises(ReferenceViewSelectionError, match="not in selected"):
        ReferenceViewSelection.create(
            stable_camera_id_table=table,
            selected_views=(first, second),  # type: ignore[arg-type]
            reference_camera_id="missing",
        )
    incomplete = StableCameraIdTable.from_complete_scene_camera_ids(("camera_10",))
    with pytest.raises(ReferenceViewSelectionError, match="absent"):
        ReferenceViewSelection.create(
            stable_camera_id_table=incomplete,
            selected_views=(first, second),  # type: ignore[arg-type]
            reference_camera_id="camera_10",
        )


def test_mid_plane_camera_is_rejected_by_geometry_authority() -> None:
    with pytest.raises(CameraCourtViewError, match="mid-plane"):
        build_court_view_record(
            camera_id="mid",
            camera_center_court_m=(0.0, 0.0, 2.0),
            contract=resolve_court_keypoint_contract(CAMERA_VIEW_V2_SELECTOR),
        )
