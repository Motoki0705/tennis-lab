"""Initial sync is all-or-nothing; saved annotations are authoritative."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from src.tennis_scene.human_annotation.initialization import (
    initialize_recording_offsets,
    load_or_create_project,
)
from src.tennis_scene.human_annotation.project import (
    ClipSource,
    HumanAnnotationProject,
)
from src.utils.video.metadata import CreationTimeError
from tests.support.tennis_scene.human_annotation.initialization_fixtures import (
    runtime as runtime,
)


@pytest.mark.parametrize(
    "deltas, expected",
    [
        ([0, 7, 12], [12, 5, 0]),
        ([12, 0, 7], [0, 12, 5]),
        ([1, 1, 1], [0, 0, 0]),
        ([0.125, 0.5], [0.375, 0]),
        ([0], [0]),
    ],
)
def test_latest_recording_is_global_zero(tmp_path, deltas, expected):
    project = HumanAnnotationProject(
        match_id="match_001",
        sources=[
            ClipSource(tmp_path / f"{i}.mp4", f"cam{i}") for i in range(len(deltas))
        ],
    )
    start = datetime(2026, 7, 9, tzinfo=UTC)
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=[start + timedelta(seconds=d) for d in deltas],
    ):
        notice = initialize_recording_offsets(project)
    assert [s.offset_sec for s in project.sources] == expected
    assert not notice.warning


def test_failed_initialization_not_retried_even_with_zero_offsets_and_no_clips(
    runtime, caplog
):
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=[
            datetime(2026, 7, 9, tzinfo=UTC),
            CreationTimeError("creation_time がありません"),
        ],
    ):
        project, notice = load_or_create_project(runtime)
    assert notice and notice.warning
    assert "cam1" in notice.message
    assert "creation_time がありません" in caplog.text
    assert [s.offset_sec for s in project.sources] == [0, 0]
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=AssertionError("Must not retry"),
    ):
        resumed, notice = load_or_create_project(runtime)
    assert notice is None
    assert resumed == project


def test_all_failed_cameras_reported(runtime):
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=CreationTimeError("不正"),
    ):
        _, notice = load_or_create_project(runtime)
    assert notice is not None
    assert "cam0" in notice.message and "cam1" in notice.message


def test_existing_project_rejects_discovered_source_drift(runtime, tmp_path):
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=CreationTimeError("missing"),
    ):
        load_or_create_project(runtime)
    other = tmp_path / "data/other.mp4"
    other.touch()
    with pytest.raises(ValueError, match="一致"):
        load_or_create_project(
            replace(runtime, video_paths=(other, *runtime.video_paths[1:]))
        )
