from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from src.tennis_scene.human_annotation.initialization import (
    load_or_create_project,
)
from src.tennis_scene.human_annotation.project import (
    Clip,
)
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from tests.support.tennis_scene.human_annotation.initialization_fixtures import (
    runtime as runtime,
)


def test_initial_values_saved_and_manual_edits_survive_restart(runtime):
    start = datetime(2026, 7, 9, tzinfo=UTC)
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=[start, start + timedelta(seconds=12)],
    ):
        project, notice = load_or_create_project(runtime)
    assert notice and not notice.warning
    layout = runtime.export.layout
    saved, digest = load_annotation(layout)
    assert [s.offset_sec for s in saved.sources] == [12, 0]
    project.sources[0].offset_sec = 11.75
    project.clips.append(Clip("rally", 1, 2, key="clip_000"))
    save_annotation(layout, project, expected_digest=digest)
    before = {path: path.read_bytes() for path in layout.annotation_files}
    with patch(
        "src.tennis_scene.human_annotation.initialization.read_creation_time",
        side_effect=AssertionError("Must not probe existing projects"),
    ):
        resumed, notice = load_or_create_project(runtime)
    assert notice is None
    assert resumed.sources[0].offset_sec == 11.75
    assert resumed.clips == project.clips
    assert all(path.read_bytes() == content for path, content in before.items())
