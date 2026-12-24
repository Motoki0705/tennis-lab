"""Offsets measured by the recording app apply only to the videos they describe."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from src.tennis_scene.human_annotation.initialization import load_or_create_project
from tests.support.tennis_scene.human_annotation.initialization_fixtures import (
    runtime as runtime,
)

READ_TIME = "src.tennis_scene.human_annotation.initialization.read_creation_time"


def write_capture(runtime, *, offsets=(1.25, 0.0), ok=True, **changes):
    cameras = [
        {
            "camera_id": camera_id,
            "offset_sec": offset,
            "size": path.stat().st_size,
        }
        for camera_id, path, offset in zip(
            runtime.camera_ids, runtime.video_paths, offsets, strict=True
        )
    ]
    document = {
        "schema_version": 1,
        "created_by": "gopro-lab",
        "sync": {"ok": ok, "method": "gps+audio", "note": "差 12ms"},
        "cameras": cameras,
    } | changes
    path = runtime.export.layout.root / "capture.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return cameras


def test_measured_offsets_are_used_once_and_not_reread(runtime):
    write_capture(runtime)
    with patch(READ_TIME, side_effect=AssertionError("Must use the measurement")):
        project, notice = load_or_create_project(runtime)
    assert [s.offset_sec for s in project.sources] == [1.25, 0.0]
    assert notice is not None and not notice.warning
    assert "gps+audio" in notice.message

    # The saved annotation is authoritative from now on.
    write_capture(runtime, offsets=(9.0, 0.0))
    resumed, notice = load_or_create_project(runtime)
    assert [s.offset_sec for s in resumed.sources] == [1.25, 0.0]
    assert notice is None


def test_uncertain_measurement_is_reported_and_recording_time_used(runtime):
    write_capture(runtime, ok=False)
    start = datetime(2026, 12, 24, tzinfo=UTC)
    with patch(READ_TIME, side_effect=[start, start + timedelta(seconds=3)]):
        project, notice = load_or_create_project(runtime)
    assert [s.offset_sec for s in project.sources] == [3, 0]
    assert notice is not None and notice.warning
    assert "差 12ms" in notice.message


@pytest.mark.parametrize(
    "break_document, message",
    [
        (lambda c: {"created_by": "human"}, "対応していない"),
        (lambda c: {"cameras": c[:1]}, "カメラが一致しません"),
        (lambda c: {"cameras": [c[0], c[0]]}, "カメラが一致しません"),
        (lambda c: {"cameras": [c[0] | {"size": -1}, c[1]]}, "撮影記録と違います"),
        (lambda c: {"cameras": [c[0] | {"offset_sec": -1}, c[1]]}, "時差が不正"),
        (lambda c: {"cameras": [c[0] | {"offset_sec": float("nan")}, c[1]]}, "不正"),
        (lambda c: {"sync": {"ok": "yes", "method": "", "note": ""}}, "sync.ok"),
    ],
)
def test_mismatched_record_stops_instead_of_guessing(runtime, break_document, message):
    write_capture(runtime, **break_document(write_capture(runtime)))
    with pytest.raises(ValueError, match=message):
        load_or_create_project(runtime)
    assert not runtime.export.layout.sync_json.exists()
