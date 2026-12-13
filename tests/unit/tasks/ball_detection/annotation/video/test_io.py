"""Immutable annotation files and their binding to the registered video."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.tasks.ball_detection.annotation.video import (
    VideoAnnotationInput,
    VideoBallAnnotation,
    read_annotation,
    summarize_annotation,
    write_annotation,
)
from src.tasks.base.annotation.artifacts import verify_reference
from src.tasks.base.annotation.paths import AnnotationLayout


def test_native_pixels_and_input_mapping_survive_immutable_save(
    tmp_path: Path,
    annotation_data: dict[str, Any],
    expected_input: VideoAnnotationInput,
) -> None:
    annotation_data["frames"][0]["position"].update(x=136.0, y=0.0)
    annotation = VideoBallAnnotation.model_validate_json(json.dumps(annotation_data))
    layout = AnnotationLayout.testing(tmp_path / "store")
    path = layout.path("annotations", "cam7-east", "revision-0.json")
    reference = write_annotation(
        layout, path, annotation, expected_input=expected_input
    )
    assert verify_reference(layout, reference) == path
    saved = json.loads(path.read_text())
    assert saved == annotation_data
    assert saved["frames"][1]["position"] == {
        "x": 91.75,
        "y": 15.5,
        "provenance": {"kind": "interpolated", "support_frames": [41, 43]},
    }
    reloaded = read_annotation(path, expected_input=expected_input)
    assert reloaded.frames[0].position is not None
    assert (reloaded.frames[0].position.x, reloaded.frames[0].position.y) == (
        136.0,
        0.0,
    )
    assert (
        write_annotation(layout, path, reloaded, expected_input=expected_input)
        == reference
    )
    with pytest.raises(ValueError, match="unprocessed"):
        read_annotation(path, require_complete=True)
    revised = VideoBallAnnotation.model_validate_json(
        path.read_bytes().replace(b'"state":"unprocessed"', b'"state":"unknown"')
    )
    with pytest.raises(ValueError, match="immutable document"):
        write_annotation(layout, path, revised)
    next_path = layout.path("annotations", "cam7-east", "revision-1.json")
    write_annotation(
        layout, next_path, revised, expected_input=expected_input, require_complete=True
    )
    assert summarize_annotation(
        read_annotation(next_path, require_complete=True)
    ).complete
    assert read_annotation(path).frames[-1].state == "unprocessed"


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["source"].update(camera_id="cam2-west"),
        lambda d: d["source"].update(recording_id="match/recording-blue"),
        lambda d: d["source"].update(media_sha256="1a" * 32),
        lambda d: d["source"].update(width=139),
        lambda d: d["source"].update(time_base="1/48000"),
        lambda d: d["target"].update(track_id="rally-blue"),
        lambda d: d["frames"][2].update(pts=12015),
    ],
)
def test_reader_and_writer_reject_same_length_input_substitution(
    tmp_path: Path,
    annotation_data: dict[str, Any],
    expected_input: VideoAnnotationInput,
    change: Callable[[dict[str, Any]], None],
) -> None:
    change(annotation_data)
    path = tmp_path / "foreign.json"
    path.write_text(json.dumps(annotation_data))
    with pytest.raises(ValueError, match="differs from the expected input"):
        read_annotation(path, expected_input=expected_input)
    foreign = VideoBallAnnotation.model_validate_json(path.read_bytes())
    layout = AnnotationLayout.testing(tmp_path / "store")
    destination = layout.path("annotations", "bad.json")
    with pytest.raises(ValueError, match="differs from the expected input"):
        write_annotation(layout, destination, foreign, expected_input=expected_input)
    assert not layout.root.exists()


def test_writer_revalidates_unchecked_copies_before_writing(
    tmp_path: Path, annotation: VideoBallAnnotation
) -> None:
    invalid = annotation.model_copy(update={"frames": annotation.frames[:-1]})
    layout = AnnotationLayout.testing(tmp_path / "store")
    path = layout.path("annotations", "invalid.json")
    with pytest.raises(ValueError, match="every source frame"):
        write_annotation(layout, path, invalid)
    assert not layout.root.exists()
