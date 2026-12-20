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
    write_annotation,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from tests.unit.tasks.ball_detection.annotation.video.conftest import (
    annotation as annotation,
)
from tests.unit.tasks.ball_detection.annotation.video.conftest import (
    annotation_data as annotation_data,
)
from tests.unit.tasks.ball_detection.annotation.video.conftest import (
    expected_input as expected_input,
)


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
