"""Immutable annotation files and their binding to the registered video."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.ball_detection.annotation.video import (
    VideoBallAnnotation,
    write_annotation,
)
from src.tasks.base.annotation.paths import AnnotationLayout


def test_writer_revalidates_unchecked_copies_before_writing(
    tmp_path: Path, annotation: VideoBallAnnotation
) -> None:
    invalid = annotation.model_copy(update={"frames": annotation.frames[:-1]})
    layout = AnnotationLayout.testing(tmp_path / "store")
    path = layout.path("annotations", "invalid.json")
    with pytest.raises(ValueError, match="every source frame"):
        write_annotation(layout, path, invalid)
    assert not layout.root.exists()
