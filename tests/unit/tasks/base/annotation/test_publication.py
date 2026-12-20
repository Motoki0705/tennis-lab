"""Ownership and immutability at the shared directory publication boundary."""

from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import write_document
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.publication import publish_directory
from tests.support.tasks.base.annotation.publication_fixtures import Snapshot


def test_foreign_or_unowned_staging_is_never_deleted(tmp_path: Path):
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    intent = write_document(
        layout, layout.path("campaigns", "intent.json"), Snapshot(value=1)
    )
    staging = tmp_path / "data/player_detection/.example.staging"
    staging.mkdir(parents=True)
    sentinel = staging / "keep.txt"
    sentinel.write_text("another publication")

    def build(*_):
        pytest.fail("foreign staging must not run a builder")

    def validate(*_):
        pytest.fail("foreign staging must not be read as a snapshot")

    with pytest.raises(ValueError, match="no verifiable owner"):
        publish_directory(
            layout,
            "player_detection/example",
            intent,
            kind=Snapshot,
            build=build,
            validate=validate,
        )
    assert sentinel.read_text() == "another publication"
    owner = intent.model_copy(update={"digest": "f" * 64})
    (staging / "owner.json").write_bytes(owner.canonical_bytes())
    with pytest.raises(ValueError, match="owned by another"):
        publish_directory(
            layout,
            "player_detection/example",
            intent,
            kind=Snapshot,
            build=build,
            validate=validate,
        )
    assert sentinel.exists()


def test_symlinked_staging_is_rejected(tmp_path: Path):
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    intent = write_document(
        layout, layout.path("campaigns", "intent.json"), Snapshot(value=1)
    )
    parent = tmp_path / "data/player_detection"
    parent.mkdir(parents=True)
    outside = tmp_path / "untouched"
    outside.mkdir()
    (parent / ".example.staging").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        publish_directory(
            layout,
            "player_detection/example",
            intent,
            kind=Snapshot,
            build=lambda *_: Snapshot(value=1),
            validate=lambda *_: None,
        )
    assert list(outside.iterdir()) == []
