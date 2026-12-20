"""Unit tests for the ball-detection dataset catalog and frame access."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from src.tasks.ball_detection.visualization.review.datasets import (
    BallDatasetCatalogError,
    split_scene_id,
)
from tests.support.tasks.ball_detection.visualization.review.datasets_fixtures import (
    catalog_for,
    web_root,
)


def test_invalid_store_stays_visible_with_reason(tmp_path: Path) -> None:
    root = tmp_path / "ball_detection" / "web"
    root.mkdir(parents=True)
    (root / "clips.jsonl").write_text('{"schema_version": "broken"}')
    entry = {entry.spec.id: entry for entry in catalog_for(tmp_path).entries()}["web"]
    assert not entry.available
    assert entry.reason is not None and "hashes.json" in entry.reason


def test_path_traversal_and_unknown_scene_are_rejected(
    tmp_path: Path, make_clip_dataset: Callable[..., Path]
) -> None:
    make_clip_dataset(web_root(tmp_path))
    catalog = catalog_for(tmp_path)
    for candidate in (
        "../../etc/passwd",
        "game1/../../escape",
        "/etc/passwd",
        "chat_annotation/game1__Clip1/../../..",
    ):
        with pytest.raises(BallDatasetCatalogError):
            catalog.resolve("web", candidate)
    with pytest.raises(BallDatasetCatalogError, match="Unknown dataset"):
        catalog.resolve("nope", "chat_annotation/game1__Clip1")


def test_scene_id_requires_separator() -> None:
    assert split_scene_id("web::chat_annotation/game1__Clip1") == ("web", "chat_annotation/game1__Clip1")
    for bad in ("", "web", "::scene", "scene::"):
        with pytest.raises(BallDatasetCatalogError):
            split_scene_id(bad)


def test_frame_index_bounds_and_type(
    tmp_path: Path, make_clip_dataset: Callable[..., Path]
) -> None:
    make_clip_dataset(web_root(tmp_path))
    scene = catalog_for(tmp_path).resolve("web", "chat_annotation/game1__Clip1")
    with pytest.raises(IndexError, match="has no frame"):
        scene.name(6)
    with pytest.raises(ValueError, match="must be an int"):
        scene.labels(1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an int"):
        scene.original_size(True)  # type: ignore[arg-type]


def test_scene_order_is_natural_not_lexicographic(tmp_path: Path) -> None:
    from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip

    for name in ("Clip1", "Clip2", "Clip10"):
        write_web_clip(tmp_path / "ball_detection" / "web", f"chat_annotation/game1__{name}", [frame(0, ball())])
    refs = catalog_for(tmp_path).refs("web")
    assert [ref.local_id for ref in refs] == ["chat_annotation/game1__Clip1", "chat_annotation/game1__Clip2", "chat_annotation/game1__Clip10"]
