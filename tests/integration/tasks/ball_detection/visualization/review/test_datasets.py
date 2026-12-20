from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.support.tasks.ball_detection.visualization.review.datasets_fixtures import (
    catalog_for,
    web_root,
)
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_clip_dataset as make_clip_dataset,
)


def test_clip_discovery_and_multi_instance_labels(
    tmp_path: Path, make_clip_dataset: Callable[..., Path]
) -> None:
    make_clip_dataset(web_root(tmp_path))
    # Unpublished versions without metadata are not discoverable.
    (tmp_path / "ball_detection" / "building").mkdir(parents=True)

    catalog = catalog_for(tmp_path)
    entries = {entry.spec.id: entry for entry in catalog.entries()}
    tracknet = entries["web"]
    assert tracknet.available
    assert tracknet.count == 1
    ref = catalog.refs("web")[0]
    assert ref.id == "web::chat_annotation/game1__Clip1"
    assert ref.frames == 6

    scene = catalog.resolve("web", "chat_annotation/game1__Clip1")
    assert scene.mode == "temporal"
    assert scene.original_size(0) == (64, 48)
    labels = scene.labels(0)
    assert len(labels) == 1
    assert labels[0].x == 10.0 and labels[0].y == 20.0
    assert scene.read_rgb(3).shape == (48, 64, 3)


def test_multi_instance_and_negative_rows_are_preserved(
    tmp_path: Path, make_clip_dataset: Callable[..., Path]
) -> None:
    # Two visible balls plus an explicitly annotated negative row: the parser
    # must keep both instances and must not invent a row for the negative.
    make_clip_dataset(
        web_root(tmp_path),
        extra_rows=[
            {
                "file name": "0000.jpg",
                "instance id": "b002",
                "visibility": 1,
                "x-coordinate": 30,
                "y-coordinate": 40,
            },
            {
                "file name": "0001.jpg",
                "instance id": "",
                "visibility": 0,
                "x-coordinate": "",
                "y-coordinate": "",
            },
        ],
    )
    scene = catalog_for(tmp_path).resolve("web", "chat_annotation/game1__Clip1")
    first = scene.labels(0)
    assert {label.instance_id for label in first} == {"b001", "b002"}
    # The negative row carries an empty instance id and no coordinates, so it
    # must not be turned into a phantom second instance.
    second = scene.labels(1)
    assert [label.instance_id for label in second] == ["b001"]
    assert all(label.visibility > 0 for label in second)


def test_search_and_paging(
    tmp_path: Path, make_clip_dataset: Callable[..., Path]
) -> None:
    make_clip_dataset(web_root(tmp_path), clips=3, frames=4)
    refs = catalog_for(tmp_path).refs("web")
    assert [ref.local_id for ref in refs] == [
        "chat_annotation/game1__Clip1",
        "chat_annotation/game1__Clip2",
        "chat_annotation/game1__Clip3",
    ]
    assert [ref.frames for ref in refs] == [4, 4, 4]


@pytest.mark.parametrize("reader", ["read_rgb", "read_jpeg"])
def test_frame_read_rechecks_the_root_boundary(tmp_path: Path, make_clip_dataset: Callable[..., Path], reader: str) -> None:
    make_clip_dataset(web_root(tmp_path))
    scene = catalog_for(tmp_path).resolve("web", "chat_annotation/game1__Clip1")
    shard = tmp_path / "ball_detection" / "web" / "shards" / "chat_annotation+game1__Clip1.bin"
    secret = tmp_path / "outside.bin"
    secret.write_bytes(shard.read_bytes())
    shard.unlink()
    shard.symlink_to(secret)
    with pytest.raises(ValueError, match="resolves outside"):
        getattr(scene, reader)(0)


def test_preview_supervision_reused_until_catalog_refresh(tmp_path: Path, make_clip_dataset: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from src.tasks.ball_detection.visualization.review import datasets

    make_clip_dataset(web_root(tmp_path), clips=2)
    resolve = Mock(wraps=datasets.BallReviewIndex)
    monkeypatch.setattr(datasets, "BallReviewIndex", resolve)
    catalog = catalog_for(tmp_path)
    for _ in range(3):
        for ref in catalog.refs("web"):
            assert catalog.resolve("web", ref.local_id).supervised(0)
    assert resolve.call_count == 1
    catalog.refresh()
    assert catalog.resolve("web", "chat_annotation/game1__Clip1").supervised(0)
    assert resolve.call_count == 2


def test_image_serves_identical_jpeg_without_codec_round_trip(tmp_path: Path, make_clip_dataset: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    from src.tasks.ball_detection.visualization.inference.service import (
        DetectionService,
    )

    make_clip_dataset(web_root(tmp_path))
    service = DetectionService(tmp_path, data_root=tmp_path)
    frames = service.dataset_catalog.resolve("web", "chat_annotation/game1__Clip1")
    expected = frames.clip[2].image.read_jpeg()
    def unexpected_codec(*args: object, **kwargs: object) -> None:
        raise AssertionError("Image serving must preserve the stored JPEG bytes")
    monkeypatch.setattr(cv2, "imdecode", unexpected_codec)
    monkeypatch.setattr(cv2, "imencode", unexpected_codec)
    assert service.image("web::chat_annotation/game1__Clip1", 2) == expected
