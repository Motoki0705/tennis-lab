"""Source split and timeline rules for the retained input."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.annotation.migration.legacy_format.contracts import ClipManifest
from src.tasks.ball_detection.data.store import BallFrameStore, ClipRecord, Split
from src.tasks.event_vlm.web_events import __main__ as web_cli
from src.tasks.event_vlm.web_events.inventory import (
    verify_source_splits,
    verify_store_clip,
)


def record(clip_id: str, split: Split) -> ClipRecord:
    return ClipRecord(
        index=0,
        clip_id=clip_id,
        source="chat_annotation",
        group_id="same-youtube-video",
        camera_id=None,
        split=split,
        width=640,
        height=360,
        source_width=1920,
        source_height=1080,
        frame_count=2,
        time_base="1/1000",
        fps="50",
        has_events=False,
        track_ids=(),
        annotation_sha256="a" * 64,
        media_sha256="b" * 64,
    )


def test_same_youtube_video_cannot_have_two_splits() -> None:
    clips = [record("segment-a", "train"), record("segment-b", "test")]
    with pytest.raises(ValueError, match="crosses splits"):
        verify_source_splits(clips)


def test_inventory_output_cannot_write_below_the_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    store = tmp_path / "store"
    source.mkdir()
    store.mkdir()
    output = source / "inventory.json"
    args = web_cli._parser().parse_args(
        [
            "--source-root",
            str(source),
            "--ball-store",
            str(store),
            "inventory",
            "--output",
            str(output),
        ]
    )
    with pytest.raises(ValueError, match="outside the read-only source roots"):
        web_cli._execute(args)
    assert not output.exists()


def test_full_selection_is_explicit_and_excludes_partial_ids() -> None:
    args = [
        "--source-root",
        "/fixture/source",
        "--ball-store",
        "/fixture/store",
        "run",
        "--inventory",
        "/fixture/inventory.json",
        "--output",
        "/fixture/results",
        "--version",
        "fixture",
        "--workers",
        "30",
        "--timeout-seconds",
        "1500",
    ]
    parsed = web_cli._parser().parse_args([*args, "--all"])
    assert parsed.all_clips and parsed.clip_id is None
    with pytest.raises(SystemExit) as rejected:
        web_cli._parser().parse_args([*args, "--all", "--clip-id=one"])
    assert rejected.value.code == 2


@pytest.mark.parametrize(
    ("field", "values"), [("pts", [0, 20]), ("is_target", [True, False])]
)
def test_rejects_wrong_presentation_rows(field: str, values: list[int | bool]) -> None:
    manifest = cast(
        ClipManifest,
        SimpleNamespace(
            source=SimpleNamespace(youtube_id="same-youtube-video"),
            sha256="b" * 64,
            width=1920,
            height=1080,
            nominal_fps="50",
            time_base="1/1000",
            frames=[
                SimpleNamespace(clip_pts=0, is_target=False),
                SimpleNamespace(clip_pts=19, is_target=True),
            ],
        ),
    )
    store = cast(
        BallFrameStore,
        SimpleNamespace(
            directory=Path("/clip/store"),
            clip_rows=lambda _: np.arange(2),
            frames={"pts": np.array([0, 19]), "is_target": np.array([False, True])},
        ),
    )
    verify_store_clip(store, record("segment-a", "train"), manifest, "a" * 64)
    store.frames[field] = np.asarray(values)
    with pytest.raises(ValueError, match="PTS or target mask differs"):
        verify_store_clip(store, record("segment-a", "train"), manifest, "a" * 64)
