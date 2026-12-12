"""Source split and timeline rules for the retained input."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from src.tasks.annotation.migration.legacy_format.contracts import ClipManifest
from src.tasks.ball_detection.data.datasets.contracts import WebClip, WebFrame
from src.tasks.ball_detection.data.datasets.reader import CameraClip
from src.tasks.event_vlm.web_events import __main__ as web_cli
from src.tasks.event_vlm.web_events.inventory import (
    InputClip,
    verify_source_splits,
    verify_web_clip,
)


def test_same_youtube_video_cannot_have_two_splits() -> None:
    clips = [
        cast(InputClip, SimpleNamespace(youtube_id="same-youtube-video", split=split))
        for split in ("train", "test")
    ]
    with pytest.raises(ValueError, match="crosses splits"):
        verify_source_splits(clips)


@pytest.mark.parametrize("output_root", ["source", "web"])
def test_inventory_output_cannot_write_below_the_source(
    tmp_path: Path, output_root: str
) -> None:
    source = tmp_path / "source"
    web = tmp_path / "web"
    source.mkdir()
    web.mkdir()
    output = tmp_path / output_root / "inventory.json"
    args = web_cli._parser().parse_args(
        [
            "--source-root",
            str(source),
            "--ball-store",
            str(web),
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
        "/fixture/web",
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
    ("field", "value"),
    [
        ("frame_index", 1),
        ("pts", 1),
        ("source_pts", 2001),
        ("source_frame_index", 101),
        ("is_target", True),
    ],
)
def test_rejects_wrong_presentation_rows(field: str, value: int | bool) -> None:
    metadata = WebClip(
        dataset="web",
        clip_id="chat_annotation/video__segment",
        recording_id="video",
        frame_count=2,
        image_size=(640, 360),
        native_size=(1920, 1080),
        fps="50",
        time_base="1/1000",
        shard="shards/video.bin",
        image_index="shards/video.npz",
        annotation="annotations/video.jsonl",
        annotation_sha256="a" * 64,
        media_sha256="b" * 64,
        title="Fixture",
        annotation_status="partial",
        annotation_issues=(),
        source_media_sha256="c" * 64,
        source_time_base="1/1000",
    )
    manifest = cast(
        ClipManifest,
        SimpleNamespace(
            filename="video__segment.mp4",
            source=SimpleNamespace(youtube_id="video", sha256="c" * 64),
            sha256="b" * 64,
            width=1920,
            height=1080,
            nominal_fps="50",
            time_base="1/1000",
            frames=[
                SimpleNamespace(
                    frame_index=0,
                    clip_pts=0,
                    source_pts=2000,
                    source_frame_index=100,
                    is_target=False,
                ),
                SimpleNamespace(
                    frame_index=1,
                    clip_pts=19,
                    source_pts=2019,
                    source_frame_index=101,
                    is_target=True,
                ),
            ],
        ),
    )
    rows = [
        WebFrame(
            frame_index=i,
            pts=tick,
            source_frame_index=100 + i,
            source_pts=2000 + tick,
            is_target=i == 1,
            reviewed=True,
            notes="",
            break_before=False,
            balls=(),
        )
        for i, tick in enumerate((0, 19))
    ]
    camera = cast(
        CameraClip,
        SimpleNamespace(
            metadata=metadata,
            fps=Fraction(50),
            time_base=Fraction(1, 1000),
            rows=rows,
        ),
    )
    verify_web_clip(camera, manifest, "a" * 64)
    # Even a change confined to the leading context frame must invalidate the join.
    rows[0] = rows[0].model_copy(update={field: value})
    with pytest.raises(ValueError, match="PTS or target mask differs.*frame 0"):
        verify_web_clip(camera, manifest, "a" * 64)
