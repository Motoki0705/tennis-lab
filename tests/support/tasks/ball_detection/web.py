"""Build tiny, source-valid Web clips, including the real JPEG index and digest."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    Split,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.utils.atomic_rename import RENAME_EXCHANGE, renameat2


@dataclass(frozen=True)
class SourceFrame:
    pts: int
    annotated: bool
    is_target: bool
    segment_break: bool
    event: str
    balls: tuple[BallObservation, ...]
    notes: str = ""


def frame(index: int, *balls: BallObservation, annotated: bool = True) -> SourceFrame:
    return SourceFrame(index, annotated, True, False, "unlabeled", tuple(balls))


def ball(
    kind: str = "observed",
    xy: tuple[float, float] | None = (10.0, 20.0),
    track: str = "b001",
    *,
    occluded: bool = False,
    support: tuple[int, int] | None = None,
) -> BallObservation:
    hidden = occluded or kind == "occlusion_estimated"
    result: BallObservation = BallObservation.model_validate(
        dict(
            track_id=track,
            kind=kind,
            xy_image=xy,
            xy_native=xy,
            occluded=hidden,
            reported_visibility="occluded"
            if hidden
            else "visible"
            if kind == "observed"
            else kind,
            confidence=None,
            support_frames=support,
        )
    )
    return result


def write_web_clip(
    directory: Path,
    clip_id: str,
    frames: list[SourceFrame],
    *,
    split: Split = "train",
    size: tuple[int, int] = (64, 48),
    native_size: tuple[int, int] | None = None,
    issues: tuple[str, ...] = (),
) -> Path:
    name = clip_id.split("/", 1)[1]
    shard, index = clip_paths(clip_id)
    meta = WebClip(
        dataset="web",
        clip_id=clip_id,
        recording_id=name.split("__")[0],
        title=name,
        frame_count=len(frames),
        image_size=size,
        native_size=native_size or size,
        fps="30",
        time_base="1/30",
        shard=shard,
        image_index=index,
        annotation=f"annotations/{name}.jsonl",
        annotation_sha256="1" * 64,
        media_sha256="2" * 64,
        annotation_status="completed",
        annotation_issues=issues,
        source_time_base=None,
        source_media_sha256=None,
    )
    rows = tuple(
        WebFrame(
            frame_index=i,
            pts=row.pts,
            source_frame_index=None,
            source_pts=None,
            is_target=row.is_target,
            reviewed=row.annotated,
            notes=row.notes,
            break_before=row.segment_break,
            balls=row.balls,
        )
        for i, row in enumerate(frames)
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    old = BallDataset(directory, "web") if directory.exists() else None
    with TemporaryDirectory(dir=directory.parent) as scratch:
        stage = Path(scratch) / "web"
        with dataset_writer(stage, "web") as writer:
            records = []
            if old:
                for previous in old.clips:
                    if previous.clip_id == clip_id:
                        continue
                    camera = old.read_clip(previous.clip_id)
                    writer.encode_clip(
                        previous,
                        (
                            (r, camera[k].image.read_bgr())
                            for k, r in enumerate(camera.rows)
                        ),
                    )
                    records.append((previous, camera.split))
            writer.encode_clip(
                meta,
                (
                    (r, np.full((size[1], size[0], 3), k % 256, np.uint8))
                    for k, r in enumerate(rows)
                ),
            )
            writer.publish([*records, (meta, split)])
        if old:
            renameat2(stage, directory, flags=RENAME_EXCHANGE)
        else:
            stage.rename(directory)
    return directory
