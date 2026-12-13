"""Small native Web datasets for pose and review tests, written via the public writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.base.annotation.contracts import ClipManifest


def web_images(
    root: Path,
    keys: tuple[str, ...] = ("a", "b", "c"),
    *,
    manifest: ClipManifest | None = None,
    count: int = 4,
    pts_step: int = 1,
    changed: str | None = None,
    context: bool = False,
    unreviewed: bool = False,
    append: bool = False,
) -> BallDataset:
    root.parent.mkdir(parents=True, exist_ok=True)
    if manifest:
        keys = (manifest.clip_id,)
        count = len(manifest.frames)
    recording = manifest.source.video_id if manifest else "video"
    time_base = manifest.time_base if manifest else "1/30"
    size = (manifest.width, manifest.height) if manifest else (64, 48)
    base = BallDataset(root, "web") if append else None
    records = [(c, base.split_of(c.clip_id)) for c in base.clips] if base else []
    with dataset_writer(root, "web", base=base) as writer:
        for key in keys:
            stem = f"{recording}__{key}"
            clip_id = f"chat_annotation/{stem}"
            shard, index = clip_paths(clip_id)
            meta = WebClip(
                dataset="web",
                clip_id=clip_id,
                recording_id=recording,
                image_size=size,
                native_size=size,
                frame_count=count,
                time_base=time_base,
                fps="30",
                shard=shard,
                image_index=index,
                annotation=f"annotations/{stem}.jsonl",
                annotation_sha256=("b" if key == changed else "a") * 64,
                media_sha256=manifest.media.digest if manifest else "c" * 64,
                source_media_sha256=manifest.source.media.digest
                if manifest
                else "d" * 64,
                source_time_base=time_base,
                title=stem,
                annotation_status="completed",
                annotation_issues=(),
            )
            rows = []
            for i in range(count):
                frame = manifest.frames[i] if manifest else None
                target = (
                    manifest.target_range.start <= i < manifest.target_range.stop
                    if manifest
                    else not (context and i == count - 1)
                )
                unresolved = i == 0
                xy = None if unresolved else (10.0, 10.0)
                point = BallObservation(
                    track_id="ball",
                    kind="unresolved" if unresolved else "observed",
                    xy_image=xy,
                    xy_native=xy,
                    occluded=False,
                    reported_visibility="unresolved" if unresolved else "visible",
                    support_frames=None,
                    confidence=None,
                )
                rows.append(
                    (
                        WebFrame(
                            frame_index=i,
                            pts=frame.clip_pts if frame else i * pts_step,
                            source_frame_index=frame.source_frame_index
                            if frame
                            else i + 50,
                            source_pts=frame.source_pts
                            if frame
                            else i * pts_step + 100,
                            is_target=target,
                            reviewed=not (unreviewed and i == 0),
                            notes="",
                            break_before=i == 4,
                            balls=() if i == 2 else (point,),
                        ),
                        np.full((size[1], size[0], 3), i * 12, np.uint8),
                    )
                )
            writer.encode_clip(meta, rows)
            records.append((meta, "train"))
        writer.publish(records)
    return BallDataset(root, "web")
