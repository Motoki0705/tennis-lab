"""External table tennis and tennis releases -> one independent dataset each."""

from __future__ import annotations

from pathlib import Path

from src.tasks.ball_detection.data.datasets.contracts import (
    SOURCE_FILE,
    ClipMetadata,
    ExternalSource,
    Split,
)
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter

from .ball_yolo import BallYolo, ball_yolo_videos
from .common import outside_clips, video_stretches, write_videos
from .latte_mv import LatteMv, latte_mv_videos
from .tta import Tta, tta_videos
from .tthq import Tthq, tthq_videos

ExternalConfig = Tta | Tthq | BallYolo | LatteMv


def write_external(
    writer: DatasetWriter, config: ExternalConfig, root: Path
) -> list[tuple[ClipMetadata, Split]]:
    """Validate the release below ``root``, then write its source facts and every clip.

    ``source.json`` records the release items that yield no clip (``excluded``) and
    the rows of read videos that no clip holds (``outside_clips``)."""
    if isinstance(config, Tta):
        release = tta_videos(config, root)
    elif isinstance(config, Tthq):
        release = tthq_videos(config, root)
    elif isinstance(config, BallYolo):
        release = ball_yolo_videos(config, root)
    else:
        release = latte_mv_videos(config, root)
    # A release item is excluded for one reason: by the source or as unread, not both.
    if release.excluded.keys() & config.unread.keys():
        raise ValueError(f"{config.dataset}: excluded and unread {sorted(release.excluded.keys() & config.unread.keys())}")
    plans = [(video, video_stretches(video, config.segments)) for video in release.videos]
    outside = [record for video, cut in plans if (record := outside_clips(video, cut)) is not None]
    source = ExternalSource(
        dataset=config.dataset,
        origin=config.origin,
        original_root=config.root,
        label_origin="pseudo" if isinstance(config, LatteMv) else "manual",
        segment_context=config.segments.context,
        segment_merge_gap=config.segments.merge_gap,
        max_height=config.max_height,
        excluded=dict(sorted({**release.excluded, **config.unread}.items())),
        outside_clips=tuple(sorted(outside, key=lambda record: record.source_video)),
    )
    writer.sidecar(SOURCE_FILE, source)
    records = write_videos(writer, plans, config, release.probed, label=config.dataset)
    return [(clip, split) for clip, split in records]


__all__ = ["BallYolo", "ExternalConfig", "LatteMv", "Tta", "Tthq", "write_external"]
