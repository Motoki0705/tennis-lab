"""Join the retained clip ledger, YouTube provenance and Web dataset."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Literal

from src.tasks.annotation.migration.legacy_format.contracts import (
    BallAnnotation,
    ClipManifest,
    annotation_clip_id,
    loads_json,
    read_json,
    sha256_file,
)
from src.tasks.annotation.migration.legacy_format.layout import published_video_path
from src.tasks.annotation.migration.legacy_format.manifests import (
    load_prepared_manifests,
    require_regular_path,
)
from src.tasks.ball_detection.data.datasets.contracts import Split, WebClip, WebFrame
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip

PROCESSED_BALL_DIR = Path("annotated/processed/ball")
MediaKind = Literal["prepared_mp4", "web_jpeg"]


@dataclass(frozen=True)
class Channel:
    id: str
    name: str
    slug: str


@dataclass(frozen=True)
class InputClip:
    clip_id: str
    manifest: ClipManifest
    manifest_path: Path
    manifest_sha256: str
    ball_path: Path
    ball_sha256: str
    channel: Channel
    web: WebClip
    split: Split
    shard_sha256: str
    media_path: Path
    media_kind: MediaKind

    @property
    def youtube_id(self) -> str:
        youtube_id: str = self.web.recording_id
        return youtube_id

    @property
    def time_base(self) -> Fraction:
        return Fraction(self.manifest.time_base)

    @property
    def duration(self) -> Fraction:
        last = self.manifest.frames[-1]
        ticks: int = last.clip_pts + last.duration_pts
        return ticks * self.time_base

    def receipt(self, root: Path) -> dict[str, object]:
        prepared = self.media_kind == "prepared_mp4"
        width, height = (
            (self.manifest.width, self.manifest.height)
            if prepared
            else self.web.image_size
        )
        return {
            "clip_id": self.clip_id,
            "youtube_id": self.youtube_id,
            "source_url": self.manifest.source.url,
            "source_title": self.manifest.source.title,
            "source_video_sha256": self.manifest.source.sha256,
            "channel": self.channel,
            "split": self.split,
            "fps": self.manifest.nominal_fps,
            "width": self.manifest.width,
            "height": self.manifest.height,
            "frames": len(self.manifest.frames),
            "time_base": self.manifest.time_base,
            "duration_seconds": float(self.duration),
            "duration_ticks": int(self.duration / self.time_base),
            "media_source_frames": self.manifest.media_range.model_dump(),
            "target_source_frames": self.manifest.target_range.model_dump(),
            "prepared_clip_sha256": self.manifest.sha256,
            "prepared_manifest": self.manifest_path.relative_to(root),
            "prepared_manifest_sha256": self.manifest_sha256,
            "ball_annotation": self.ball_path.relative_to(root),
            "ball_annotation_sha256": self.ball_sha256,
            "media_kind": self.media_kind,
            "media_path": self.media_path.relative_to(root)
            if prepared
            else self.web.shard,
            "media_width": width,
            "media_height": height,
            "web_clip_id": self.web.clip_id,
            "shard_sha256": self.shard_sha256,
        }


def _selection_channels(root: Path) -> tuple[dict[str, Channel], dict[str, Channel]]:
    by_video: dict[str, Channel] = {}
    by_channel: dict[str, Channel] = {}
    for row in read_json(root / "selection.json")["channels"]:
        channel = Channel(row["channel_id"], row["channel_name"].strip(), row["slug"])
        by_channel[channel.id] = channel
        for video in row["videos"]:
            previous = by_video.setdefault(video["id"], channel)
            if previous != channel:
                raise ValueError(f"multiple channels for YouTube ID {video['id']}")
    return by_video, by_channel


def _channel(
    root: Path,
    youtube_id: str,
    selected: dict[str, Channel],
    channels: dict[str, Channel],
) -> Channel:
    # The acquisition sidecars also cover the earlier batch and replacements.
    observed = set()
    for path in sorted((root / "sources" / youtube_id).glob("*/original/*.info.json")):
        info = read_json(path)
        if info["id"] != youtube_id:
            raise ValueError(f"acquisition sidecar video ID mismatch: {path}")
        channel_id = info["channel_id"]
        if channel_id not in channels:
            name = info["channel"].strip()
            channels[channel_id] = Channel(channel_id, name, channel_id)
        observed.add(channels[channel_id])
    if youtube_id in selected:
        observed.add(selected[youtube_id])
    if len(observed) != 1:
        raise ValueError(
            f"expected exactly one channel for {youtube_id}, found {observed}"
        )
    return observed.pop()


def verify_source_splits(clips: Iterable[InputClip]) -> None:
    splits: dict[str, str] = {}
    for clip in clips:
        if splits.setdefault(clip.youtube_id, clip.split) != clip.split:
            raise ValueError(f"YouTube video crosses splits: {clip.youtube_id}")


def verify_web_clip(
    clip: CameraClip, manifest: ClipManifest, ball_sha256: str
) -> WebClip:
    """Match the entire prepared timeline, including both sides of the target."""
    record = clip.metadata
    if not isinstance(record, WebClip) or (
        record.clip_id != f"chat_annotation/{annotation_clip_id(manifest)}"
        or record.recording_id != manifest.source.youtube_id
        or record.media_sha256 != manifest.sha256
        or record.source_media_sha256 != manifest.source.sha256
        or record.annotation_sha256 != ball_sha256
        or record.native_size != (manifest.width, manifest.height)
        or record.frame_count != len(manifest.frames)
        or clip.fps != Fraction(manifest.nominal_fps)
        or clip.time_base != Fraction(manifest.time_base)
        or record.source_time_base is None
        or Fraction(record.source_time_base) != clip.time_base
    ):
        raise ValueError(f"Web dataset provenance differs from input: {record.clip_id}")
    for row, frame in zip(clip.rows, manifest.frames, strict=True):
        if not isinstance(row, WebFrame) or (
            row.frame_index != frame.frame_index
            or row.pts != frame.clip_pts
            or row.source_frame_index != frame.source_frame_index
            or row.source_pts != frame.source_pts
            or row.is_target != frame.is_target
        ):
            raise ValueError(
                f"Web frame, PTS or target mask differs: {record.clip_id} frame {frame.frame_index}"
            )
    return record


def read_ball(clip: InputClip) -> BallAnnotation:
    raw = clip.ball_path.read_bytes()
    if sha256(raw).hexdigest() != clip.ball_sha256:
        raise ValueError(f"ball annotation changed: {clip.clip_id}")
    ball = BallAnnotation.model_validate(loads_json(raw))
    if (ball.clip_id, ball.width, ball.height, ball.frame_count) != (
        clip.clip_id,
        clip.manifest.width,
        clip.manifest.height,
        len(clip.manifest.frames),
    ) or [frame.frame_index for frame in ball.frames] != list(range(ball.frame_count)):
        raise ValueError(
            f"ball annotation does not cover the clip timeline: {clip.clip_id}"
        )
    return ball


def read_inventory(root: Path, dataset: BallDataset) -> list[InputClip]:
    manifests = load_prepared_manifests(root)
    selected, channels = _selection_channels(root)
    paths = sorted((root / PROCESSED_BALL_DIR).glob("*.json"))
    if not paths:
        raise ValueError("no processed ball annotations")
    result = []
    resolved_channels: dict[str, Channel] = {}
    for ball_path in paths:
        require_regular_path(ball_path, root)
        clip_id = ball_path.stem
        manifest = manifests[clip_id]
        youtube_id, kit, range_id = clip_id.rsplit("__", 2)
        if (youtube_id, range_id) != (manifest.source.youtube_id, manifest.clip_id):
            raise ValueError(
                f"prepared clip ID differs from YouTube and range IDs: {clip_id}"
            )
        manifest_path = (
            root
            / "_preparation"
            / youtube_id
            / kit
            / "clips"
            / range_id
            / "clip_manifest.json"
        )
        ball_hash = sha256_file(ball_path)
        camera = dataset.read_clip(f"chat_annotation/{clip_id}")
        record = verify_web_clip(camera, manifest, ball_hash)
        if youtube_id not in resolved_channels:
            resolved_channels[youtube_id] = _channel(
                root, youtube_id, selected, channels
            )

        prepared = manifest_path.with_name(manifest.filename)
        video = prepared if prepared.is_file() else published_video_path(root, manifest)
        if video.is_file():
            require_regular_path(video, root)
            if (
                video.stat().st_size != manifest.bytes
                or sha256_file(video) != manifest.sha256
            ):
                raise ValueError(f"prepared MP4 size or hash differs: {clip_id}")
            media_path = video
            media_kind: MediaKind = "prepared_mp4"
        else:
            media_path = camera[0].image.path
            media_kind = "web_jpeg"
        result.append(
            InputClip(
                clip_id,
                manifest,
                manifest_path,
                sha256_file(manifest_path),
                ball_path,
                ball_hash,
                resolved_channels[youtube_id],
                record,
                camera.split,
                camera.shard_sha256,
                media_path,
                media_kind,
            )
        )
    return result


def inventory_document(
    root: Path, dataset: BallDataset, clips: list[InputClip]
) -> dict[str, object]:
    duration = [float(clip.duration) for clip in clips]
    by_channel: dict[Channel, list[InputClip]] = {}
    for clip in clips:
        by_channel.setdefault(clip.channel, []).append(clip)
    videos = {clip.youtube_id: clip.split for clip in clips}
    return {
        "schema": "web_event_inventory.v2",
        "clip_count": len(clips),
        "video_count": len(videos),
        "frame_count": sum(len(clip.manifest.frames) for clip in clips),
        "duration_seconds": {
            "min": min(duration),
            "max": max(duration),
            "total": sum(duration),
        },
        "fps": Counter(clip.manifest.nominal_fps for clip in clips),
        "resolution": Counter(
            f"{clip.manifest.width}x{clip.manifest.height}" for clip in clips
        ),
        "media_kind": Counter(clip.media_kind for clip in clips),
        "split_clips": Counter(clip.split for clip in clips),
        "split_videos": Counter(videos.values()),
        "channels": [
            {
                "channel": channel,
                "clips": len(rows),
                "videos": len({clip.youtube_id for clip in rows}),
                "split_clips": Counter(clip.split for clip in rows),
            }
            for channel, rows in sorted(
                by_channel.items(), key=lambda entry: entry[0].name
            )
        ],
        "web_dataset_sha256": dataset.digest,
        "clips": [clip.receipt(root) for clip in clips],
    }
