"""Join the retained clip ledger, YouTube provenance and ball frame store."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np

from src.tasks.annotation.migration.legacy_format.contracts import (
    BallAnnotation,
    ClipManifest,
    loads_json,
    read_json,
    sha256_file,
)
from src.tasks.annotation.migration.legacy_format.layout import published_video_path
from src.tasks.annotation.migration.legacy_format.manifests import (
    load_prepared_manifests,
    require_regular_path,
)
from src.tasks.ball_detection.data.store import (
    METADATA_FILE,
    BallFrameStore,
    ClipRecord,
)
from src.tasks.ball_detection.generate_dataset.frame_store.sources.chat_annotation import (
    PROCESSED_BALL_DIR,
)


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
    store_record: ClipRecord
    media_path: Path
    media_kind: Literal["prepared_mp4", "ball_store_jpeg"]

    @property
    def youtube_id(self) -> str:
        group_id: str = self.store_record.group_id
        return group_id

    @property
    def time_base(self) -> Fraction:
        return Fraction(self.manifest.time_base)

    @property
    def duration(self) -> Fraction:
        last = self.manifest.frames[-1]
        ticks: int = last.clip_pts + last.duration_pts
        return ticks * self.time_base

    def receipt(self, root: Path, store: BallFrameStore) -> dict[str, object]:
        record = self.store_record
        media_root = root if self.media_kind == "prepared_mp4" else store.directory
        return {
            "clip_id": self.clip_id,
            "youtube_id": self.youtube_id,
            "source_url": self.manifest.source.url,
            "source_title": self.manifest.source.title,
            "source_video_sha256": self.manifest.source.sha256,
            "channel": self.channel,
            "split": record.split,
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
            "media_path": self.media_path.relative_to(media_root),
            "media_width": record.width
            if self.media_kind == "ball_store_jpeg"
            else self.manifest.width,
            "media_height": record.height
            if self.media_kind == "ball_store_jpeg"
            else self.manifest.height,
            "ball_store_clip_id": record.clip_id,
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


def verify_source_splits(clips: Iterable[ClipRecord]) -> None:
    splits: dict[str, str] = {}
    for clip in clips:
        if splits.setdefault(clip.group_id, clip.split) != clip.split:
            raise ValueError(f"YouTube video crosses splits: {clip.group_id}")


def verify_store_clip(
    store: BallFrameStore, record: ClipRecord, manifest: ClipManifest, ball_sha256: str
) -> None:
    identity = (
        record.source,
        record.group_id,
        record.media_sha256,
        record.annotation_sha256,
        record.source_width,
        record.source_height,
        record.frame_count,
        Fraction(record.fps),
        Fraction(record.time_base),
    )
    expected = (
        "chat_annotation",
        manifest.source.youtube_id,
        manifest.sha256,
        ball_sha256,
        manifest.width,
        manifest.height,
        len(manifest.frames),
        Fraction(manifest.nominal_fps),
        Fraction(manifest.time_base),
    )
    if identity != expected:
        raise ValueError(f"ball store provenance differs from input: {record.clip_id}")
    rows = store.clip_rows(record)
    if not np.array_equal(
        store.frames["pts"][rows], [frame.clip_pts for frame in manifest.frames]
    ) or not np.array_equal(
        store.frames["is_target"][rows], [frame.is_target for frame in manifest.frames]
    ):
        raise ValueError(f"ball store PTS or target mask differs: {record.clip_id}")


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


def read_inventory(root: Path, store: BallFrameStore) -> list[InputClip]:
    manifests = load_prepared_manifests(root)
    records = {
        record.clip_id.removeprefix("chat_annotation/"): record
        for record in store.clips
        if record.source == "chat_annotation"
    }
    verify_source_splits(records.values())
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
        record = records[clip_id]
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
        verify_store_clip(store, record, manifest, ball_hash)
        if youtube_id not in resolved_channels:
            resolved_channels[youtube_id] = _channel(
                root, youtube_id, selected, channels
            )

        prepared = manifest_path.with_name(manifest.filename)
        video = prepared if prepared.is_file() else published_video_path(root, manifest)
        if video.is_file():
            require_regular_path(video, root)
            if video.stat().st_size != manifest.bytes:
                raise ValueError(f"prepared clip byte count differs: {clip_id}")
            media_path = video
            media_kind: Literal["prepared_mp4", "ball_store_jpeg"] = "prepared_mp4"
        else:
            if record.clip_id in store.video_frames:
                raise ValueError(f"expected a JPEG shard for retired clip {clip_id}")
            media_path = store.image_path(record)
            media_kind = "ball_store_jpeg"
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
                media_path,
                media_kind,
            )
        )
    return result


def inventory_document(
    root: Path, store: BallFrameStore, clips: list[InputClip]
) -> dict[str, object]:
    duration = [float(clip.duration) for clip in clips]
    by_channel: dict[Channel, list[InputClip]] = {}
    for clip in clips:
        by_channel.setdefault(clip.channel, []).append(clip)
    videos = {clip.youtube_id: clip.store_record.split for clip in clips}
    return {
        "schema": "web_event_inventory.v1",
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
        "split_clips": Counter(clip.store_record.split for clip in clips),
        "split_videos": Counter(videos.values()),
        "channels": [
            {
                "channel": channel,
                "clips": len(rows),
                "videos": len({clip.youtube_id for clip in rows}),
                "split_clips": Counter(clip.store_record.split for clip in rows),
            }
            for channel, rows in sorted(
                by_channel.items(), key=lambda entry: entry[0].name
            )
        ],
        "ball_store": store.directory.name,
        "ball_store_metadata_sha256": sha256_file(store.directory / METADATA_FILE),
        "clips": [clip.receipt(root, store) for clip in clips],
    }
