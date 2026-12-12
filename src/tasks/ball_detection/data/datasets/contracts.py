"""Source facts shared by the dataset readers and writers."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from src.tasks.ball_detection.annotation.review.contracts import Note
from src.tasks.ball_detection.video_identity import Occlusion
from src.tasks.base.annotation.contracts import (
    Digest,
    Document,
    Identifier,
    PositiveInt,
    content_digest,
)

DatasetName = Literal["web", "tracknet", "meiji"]
DATASETS: tuple[DatasetName, ...] = ("web", "tracknet", "meiji")
Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")
Coordinate = Annotated[tuple[float, float], Field(strict=False)]
Size = Annotated[tuple[PositiveInt, PositiveInt], Field(strict=False)]
Index = Annotated[int, Field(ge=0)]
Indices = Annotated[tuple[Index, ...], Field(strict=False)]
Seconds = Annotated[float, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
Rate = Annotated[str, Field(pattern=r"^[1-9][0-9]*(/[1-9][0-9]*)?$")]
PointKind = Literal[
    "observed",
    "interpolated",
    "occlusion_estimated",
    "unresolved",
    "out_of_frame",
    "estimated",
    "candidate_supported",
]
Event = Literal["none", "hit", "bounce", "unlabeled"]
ReportedVisibility = (
    Literal[
        "visible",
        "occluded",
        "interpolated",
        "out_of_frame",
        "unresolved",
        "not_independently_visible",
        "unknown",
        "unverified",
        "verified",
        "yes",
        "no",
    ]
    | bool
    | Literal[1, 2, 3, 0]
)


class Clip(Document):
    clip_id: str
    recording_id: Identifier
    camera_id: Identifier | None
    frame_count: PositiveInt
    image_size: Size
    native_size: Size
    fps: Rate
    time_base: Rate
    shard: str
    image_index: str
    annotation: str
    annotation_sha256: Digest
    media_sha256: Digest


class WebClip(Clip):
    recording_id: str = Field(pattern=r"\S")
    dataset: Literal["web"]
    camera_id: Identifier | None = None
    source_id: Digest | None = None
    source_frame_count: PositiveInt | None = None
    title: str
    annotation_status: Literal["completed", "partial"]
    annotation_issues: tuple[str, ...] = Field(strict=False)
    source_media_sha256: Digest | None
    source_time_base: Rate | None


class TrackNetClip(Clip):
    dataset: Literal["tracknet"]
    camera_id: None = None
    original_annotation_available: bool
    pts_source: Literal["nominal_fps"]


class MeijiClip(Clip):
    dataset: Literal["meiji"]
    camera_id: Identifier
    recording_kind: Literal["3cam", "4cam"]
    clip_info: str
    events: str | None
    created_by: str
    reviewed_at: str | None
    review_sha256: Digest | None
    annotation_notes: tuple[str, ...] | None = Field(strict=False)
    track_scope: str | None


ClipMetadata = WebClip | TrackNetClip | MeijiClip
CLIP_MODEL = TypeAdapter(Annotated[ClipMetadata, Field(discriminator="dataset")])


def clip_paths(clip_id: str) -> tuple[str, str]:
    key = clip_id.replace("/", "+")
    return f"shards/{key}.bin", f"shards/{key}.npz"


def inside(xy: Coordinate, size: Size, *, pixel_centers: bool = False) -> bool:
    x, y = xy
    width: int = size[0]
    height: int = size[1]
    if pixel_centers:
        return 0 <= x <= width - 1 and 0 <= y <= height - 1
    return 0 <= x < width and 0 <= y < height


def resize_by_endpoints(xy: Coordinate, native: Size, stored: Size) -> Coordinate:
    x, y = xy
    return x * (stored[0] - 1) / (native[0] - 1), y * (stored[1] - 1) / (native[1] - 1)


def validate_clip_paths(clip: ClipMetadata) -> set[str]:
    parts = clip.clip_id.split("/")
    if any(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part) for part in parts):
        raise ValueError(f"{clip.clip_id}: invalid clip ID")
    if (clip.shard, clip.image_index) != clip_paths(clip.clip_id):
        raise ValueError(f"{clip.clip_id}: invalid shard paths")
    if isinstance(clip, WebClip):
        if (
            len(parts) != 2
            or parts[0] != "chat_annotation"
            or not parts[1].startswith(
                (
                    content_digest(clip.recording_id)
                    if clip.camera_id
                    else clip.recording_id
                )
                + "__"
            )
        ):
            raise ValueError(f"{clip.clip_id}: invalid Web identity")
        if (clip.camera_id is None) != (clip.source_frame_count is None):
            raise ValueError("Incomplete Web camera identity")
        if clip.source_id is not None and (
            clip.native_size != clip.image_size
            or clip.source_media_sha256 is None
            or clip.source_time_base is None
        ):
            raise ValueError("Publication requires native Web images and source timing")
        if clip.camera_id is not None and clip.source_id != content_digest(
            clip.recording_id
        ):
            raise ValueError("Missing Web camera source identity")
        expected = f"annotations/{parts[1]}.jsonl"
    elif isinstance(clip, TrackNetClip):
        if len(parts) != 3 or parts[:2] != ["tracknet", clip.recording_id]:
            raise ValueError(f"{clip.clip_id}: invalid TrackNet identity")
        if (
            Fraction(clip.fps) * Fraction(clip.time_base) != 1
            or clip.image_size != clip.native_size
        ):
            raise ValueError(
                f"{clip.clip_id}: invalid nominal timing or TrackNet dimensions"
            )
        expected = f"annotations/{parts[1]}/{parts[2]}.csv"
    else:
        if (
            len(parts) != 4
            or parts[:2] != ["meiji", clip.recording_id]
            or parts[-1] != clip.camera_id
        ):
            raise ValueError(f"{clip.clip_id}: invalid Meiji identity")
        parent = f"recordings/{parts[1]}/clips/{parts[2]}"
        expected = f"{parent}/{clip.camera_id}.jsonl"
        if clip.clip_info != f"{parent}/clip.json" or clip.events != (
            f"{parent}/events.json" if clip.recording_kind == "4cam" else None
        ):
            raise ValueError(f"{clip.clip_id}: invalid Meiji sidecar paths")
    if clip.annotation != expected or not all(
        part and part not in {".", ".."} for part in parts
    ):
        raise ValueError(f"{clip.clip_id}: invalid annotation path or clip ID")
    return {clip.annotation, clip.shard, clip.image_index}


class BallObservation(Document):
    track_id: Identifier | None
    kind: PointKind
    xy_image: Coordinate | None
    xy_native: Coordinate | None
    occluded: bool | None
    reported_visibility: ReportedVisibility | None
    support_frames: Indices | None
    confidence: Annotated[float, Field(ge=0, le=1)] | None


class Frame(Document):
    frame_index: Index
    pts: int


WebPresence = Literal[
    "present", "absent", "unknown", "in_frame", "out_of_frame", "no_active_ball"
]
ReviewNotes = Annotated[tuple[Note, ...], Field(strict=False, max_length=32)]


class WebFrame(Frame):
    source_frame_index: Index | None
    source_pts: int | None
    is_target: bool
    reviewed: bool | None
    notes: str | ReviewNotes
    break_before: bool
    balls: tuple[BallObservation, ...] = Field(strict=False)
    presence: WebPresence | None = None
    boundaries: (
        tuple[Literal["cut", "hit", "bounce", "track_change", "unknown_break"], ...]
        | None
    ) = Field(default=None, strict=False)


class TrackNetFrame(Frame):
    filename: str
    visibility: Literal[0, 1, 2, 3] | None
    raw_x: Index | None
    raw_y: Index | None
    raw_status: Literal[0, 1, 2] | None
    kind: Literal["observed", "occlusion_estimated"] | None
    stored_x: float | None
    stored_y: float | None
    event: Event


TRACKNET_COLUMNS = tuple(TrackNetFrame.model_fields)
TRACKNET_EVENTS: tuple[Event, ...] = ("none", "hit", "bounce")


class OcclusionEstimation(Document):
    occluder_type: str
    method: str
    context_range_inclusive: Annotated[tuple[Index, Index], Field(strict=False)]
    support_frames: Indices
    confidence: str
    trajectory_discontinuity_inside_occlusion: bool
    notes: str | None = None
    fit_model: str | None = None
    support_fit_rms_px: Seconds | None = None


class MeijiFrame(Frame):
    point: BallObservation
    annotation_pts: int | None
    time_seconds: Seconds | None
    reported_occlusion: Occlusion | None = None
    notes: str | None
    break_before: bool | None
    segment_id: Index | None
    coordinate_source: str | None
    normalized_xy: Coordinate | None
    review_decision: str | None
    image_score: float | None
    occlusion_estimation: OcclusionEstimation | None


class Letterbox(Document):
    scale: PositiveFloat
    pad_x: Index
    pad_y: Index
    scaled_width: PositiveInt
    scaled_height: PositiveInt


class Camera(Document):
    camera_id: Identifier
    source_path: str
    source_frame_start: Index
    source_frame_end: Index
    source_fps: PositiveFloat
    offset_sec: float
    letterbox: Letterbox | None


class MeijiClipInfo(Document):
    clip_id: str
    frame_count: PositiveInt
    native_size: Size
    fps: PositiveFloat
    global_start_sec: Seconds
    global_end_sec: Seconds
    sync_source: str
    sync_sha256: Digest | None
    clip_sha256: Digest
    events_sha256: Digest | None
    split_sha256: Digest | None
    exported_at: str
    cameras: tuple[Camera, ...] = Field(strict=False)


FrameRecord = WebFrame | TrackNetFrame | MeijiFrame
