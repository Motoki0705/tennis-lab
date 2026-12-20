"""Source facts shared by the dataset readers and writers."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, TypeAdapter

from src.tasks.ball_detection.annotation.review.contracts import Note
from src.tasks.ball_detection.video_identity import Occlusion
from src.tasks.base.annotation.contracts import (
    Digest,
    Document,
    Identifier,
    PositiveInt,
    content_digest,
    relative_path,
)

DatasetName = Literal[
    "web", "tracknet", "meiji", "tta", "tthq", "ball_yolo", "latte_mv"
]
ExternalName = Literal["tta", "tthq", "ball_yolo", "latte_mv"]
EXTERNAL_DATASETS: tuple[ExternalName, ...] = ("tta", "tthq", "ball_yolo", "latte_mv")
DATASETS: tuple[DatasetName, ...] = ("web", "tracknet", "meiji", *EXTERNAL_DATASETS)
DATASET_LABELS: dict[DatasetName, str] = {
    "web": "Web",
    "tracknet": "TrackNet",
    "meiji": "Meiji",
    "tta": "TTA",
    "tthq": "TTHQ",
    "ball_yolo": "Ball-YOLO",
    "latte_mv": "LATTE-MV",
}
Sport = Literal["table_tennis", "tennis"]


def _exact_integer(value: object) -> object:
    """A stored integer choice is a JSON integer: ``Literal`` alone would take
    ``true`` as 1 and ``2.0`` as 2 even in strict mode."""
    if type(value) is not int:
        raise ValueError(f"expected an integer, got {value!r}")
    return value


# Validates before an integer ``Literal``: ``Annotated[Literal[0, 1], EXACT_INTEGER]``.
EXACT_INTEGER = BeforeValidator(_exact_integer)


def _exact_float(value: object) -> object:
    """A stored fraction is a JSON number written with a point or an exponent: the
    writer stores ``764.0``, and a plain ``float`` would take ``764`` (or a huge integer
    it cannot hold) without a sign."""
    if type(value) is not float:
        raise ValueError(f"expected a JSON fraction such as 764.0, got {value!r}")
    return value


# Validates before a stored ``float`` field: ``Annotated[float, EXACT_FLOAT]``.
EXACT_FLOAT = BeforeValidator(_exact_float)
StoredFloat = Annotated[float, EXACT_FLOAT]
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
    | Annotated[Literal[1, 2, 3, 0], EXACT_INTEGER]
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


class LabelShift(Document):
    """Labels ``first..last`` (inclusive) show the ball of decoded frame ``index + shift``."""

    first: Index
    last: Index
    shift: int


class ExternalClip(Clip):
    """A stretch of one released video; frame ``i`` is decoded frame ``source_frame_start + i``."""

    camera_id: None = None
    sport: Sport
    source_video: str
    source_frame_start: Index


class TtaClip(ExternalClip):
    dataset: Literal["tta"]
    sport: Literal["table_tennis"]
    release_file: Literal["train.json", "test.json"]


class TthqClip(ExternalClip):
    dataset: Literal["tthq"]
    sport: Literal["table_tennis"]
    youtube_id: str = Field(pattern=r"^[A-Za-z0-9_-]{11}$")
    cut_start_seconds: Index
    # Decoded frame of the release video that the authors' cut frame 0 shows.
    cut_first_frame: Index
    events_sha256: Digest


class BallYoloClip(ExternalClip):
    dataset: Literal["ball_yolo"]
    subset: Identifier
    # A video split into parts continues one label numbering across them.
    part: PositiveInt | None
    part_frame_offset: Index
    # The corrections of the whole video, recorded on each of its clips.
    label_shifts: tuple[LabelShift, ...] = Field(strict=False)
    dropped_labels: tuple[Annotated[tuple[Index, Index], Field(strict=False)], ...] = (
        Field(strict=False)
    )


class LatteMvClip(ExternalClip):
    dataset: Literal["latte_mv"]
    sport: Literal["table_tennis"]
    # The positions are the authors' automatic reconstruction, not human labels.
    label_origin: Literal["pseudo"]
    rally_id: Identifier


ExternalClipMetadata = TtaClip | TthqClip | BallYoloClip | LatteMvClip
ClipMetadata = WebClip | TrackNetClip | MeijiClip | ExternalClipMetadata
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
    elif isinstance(clip, ExternalClip):
        # ball_yolo/<subset>/<video>/..., otherwise <dataset>/<recording>/...
        head = 2 if isinstance(clip, BallYoloClip) else 1
        if (
            len(parts) < head + 2
            or parts[0] != clip.dataset
            or parts[head] != clip.recording_id
            or (isinstance(clip, BallYoloClip) and parts[1] != clip.subset)
        ):
            raise ValueError(f"{clip.clip_id}: invalid {clip.dataset} identity")
        if min(*clip.native_size, *clip.image_size) < 2:
            raise ValueError(f"{clip.clip_id}: endpoint mapping needs two pixels per axis")
        relative_path(clip.source_video)
        expected = f"annotations/{'/'.join(parts[1:])}.jsonl"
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
    visibility: Annotated[Literal[0, 1, 2, 3], EXACT_INTEGER] | None
    raw_x: Index | None
    raw_y: Index | None
    raw_status: Annotated[Literal[0, 1, 2], EXACT_INTEGER] | None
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


class ExternalFrame(Frame):
    # Frames from the first to the last single-ball label of the clip.
    is_target: bool


TtaVisibility = Literal["V0", "V1", "V2", "V3"]


class TtaFrame(ExternalFrame):
    """``ball_pos`` entry of the release JSON; ``None`` where the frame has none."""

    visibility: TtaVisibility | None
    raw_x: StoredFloat | None
    raw_y: StoredFloat | None


class TthqFrame(ExternalFrame):
    """Keypoint CSV ball columns and the event CSV names of this frame."""

    # ``None``: no keypoint row. ``0``: a row whose ball is not annotated.
    ball_flag: Annotated[Literal[0, 1, 2], EXACT_INTEGER] | None
    raw_x: StoredFloat | None
    raw_y: StoredFloat | None
    source_events: tuple[str, ...] = Field(strict=False)
    event: Event


class YoloBox(Document):
    """A label-file line: centre in ``[0, 1]``, size in ``(0, 1]`` of the frame."""

    class_id: Annotated[Literal[0], EXACT_INTEGER]
    cx: Annotated[StoredFloat, Field(ge=0, le=1)]
    cy: Annotated[StoredFloat, Field(ge=0, le=1)]
    w: Annotated[StoredFloat, Field(gt=0, le=1)]
    h: Annotated[StoredFloat, Field(gt=0, le=1)]


class BallYoloFrame(ExternalFrame):
    """Boxes of the label file whose number is ``label_index`` (after corrections)."""

    label_index: Index | None
    boxes: tuple[YoloBox, ...] = Field(strict=False)


class LatteMvFrame(ExternalFrame):
    """``<rally>_ball.csv`` row; invisible rows record ``(0, 0)``."""

    visibility: Annotated[Literal[0, 1], EXACT_INTEGER]
    raw_x: int
    raw_y: int


ExternalFrameRecord = TtaFrame | TthqFrame | BallYoloFrame | LatteMvFrame
FrameRecord = WebFrame | TrackNetFrame | MeijiFrame | ExternalFrameRecord

SOURCE_FILE = "source.json"


class OutsideClips(Document):
    """Release rows of one video on frames that none of its clips holds.

    Clips span the frames with exactly one labelled ball, padded by the segment
    context; whatever else the release states further away (a frame with several
    boxes, an event, a frame stating no ball) is kept here, as the row a clip
    would hold, so every release record is in a clip or in ``source.json``.
    ``frame_index`` counts the decoded frames of ``source_video`` (``pts`` are its
    timestamps, increasing as the video's do) and ``is_target`` is false.
    """

    source_video: str
    native_size: Size
    rows: tuple[ExternalFrame, ...]

    def model_post_init(self, __context: object) -> None:
        relative_path(self.source_video)
        if min(self.native_size) < 2:
            raise ValueError(f"{self.source_video}: endpoint mapping needs two pixels per axis")
        frames = [row.frame_index for row in self.rows]
        if not frames or frames != sorted(set(frames)) or any(row.is_target for row in self.rows):
            raise ValueError(f"{self.source_video}: outside rows must be distinct ascending non-target frames")
        if any(later.pts <= row.pts for row, later in zip(self.rows, self.rows[1:], strict=False)):
            raise ValueError(f"{self.source_video}: outside rows must have increasing PTS")


class TtaOutside(OutsideClips):
    dataset: Literal["tta"]
    rows: tuple[TtaFrame, ...] = Field(strict=False)


class TthqOutside(OutsideClips):
    dataset: Literal["tthq"]
    rows: tuple[TthqFrame, ...] = Field(strict=False)


class BallYoloOutside(OutsideClips):
    dataset: Literal["ball_yolo"]
    recording_id: Identifier
    # Frames of the part continue the label numbering after this many frames.
    part_frame_offset: Index
    # The corrections of the whole video, as each of its clips records them, so each
    # row's label number is checked against its frame even for a part without clips.
    label_shifts: tuple[LabelShift, ...] = Field(strict=False)
    dropped_labels: tuple[Annotated[tuple[Index, Index], Field(strict=False)], ...] = (
        Field(strict=False)
    )
    rows: tuple[BallYoloFrame, ...] = Field(strict=False)


class LatteMvOutside(OutsideClips):
    dataset: Literal["latte_mv"]
    rows: tuple[LatteMvFrame, ...] = Field(strict=False)


OutsideRecord = Annotated[
    TtaOutside | TthqOutside | BallYoloOutside | LatteMvOutside, Field(discriminator="dataset")
]


class ExternalSource(Document):
    """Release-level facts of an external dataset, kept beside its clips."""

    dataset: ExternalName
    origin: str = Field(min_length=1)
    original_root: str
    label_origin: Literal["manual", "pseudo"]
    segment_context: Index
    segment_merge_gap: PositiveInt
    max_height: PositiveInt
    # Release items that yield no clip, with the reason.
    excluded: dict[str, str]
    # Rows of the read release videos that no clip holds, by video.
    outside_clips: tuple[OutsideRecord, ...] = Field(strict=False)

    def model_post_init(self, __context: object) -> None:
        relative_path(self.original_root)
        if (self.label_origin == "pseudo") != (self.dataset == "latte_mv"):
            raise ValueError("Only LATTE-MV positions are pseudo labels")
        if self.segment_merge_gap < 2 * self.segment_context:
            raise ValueError("segment_merge_gap must be at least twice segment_context")
        for item, reason in self.excluded.items():
            relative_path(item)
            if not reason.strip():
                raise ValueError(f"Excluded {item!r} needs a reason")
        videos = [outside.source_video for outside in self.outside_clips]
        if any(outside.dataset != self.dataset for outside in self.outside_clips) or videos != sorted(set(videos)):
            raise ValueError("Outside rows must be of this dataset, one entry per video in path order")
