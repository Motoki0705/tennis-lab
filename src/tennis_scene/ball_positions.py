"""Match-local ball positions and their shared original-pixel observation rule."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, StringConstraints

from src.tasks.ball_detection.video_identity import BallTarget, Occlusion, VideoIdentity
from src.tasks.base.annotation.contracts import Document, canonical_bytes
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import (
    MatchLayout,
    camera_filename,
    split_match_clip_id,
)

if TYPE_CHECKING:
    from src.tasks.ball_detection.annotation.video.contracts import (
        VideoAnnotationInput,
        VideoBallAnnotation,
    )

PositionState = Literal[
    "observed", "interpolated", "candidate_supported", "estimated", "occlusion_estimated",
    "in_frame", "out_of_frame", "no_active_ball", "unknown", "unprocessed",
]
ReportedVisibility = bool | Literal["yes", "no", "visible", "verified", "out_of_frame", "unverified"]
STATES: tuple[PositionState, ...] = get_args(PositionState)
REPORTED_VISIBILITY = ("visible", "not_visible", "out_of_frame", "unverified", "unreported")
POSITION_REJECTIONS = ("usable", "outside_image", "missing_position")
_NO_POSITION = {"in_frame", "out_of_frame", "no_active_ball", "unknown", "unprocessed"}
_Text = Annotated[str, StringConstraints(pattern=r"\S")]
_Frame = Annotated[int, Field(ge=0)]
_Dimension = Annotated[int, Field(gt=0)]


class BallPositionFrame(Document):
    frame: _Frame
    xy: tuple[float, float] | None
    state: PositionState
    confidence: float | None
    reported_visibility: ReportedVisibility | None
    support_frames: tuple[_Frame, ...] | None
    time_seconds: float | None
    pts: int | None
    occlusion: Occlusion | None
    break_before: bool | None
    notes: str | None

    def model_post_init(self, context: Any) -> None:
        if (self.xy is None) != (self.state in _NO_POSITION):
            raise ValueError("Ball position and state disagree")
        if self.state == "in_frame" and self.occlusion != "occluded":
            raise ValueError("In-frame ball without coordinates requires occlusion")
        if self.support_frames is not None and tuple(sorted(set(self.support_frames))) != self.support_frames:
            raise ValueError("Ball support_frames must be unique and increasing")


class BallPositionCamera(Document):
    input_file: _Text
    source: VideoIdentity | None
    target: BallTarget | None
    metadata: dict[str, Any] | None
    frames: list[BallPositionFrame]


class MatchBallPositions(Document):
    schema_version: Literal[1]
    clip_id: str
    created_by: _Text
    coordinate_system: Literal["native_pixels_top_left"]
    width: _Dimension
    height: _Dimension
    fps: Annotated[float, Field(gt=0)]
    num_frames: _Dimension
    metadata: dict[str, Any] | None
    cameras: Annotated[dict[str, BallPositionCamera], Field(min_length=1)]

    def model_post_init(self, context: Any) -> None:
        _, clip_name = split_match_clip_id(self.clip_id)
        for camera_id, camera in self.cameras.items():
            camera_filename(camera_id)
            if len(camera.frames) != self.num_frames or any(
                i != row.frame for i, row in enumerate(camera.frames)
            ):
                raise ValueError(f"{camera_id}: expected the complete, ordered clip frame axis")
            source = camera.source
            if source is None and camera.input_file not in (
                camera_filename(camera_id), f"{clip_name}_{camera_id}.mp4",
                f"{clip_name}_{camera_id}(1).mp4",
            ):
                raise ValueError(f"{camera_id}: input filename disagrees with the clip and camera ID")
            if (source is None) != (camera.target is None):
                raise ValueError(f"{camera_id}: source and target must be provided together")
            if source is not None and (
                (source.camera_id, source.file_name, source.width, source.height) !=
                (camera_id, camera.input_file, self.width, self.height)
                or float(Fraction(source.nominal_fps)) != self.fps
                or source.frame_count < self.num_frames
            ):
                raise ValueError(f"{camera_id}: source identity disagrees with the clip")
            pts = [row.pts for row in camera.frames]
            if any(value is not None for value in pts):
                if any(value is None for value in pts):
                    raise ValueError(f"{camera_id}: incomplete PTS axis")
                known = [value for value in pts if value is not None]
                if any(a >= b for a, b in pairwise(known)):
                    raise ValueError(f"{camera_id}: PTS must be increasing")
            if source is not None and (
                any(value is None for value in pts)
                or any(index >= source.frame_count for row in camera.frames for index in row.support_frames or ())
            ):
                raise ValueError(f"{camera_id}: invalid source timeline")

    def saved_video_annotation(self, camera_id: str, expected: VideoAnnotationInput) -> VideoBallAnnotation:
        from src.tasks.ball_detection.annotation.video.contracts import (
            VideoBallAnnotation,
        )

        stream = self.cameras[camera_id]
        rows = []
        for frame in stream.frames:
            position = None if frame.xy is None else {
                "x": frame.xy[0], "y": frame.xy[1],
                "provenance": {"kind": frame.state, "support_frames": frame.support_frames},
            }
            rows.append({
                "frame_index": frame.frame, "pts": frame.pts,
                "state": frame.state if position is None else "in_frame",
                "occlusion": frame.occlusion, "position": position,
                "break_before": frame.break_before, "notes": frame.notes,
            })
        saved: VideoBallAnnotation = VideoBallAnnotation.model_validate_json(canonical_bytes({
            "coordinate_system": "native_pixels_top_left_endpoint",
            "source": None if stream.source is None else stream.source.model_dump(mode="json"),
            "target": None if stream.target is None else stream.target.model_dump(mode="json"),
            "frame_range": {"start": 0, "stop": self.num_frames},
            "frames": rows,
        }))
        from src.tasks.ball_detection.annotation.video import summarize_annotation

        if saved.input_identity != expected or not summarize_annotation(saved).complete:
            raise ValueError(f"{camera_id}: match annotation disagrees with the pinned request")
        return saved


@dataclass(frozen=True)
class BallPositionObservations:
    camera_ids: tuple[str, ...]
    image_size: tuple[int, int]
    uv_px: NDArray[np.float64]
    position_present: NDArray[np.bool_]
    status: NDArray[np.uint8]
    reported_visibility: NDArray[np.uint8]
    input_files: tuple[str, ...]
    sha256: str

    @property
    def rejection(self) -> NDArray[np.uint8]:
        width, height = self.image_size
        in_image = ((self.uv_px >= 0) & (self.uv_px < (width, height))).all(axis=-1)
        return np.where(self.position_present, np.where(in_image, 0, 1), 2).astype(np.uint8)

    @property
    def usable(self) -> NDArray[np.bool_]:
        return self.rejection == 0

    @property
    def triangulation_uv(self) -> NDArray[np.float32]:
        return np.where(self.usable[..., None], self.uv_px, 0).astype(np.float32)


@dataclass(frozen=True)
class LoadedBallPositions:
    document: MatchBallPositions
    observations: BallPositionObservations


def _visibility_code(value: ReportedVisibility | None) -> int:
    if value is True or value in ("yes", "verified", "visible"):
        return 0
    if value is False or value == "no":
        return 1
    return REPORTED_VISIBILITY.index(value or "unreported")


def read_ball_positions(
    path: Path, clip: ClipManifest, *, media_sha256: Mapping[str, str] | None = None,
) -> BallPositionObservations:
    return load_ball_positions(path, clip, media_sha256=media_sha256).observations


def load_ball_positions(
    path: Path, clip: ClipManifest, *, media_sha256: Mapping[str, str] | None = None,
) -> LoadedBallPositions:
    raw = path.read_bytes()
    annotation: MatchBallPositions = MatchBallPositions.model_validate_json(raw)
    ids = clip.camera_ids
    if (
        path.stem != clip.clip_name
        or (annotation.clip_id, annotation.width, annotation.height, annotation.fps, annotation.num_frames)
        != (clip.clip_id, clip.width, clip.height, clip.fps, clip.num_frames)
        or annotation.cameras.keys() != set(ids)
    ):
        raise ValueError("Ball positions disagree with the clip ID, camera set or frame grid")
    streams = [annotation.cameras[camera] for camera in ids]
    declared = (annotation.metadata or {}).get("media_sha256")
    if media_sha256 is not None and declared is not None and declared != dict(media_sha256):
        raise ValueError("Ball positions disagree with the clip media SHA-256")
    if media_sha256 is not None and any(
        stream.source is not None and stream.source.media_sha256 != media_sha256.get(camera)
        for camera, stream in zip(ids, streams, strict=True)
    ):
        raise ValueError("Ball positions disagree with the clip media SHA-256")
    rows = [stream.frames for stream in streams]
    observations = BallPositionObservations(
        ids, (annotation.width, annotation.height),
        np.asarray([[row.xy or (0., 0.) for row in camera] for camera in rows], np.float64),
        np.asarray([[row.xy is not None for row in camera] for camera in rows], np.bool_),
        np.asarray([[STATES.index(row.state) for row in camera] for camera in rows], np.uint8),
        np.asarray([[_visibility_code(row.reported_visibility) for row in camera] for camera in rows], np.uint8),
        tuple(stream.input_file for stream in streams),
        sha256(raw).hexdigest(),
    )
    return LoadedBallPositions(annotation, observations)


def export_video_ball_positions(
    layout: MatchLayout, name: str, revisions: Mapping[str, Path], *, created_by: str,
    expected_inputs: Mapping[str, VideoAnnotationInput] | None = None,
) -> Path:
    """Write completed saved annotation revisions on the registered match clip grid."""
    from src.tasks.ball_detection.annotation.video import read_annotation

    clip = ClipManifest.load(layout.clip_dir(name))
    if tuple(revisions) != clip.camera_ids:
        raise ValueError("Saved revisions must cover exactly the registered cameras in order")
    if expected_inputs is not None and tuple(expected_inputs) != clip.camera_ids:
        raise ValueError("Pinned inputs must cover exactly the saved revisions in camera order")
    cameras = {}
    recordings = set()
    for camera_id in clip.camera_ids:
        path = revisions[camera_id]
        annotation = read_annotation(
            path, expected_input=None if expected_inputs is None else expected_inputs[camera_id],
            require_complete=True,
        )
        source = annotation.source
        if annotation.frame_range.start != 0 or annotation.frame_range.stop != clip.num_frames:
            raise ValueError(f"{camera_id}: saved annotation is outside the full clip grid")
        recordings.add(source.recording_id)
        cameras[camera_id] = BallPositionCamera(
            input_file=source.file_name, source=source, target=annotation.target, metadata=None,
            frames=[
                BallPositionFrame(
                    frame=row.frame_index, pts=row.pts, time_seconds=None,
                    xy=None if row.position is None else (row.position.x, row.position.y),
                    state=row.state if row.position is None else row.position.provenance.kind,
                    confidence=None, reported_visibility=None,
                    support_frames=None if row.position is None else row.position.provenance.support_frames,
                    occlusion=row.occlusion, break_before=row.break_before, notes=row.notes,
                )
                for row in annotation.frames
            ],
        )
    if len(recordings) != 1:
        raise ValueError("Saved revisions must refer to one recording")
    document = MatchBallPositions(
        schema_version=1, clip_id=clip.clip_id, created_by=created_by,
        coordinate_system="native_pixels_top_left", width=clip.width, height=clip.height,
        fps=clip.fps, num_frames=clip.num_frames, metadata=None, cameras=cameras,
    )
    destination: Path = layout.ball_positions_json(name)
    layout.relative(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = document.canonical_bytes() + b"\n"
    with TemporaryDirectory(dir=destination.parent, prefix=".ball-positions-") as temporary:
        candidate = Path(temporary) / destination.name
        candidate.write_bytes(raw)
        try:
            destination.hardlink_to(candidate)
        except FileExistsError:
            if destination.read_bytes() != raw:
                raise ValueError("A different ball position document already exists") from None
    return destination
