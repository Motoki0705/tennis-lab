"""Read match-local event annotations and encode original-frame scene columns."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, StringConstraints

from src.tasks.base.annotation.contracts import Digest, Document
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_STATUS,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)
from src.tennis_scene.match_layout import MatchLayout, split_match_clip_id
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.schema import SceneResult
from src.utils.geometry.triangulation import PinholeCamera

_Text = Annotated[str, StringConstraints(pattern=r"\S")]
_Frame = Annotated[int, Field(ge=0, lt=2**31)]
_Camera = Annotated[str, Field(pattern=r"^cam(?:0|[1-9][0-9]*)$")]
LEGACY_NOTE_SOURCE = re.compile(r"multiview-v[0-9]+|video_000|meiji(?:[_ -]?4cam)?|明治", re.IGNORECASE)


class EvidenceRow(Document):
    # Review records may carry additional evidence whose bytes are retained by the reader.
    model_config = ConfigDict(extra="allow")


class AnnotatedEvent(EvidenceRow):
    id: _Text
    kind: Literal["shot", "bounce", "net", "unknown"]
    subtype: str
    frame: _Frame
    frame_uncertainty: Annotated[int, Field(ge=0, le=255)]
    status: Literal["certain", "probable", "uncertain"]
    cameras: list[_Camera]
    evidence: _Text
    player_hint: Literal["near", "far"] | None = None

    def model_post_init(self, context: Any) -> None:
        allowed = EVENT_SUBTYPES_BY_KIND_V4[EVENT_CLASSES_V4.index(self.kind)]
        if self.subtype not in tuple(EVENT_SUBTYPES_V4[index] for index in allowed):
            raise ValueError("Incompatible event kind and subtype")
        if self.player_hint is not None and self.kind != "shot":
            raise ValueError("Only shot events may specify a player hint")


class ExcludedEvent(EvidenceRow):
    id: _Text
    frame: _Frame
    reason: _Text
    cameras_checked: list[_Camera] = Field(default_factory=list)


class UnlabelableInterval(Document):
    start: _Frame
    end: _Frame
    reason: _Text


class PointOutcomeDraft(EvidenceRow):
    created_by: _Text
    terminal_cause: _Text
    serve_attempts: list[dict[str, Any]]
    serve_observations: list[ServeObservation] = Field(default_factory=list)
    protocol: _Text | None = None


class ServeObservation(Document):
    source_event_id: _Text
    result: Literal["in", "fault", "let", "unknown"]
    fault_cause: Literal["net", "long", "wide", "long_wide", "other"] | None

    def model_post_init(self, context: Any) -> None:
        if self.fault_cause is not None and self.result != "fault":
            raise ValueError("Only a fault can have an observed fault cause")


class BallEventAnnotation(Document):
    schema_version: Literal[1]
    clip_id: str
    created_by: _Text
    fps: Annotated[float, Field(gt=0)]
    num_frames: Annotated[int, Field(gt=0, le=2**31)]
    media_sha256: Annotated[dict[_Camera, Digest], Field(min_length=1)]
    player_hint_camera: _Camera | None
    events: list[AnnotatedEvent]
    excluded_events: list[ExcludedEvent]
    unlabelable: list[UnlabelableInterval]
    notes: str = ""
    point_outcome: PointOutcomeDraft

    def model_post_init(self, context: Any) -> None:
        split_match_clip_id(self.clip_id)
        if LEGACY_NOTE_SOURCE.search(self.notes):
            raise ValueError("Event annotation notes must use version-independent descriptions")
        if len({event.id for event in (*self.events, *self.excluded_events)}) != len(
            self.events
        ) + len(self.excluded_events):
            raise ValueError("Annotation event IDs must be unique")
        if len({(event.frame, event.kind) for event in self.events}) != len(
            self.events
        ):
            raise ValueError("Duplicate ball-event kind and frame")
        if any(
            event.frame >= self.num_frames
            for event in (*self.events, *self.excluded_events)
        ):
            raise ValueError("Annotation frame is outside the clip")
        if any(
            not 0 <= interval.start <= interval.end < self.num_frames
            for interval in self.unlabelable
        ):
            raise ValueError("Annotation unlabelable interval is outside the clip")

        cameras = self.media_sha256.keys()
        if any(not cameras >= set(event.cameras) for event in self.events) or any(
            not cameras >= set(event.cameras_checked) for event in self.excluded_events
        ):
            raise ValueError("Annotation evidence refers to a camera outside the clip")
        if (
            self.player_hint_camera is not None
            and self.player_hint_camera not in cameras
        ):
            raise ValueError(
                "Annotation player hint reference is outside the clip camera set"
            )
        if self.player_hint_camera is None and any(
            event.player_hint is not None for event in self.events
        ):
            raise ValueError("Annotation player hints require a reference camera")

    def coverage(self) -> NDArray[np.bool_]:
        covered: NDArray[np.bool_] = np.ones(self.num_frames, dtype=np.bool_)
        for interval in self.unlabelable:
            covered[interval.start : interval.end + 1] = False
        return covered


def annotation_path(match_directory: Path, clip_id: str) -> Path:
    layout = MatchLayout(match_directory)
    match_id, name = split_match_clip_id(clip_id)
    if match_id != layout.match_id:
        raise ValueError(
            f"Event annotation clip does not belong to {layout.match_id}: {clip_id}"
        )
    path: Path = layout.ball_events_json(name)
    layout.relative(path)
    return path


def read_event_annotation(
    path: Path, *, expected_sha256: str | None = None
) -> BallEventAnnotation:
    raw = path.read_bytes()
    if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Event annotation asset changed: {path.name}")
    annotation: BallEventAnnotation = BallEventAnnotation.model_validate_json(raw)
    if path.stem != split_match_clip_id(annotation.clip_id)[1]:
        raise ValueError("Annotation filename and clip_id disagree")
    return annotation


@dataclass(frozen=True)
class BallAnnotations:
    frames: NDArray[np.int32]
    kinds: NDArray[np.uint8]
    coverage: NDArray[np.bool_]
    columns: dict[str, NDArray[Any]]
    created_by: str
    evidence: dict[str, Any]


def read_ball_annotations(
    scene: SceneResult,
    source: ClipSource,
    *,
    path: Path,
    expected_sha256: str,
) -> BallAnnotations:
    annotation = read_event_annotation(path, expected_sha256=expected_sha256)
    if (annotation.clip_id, annotation.fps, annotation.num_frames) != (
        source.clip_id,
        scene.fps,
        scene.num_frames,
    ):
        raise ValueError(
            f"Annotation clip_id/fps/frames disagree with the scene: {source.clip_id}"
        )
    if annotation.media_sha256 != {
        video.camera_id: video.sha256 for video in source.videos
    }:
        raise ValueError(
            f"Annotation video SHA-256 or camera set disagrees with the scene: {source.clip_id}"
        )

    events = sorted(
        annotation.events,
        key=lambda event: (event.frame, EVENT_CLASSES_V4.index(event.kind)),
    )
    hint_sides: dict[str | None, int] = {None: 0}
    reference: dict[str, Any] = {}
    if any(event.player_hint is not None for event in events):
        camera = annotation.player_hint_camera
        assert camera is not None  # Validated by BallEventAnnotation.
        center_y = _camera_court_y(scene, camera)
        near = -1 if center_y < 0 else 1
        hint_sides.update({"near": near, "far": -near})
        reference = {
            "camera_id": camera,
            "camera_center_y_m": center_y,
            "near": near,
            "far": -near,
        }

    return BallAnnotations(
        np.asarray([event.frame for event in events], dtype=np.int32),
        np.asarray(
            [EVENT_CLASSES_V4.index(event.kind) for event in events], dtype=np.uint8
        ),
        annotation.coverage(),
        {
            "ball_event_status": np.asarray(
                [EVENT_STATUS.index(event.status) for event in events], dtype=np.uint8
            ),
            "ball_event_frame_uncertainty": np.asarray(
                [event.frame_uncertainty for event in events], dtype=np.uint8
            ),
            "ball_event_subtype": np.asarray(
                [EVENT_SUBTYPES_V4.index(event.subtype) for event in events],
                dtype=np.uint8,
            ),
            "ball_event_side": np.asarray(
                [hint_sides[event.player_hint] for event in events], dtype=np.int8
            ),
        },
        annotation.created_by,
        {
            "events": [
                event.model_dump(mode="json", exclude_unset=True) for event in events
            ],
            "notes": annotation.notes,
            "unlabelable": [
                interval.model_dump(mode="json") for interval in annotation.unlabelable
            ],
            "player_hint_reference": reference,
            "excluded_events": [
                event.model_dump(mode="json", exclude_unset=True)
                for event in annotation.excluded_events
            ],
        },
    )


def _camera_court_y(scene: SceneResult, camera_id: str) -> float:
    reference = scene.metadata.get("court_reference")
    if not isinstance(reference, dict):
        raise ValueError("Annotation player hint requires a calibrated court reference")
    ids, fits = reference.get("camera_ids"), reference.get("camera_fits")
    if (
        not isinstance(ids, list)
        or not isinstance(fits, list)
        or len(ids) != len(fits)
        or ids.count(camera_id) != 1
    ):
        raise ValueError(
            f"Annotation player hint requires exactly one {camera_id} court calibration"
        )
    fit = fits[ids.index(camera_id)]
    camera = PinholeCamera(
        camera_id,
        np.asarray(fit["K"], dtype=np.float64),
        np.asarray(fit["R"], dtype=np.float64),
        np.asarray(fit["t"], dtype=np.float64),
    )
    y = float(camera.center[1])
    if abs(y) <= 1e-6:
        raise ValueError(
            f"{camera_id} center lies on the net plane and has no near court side"
        )
    if "camera_center_court_m" in fit and not np.allclose(
        camera.center,
        fit["camera_center_court_m"],
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            f"{camera_id} camera center disagrees with its court calibration"
        )
    return y
