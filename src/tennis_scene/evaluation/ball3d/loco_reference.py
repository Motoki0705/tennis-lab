"""Scoring-only 2D and event reference adapters for the Meiji four-camera evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_event_schema import (
    BALL_EVENT_FIELDS,
    event_classes_for_version,
    validate_ball_event_columns,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.ground_truth.contracts import ReferenceIdentity
from src.tennis_scene.pipeline.imports.external_ball_positions import (
    REPORTED_VISIBILITY,
    STATUSES,
    read_external_ball_positions,
)
from src.tennis_scene.pipeline.observation_types import inside_image
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.utils.checksum import dual_sha256

from .contracts import readonly_arrays
from .loco import _require_sha256
from .storage import checked_path, read_json

EVENT_KINDS = ("shot", "bounce", "net")
EVENT_RADIUS_FRAMES = 3
EXTERNAL_REFERENCE = "外部2D参照"
AUDIT_REFERENCE = "AI目視監査subset"


@dataclass(frozen=True)
class Ball2DReference:
    identity: ReferenceIdentity
    source: str
    sha256: str
    uv_px: NDArray[np.float64]
    present: Mapping[str, NDArray[np.bool_]]
    confirmed_absent: NDArray[np.bool_]

    def __post_init__(self) -> None:
        _require_sha256(self.sha256)
        shape = (len(self.identity.camera_ids), self.identity.num_frames)
        if (
            len(self.identity.camera_ids) != 4
            or self.source not in {EXTERNAL_REFERENCE, AUDIT_REFERENCE}
            or self.uv_px.shape != (*shape, 2)
            or self.uv_px.dtype != np.float64
            or self.confirmed_absent.shape != shape
            or self.confirmed_absent.dtype != bool
            or "observed" not in self.present
        ):
            raise ValueError("Invalid 2D reference axes or source")
        for mask in self.present.values():
            if (
                mask.shape != shape
                or mask.dtype != bool
                or np.any(mask & self.confirmed_absent)
                or not inside_image(
                    self.uv_px[mask], self.identity.source_size_wh
                ).all()
            ):
                raise ValueError("Invalid reference mask or native coordinates")
        readonly_arrays(self)


def load_external_reference(
    path: Path,
    clip: ClipManifest,
    identity: ReferenceIdentity,
    *,
    expected_sha256: str,
    expected_clip_sha256: str,
) -> Ball2DReference:
    """Bind the external JSON's timeline and approved bytes to the pinned media identity."""
    if clip.digest() != expected_clip_sha256 or (
        clip.clip_id,
        clip.camera_ids,
        clip.num_frames,
        clip.fps,
        (clip.width, clip.height),
    ) != (
        identity.clip_id,
        identity.camera_ids,
        identity.num_frames,
        identity.fps,
        identity.source_size_wh,
    ):
        raise ValueError(
            "External 2D reference clip manifest disagrees with the pinned video axes"
        )
    positions = read_external_ball_positions(path, clip)
    if positions.sha256 != expected_sha256:
        raise ValueError("External 2D reference checksum mismatch")
    usable = positions.usable
    strata = {kind: usable & (positions.status == i) for i, kind in enumerate(STATUSES)}
    strata["observed"] &= positions.reported_visibility == REPORTED_VISIBILITY.index(
        "visible"
    )
    strata["approved_all"] = usable  # Original import accepts all in-frame coordinates.
    # No externally inferred visibility flag makes a verified negative example.
    return Ball2DReference(
        identity,
        EXTERNAL_REFERENCE,
        positions.sha256,
        positions.uv_px,
        strata,
        np.zeros_like(usable),
    )


def load_audit_reference(
    path: Path,
    identity: ReferenceIdentity,
    *,
    expected_sha256: str,
) -> Ball2DReference:
    """Read sparse, model-blind visual review labels on a verified source axis."""
    if dual_sha256(path) != expected_sha256:
        raise ValueError("Visual audit reference checksum mismatch")
    document = read_json(path)
    if (
        set(document) != {"schema", "identity", "rows"}
        or document["schema"] != "ball_2d_visual_audit.v1"
        or restore_type(document["identity"], ReferenceIdentity) != identity
        or not isinstance(document["rows"], list)
    ):
        raise ValueError("Visual audit schema or video identity mismatch")
    shape = (len(identity.camera_ids), identity.num_frames)
    uv = np.full((*shape, 2), np.nan, np.float64)
    visible = np.zeros(shape, bool)
    absent = np.zeros(shape, bool)
    seen = set()
    for row in document["rows"]:
        if not isinstance(row, dict) or set(row) != {
            "camera_id",
            "frame_index",
            "state",
            "center_px",
        }:
            raise ValueError("Invalid visual audit row")
        camera, frame, state, center = (
            row[key] for key in ("camera_id", "frame_index", "state", "center_px")
        )
        if (
            camera not in identity.camera_ids
            or type(frame) is not int
            or not 0 <= frame < identity.num_frames
            or (camera, frame) in seen
            or state
            not in (
                "visible",
                "confirmed_absent",
                "out_of_frame",
                "occluded",
                "unknown",
            )
        ):
            raise ValueError("Invalid/duplicate visual audit frame or state")
        seen.add((camera, frame))
        i = identity.camera_ids.index(camera)
        if state == "visible":
            if (
                not isinstance(center, list)
                or len(center) != 2
                or any(type(x) not in (int, float) for x in center)
            ):
                raise ValueError("Visible labels require native-pixel centers")
            uv[i, frame] = center
            visible[i, frame] = True
        elif center is not None:
            raise ValueError("Only visible labels have a center")
        absent[i, frame] = state in ("confirmed_absent", "out_of_frame")
    return Ball2DReference(
        identity, AUDIT_REFERENCE, expected_sha256, uv, {"observed": visible}, absent
    )


@dataclass(frozen=True)
class EventReference:
    identity: ReferenceIdentity
    sha256: str
    coverage: NDArray[np.bool_]
    frames: Mapping[str, NDArray[np.int64]]

    def __post_init__(self) -> None:
        _require_sha256(self.sha256)
        n = self.identity.num_frames
        if (
            self.coverage.dtype != bool
            or self.coverage.shape != (n,)
            or set(self.frames) != set(EVENT_KINDS)
        ):
            raise ValueError("Invalid event coverage or event classes")
        for rows in self.frames.values():
            if (
                rows.ndim != 1
                or rows.dtype != np.int64
                or np.any((rows < 0) | (rows >= n))
                or np.any(np.diff(rows) <= 0)
            ):
                raise ValueError(
                    "Event frames must be ordered and unique in each class"
                )
        readonly_arrays(self)

    def windows(self) -> dict[str, NDArray[np.bool_]]:
        windows = {}
        for kind, frames in self.frames.items():
            mask = np.zeros_like(self.coverage)
            for frame in frames:
                mask[
                    max(0, frame - EVENT_RADIUS_FRAMES) : frame
                    + EVENT_RADIUS_FRAMES
                    + 1
                ] = True
            windows[kind] = mask & self.coverage
        windows["away"] = self.coverage & ~np.logical_or.reduce(tuple(windows.values()))
        return windows


@dataclass(frozen=True)
class MeijiBenchmark:
    """Pinned benchmark membership and scene references. Never passed to a selector."""

    root: Path
    sha256: str
    scene_version: int
    clips: dict[str, dict[str, Any]]
    splits: dict[str, str]

    def check_source(self, identity: ReferenceIdentity) -> None:
        row = self.clips[identity.clip_id]
        ids = tuple(camera["camera_id"] for camera in row["cameras"])
        if (
            ids != identity.camera_ids
            or (row["frames"], row["fps"]) != (identity.num_frames, identity.fps)
            or {c["camera_id"]: c["sha256"] for c in row["cameras"]}
            != identity.video_sha256
        ):
            raise ValueError(
                "Benchmark video identity disagrees with the pinned clip/media"
            )

    def load_external(
        self, path: Path, identity: ReferenceIdentity, *, expected_sha256: str
    ) -> Ball2DReference:
        self.check_source(identity)
        record = self.clips[identity.clip_id]["clip_json"]
        clip = ClipManifest.load(checked_path(self.root, record["path"]).parent)
        return load_external_reference(
            path,
            clip,
            identity,
            expected_sha256=expected_sha256,
            expected_clip_sha256=record["sha256"],
        )

    def load_events(self, identity: ReferenceIdentity) -> EventReference:
        self.check_source(identity)
        exports = self.clips[identity.clip_id]["exports"]
        paths = {
            kind: checked_path(self.root, exports[f"scene/{kind}"]["path"])
            for kind in ("metadata", "scene")
        }
        for kind, path in paths.items():
            if dual_sha256(path) != exports[f"scene/{kind}"]["sha256"]:
                raise ValueError(f"Benchmark event scene {kind} checksum mismatch")
        metadata = read_json(paths["metadata"])
        if (
            metadata["dataset_clip_id"] != identity.clip_id
            or metadata["scene_schema_version"] != self.scene_version
            or metadata["ball_events"]["source"] != "annotation"
        ):
            raise ValueError("Expected annotation events on this clip from a Meiji benchmark")
        with np.load(paths["scene"], allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("Duplicate keys in benchmark scene archive")
            if (
                int(archive["num_frames"]),
                float(archive["fps"]),
                int(archive["width"]),
                int(archive["height"]),
            ) != (
                identity.num_frames,
                identity.fps,
                *identity.source_size_wh,
            ):
                raise ValueError("Benchmark event source frame/image axes disagree")
            columns = {
                name: archive[name] for name in BALL_EVENT_FIELDS if name in archive
            }
        validate_ball_event_columns(
            metadata, identity.num_frames, columns, version=self.scene_version
        )
        frames, kinds = columns["ball_event_frame"], columns["ball_event_kind"]
        coverage = columns["ball_event_coverage"].copy()
        classes = event_classes_for_version(self.scene_version, source="annotation")
        coverage[frames[kinds == classes.index("unknown")]] = False
        return EventReference(
            identity,
            exports["scene/scene"]["sha256"],
            coverage,
            {
                kind: frames[kinds == classes.index(kind)].astype(np.int64)
                for kind in EVENT_KINDS
            },
        )


def load_meiji_benchmark(path: Path, *, expected_sha256: str) -> MeijiBenchmark:
    _require_sha256(expected_sha256)
    if dual_sha256(path) != expected_sha256:
        raise ValueError("Meiji benchmark manifest checksum mismatch")
    data = read_json(path)
    version = data["scene_schema_version"]
    benchmark = data["benchmark_id"]
    if (
        (benchmark, version) not in {
            ("meiji_4cam/multiview-v4", 4),
            ("meiji_4cam/multiview-v5", 5),
            ("meiji_4cam/multiview-v6", 5),
        }
        or (benchmark == "meiji_4cam/multiview-v6" and data.get("pilot") is not False)
        or data["schema"] != "tennis_multiview_benchmark_v1"
    ):
        raise ValueError("Expected a pinned Meiji multiview-v4, v5 or published v6 manifest")
    clips = {row["clip_id"]: row for row in data["clips"]}
    splits = {
        clip: split
        for split in ("train", "val", "test")
        for clip in data["splits"][split]["clip_ids"]
    }
    expected = {f"video_000/clip_{i:03d}" for i in range(69)}
    if (
        clips.keys() != expected
        or len(data["clips"]) != len(clips)
        or set(splits) != set(clips)
        or tuple(
            list(splits.values()).count(split) for split in ("train", "val", "test")
        )
        != (47, 11, 11)
        or sum(
            len(data["splits"][split]["clip_ids"]) for split in ("train", "val", "test")
        )
        != len(splits)
    ):
        raise ValueError(
            "Meiji benchmark must account for all 69 clips in the fixed split"
        )
    return MeijiBenchmark(path.parent, expected_sha256, version, clips, splits)
