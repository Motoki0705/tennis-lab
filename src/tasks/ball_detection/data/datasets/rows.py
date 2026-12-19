"""Source-specific annotation parsing and validation on the clip frame axis."""

from __future__ import annotations

import csv
import io
from fractions import Fraction
from struct import Struct
from typing import Any

from src.tasks.ball_detection.data.datasets.contracts import (
    TRACKNET_COLUMNS,
    TRACKNET_EVENTS,
    BallObservation,
    ClipMetadata,
    Coordinate,
    ExternalClip,
    ExternalFrame,
    FrameRecord,
    Indices,
    MeijiClip,
    MeijiFrame,
    TrackNetClip,
    TrackNetFrame,
    WebClip,
    WebFrame,
    inside,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.external import (
    check_external_clip,
    check_external_row,
    read_external_rows,
)
from src.tasks.ball_detection.data.datasets.integrity import parse_json
from src.tasks.ball_detection.video_identity import occlusion_flag

_WEB_STATES = {
    "visible": "observed",
    "interpolated": "interpolated",
    "out_of_frame": "out_of_frame",
    "unresolved": "unresolved",
}
_MEIJI_3CAM_STATES = {
    "observed": "visible",
    "interpolated": "not_independently_visible",
    "occlusion_estimated": "occluded",
    "unresolved": "unknown",
}
_MEIJI_4CAM_VISIBILITY = {
    "yes",
    "no",
    "visible",
    "verified",
    "out_of_frame",
    "unverified",
}
_FLOAT32 = Struct("<f")


def json_lines(data: bytes) -> list[Any]:
    return [parse_json(line) for line in data.splitlines()]


def _csv_int(field: str) -> int | None:
    if not field:
        return None
    result = int(field)
    if str(result) != field:
        raise ValueError(f"Noncanonical CSV integer {field!r}")
    return result


def _csv_rows(data: bytes) -> tuple[TrackNetFrame, ...]:
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if tuple(next(reader, ())) != TRACKNET_COLUMNS:
        raise ValueError(f"Expected TrackNet CSV columns {TRACKNET_COLUMNS}")
    rows = []
    for values in reader:
        raw = dict(zip(TRACKNET_COLUMNS, values, strict=True))
        rows.append(
            TrackNetFrame.model_validate(
                {
                    **raw,
                    **{
                        k: _csv_int(raw[k])
                        for k in (
                            "frame_index",
                            "pts",
                            "visibility",
                            "raw_x",
                            "raw_y",
                            "raw_status",
                        )
                    },
                    **{
                        k: float(raw[k]) if raw[k] else None
                        for k in ("stored_x", "stored_y")
                    },
                    "kind": raw["kind"] or None,
                }
            )
        )
    return tuple(rows)


def _matches_scaled_point(
    stored: Coordinate | None,
    native: Coordinate | None,
    scale: float,
    *,
    previously_stored: bool = False,
) -> bool:
    """Match the native-pixel or previously stored float32 resize path."""
    if native is None or stored is None:
        return native is None and stored is None
    if previously_stored:
        native = (_as_float32(native[0]), _as_float32(native[1]))
    return bool(
        stored == (_as_float32(native[0] * scale), _as_float32(native[1] * scale))
    )


def _as_float32(value: float) -> float:
    return float(_FLOAT32.unpack(_FLOAT32.pack(value))[0])


def _check_support_frames(support: Indices | None, frame_count: int) -> None:
    if support is not None and (
        tuple(sorted(set(support))) != support or any(k >= frame_count for k in support)
    ):
        raise ValueError("support must be unique, increasing and within the clip")


def _interpolation_endpoints(point: BallObservation, index: int) -> tuple[int, int]:
    support = point.support_frames
    if support is None or len(support) != 2 or not support[0] < index < support[1]:
        raise ValueError("Interpolation endpoints must bracket the frame")
    return support[0], support[1]


def _check_scaled_point(
    point: BallObservation, clip: WebClip | MeijiClip, scale: float
) -> None:
    located = point.kind not in ("out_of_frame", "unresolved")
    if (point.xy_image is not None) != located or (
        not located and point.xy_native is not None
    ):
        raise ValueError("Point coordinates disagree with its kind")
    if point.xy_image is not None and not inside(point.xy_image, clip.image_size):
        raise ValueError("Point outside the stored image")
    if point.xy_native is not None and not inside(point.xy_native, clip.native_size):
        raise ValueError("Point outside the native image")
    if isinstance(clip, WebClip) and clip.source_id is not None:
        if point.xy_image != point.xy_native:
            raise ValueError("Published Web coordinates must be native")
    elif not _matches_scaled_point(point.xy_image, point.xy_native, scale) and not (
        isinstance(clip, WebClip)
        and _matches_scaled_point(
            point.xy_image, point.xy_native, scale, previously_stored=True
        )
    ):
        raise ValueError("Stored point disagrees with the native point")
    _check_support_frames(point.support_frames, clip.frame_count)


def _check_camera_observation(row: WebFrame, clip: WebClip) -> None:
    """Direct observations and support use absolute original-video indices."""
    index, count = row.source_frame_index, clip.source_frame_count
    if (
        index is None
        or count is None
        or index >= count
        or row.pts != row.source_pts
        or row.reviewed is not None
        or not row.is_target
        or row.boundaries is not None
    ):
        raise ValueError("Invalid Web camera timeline or processing state")
    if row.presence == "no_active_ball" and not row.balls:
        return
    if len(row.balls) != 1:
        raise ValueError("Expected one camera track or explicit absence")
    point = row.balls[0]
    if point.confidence is not None or point.reported_visibility is not None:
        raise ValueError("Unexpected camera point evidence")
    support = point.support_frames
    _check_support_frames(support, count)
    if point.xy_image != point.xy_native:
        raise ValueError("Camera coordinates must be native")
    if point.xy_native is None:
        if support is not None or (row.presence, point.kind, point.occluded) not in {
            ("unknown", "unresolved", None),
            ("in_frame", "unresolved", True),
            ("out_of_frame", "out_of_frame", None),
        }:
            raise ValueError("Camera position and absence disagree")
        return
    if (
        row.presence != "in_frame"
        or support is None
        or not inside(point.xy_native, clip.native_size, pixel_centers=True)
        or point.kind
        not in {"observed", "interpolated", "estimated", "occlusion_estimated"}
        or (point.kind == "observed" and (support or point.occluded is not False))
        or (point.kind == "occlusion_estimated" and point.occluded is not True)
    ):
        raise ValueError("Invalid native camera point or provenance")
    if point.kind == "interpolated":
        _interpolation_endpoints(point, index)


def _check_web(
    row: WebFrame, clip: WebClip, rows: tuple[FrameRecord, ...], scale: float
) -> None:
    if (row.source_pts is None) != (clip.source_time_base is None) or (
        (row.source_frame_index is None) != (row.source_pts is None)
    ):
        raise ValueError("Incomplete Web source timing")
    campaign_review = clip.source_id is not None and clip.camera_id is None
    if isinstance(row.notes, str):
        if campaign_review:
            raise ValueError("A campaign review requires structured notes")
    elif not campaign_review or len({note.note_id for note in row.notes}) != len(
        row.notes
    ):
        raise ValueError("Unexpected or duplicate campaign review notes")
    tracks = {point.track_id for point in row.balls}
    if None in tracks or len(tracks) != len(row.balls):
        raise ValueError("Missing or duplicate Web track ID")
    if clip.camera_id is not None:
        _check_camera_observation(row, clip)
        return
    if row.reviewed is None:
        raise ValueError("Missing Web review decision")
    if clip.source_id is None:
        if row.presence is not None or row.boundaries is not None:
            raise ValueError("Unexpected review decision without a Web source")
    elif (
        row.presence not in ("absent", "present", "unknown")
        or row.boundaries is None
        or bool(row.boundaries) != row.break_before
        or (not row.reviewed and (row.presence != "unknown" or row.boundaries))
        or (row.presence == "unknown" and row.balls)
        or (row.presence == "present")
        != any(point.kind != "out_of_frame" for point in row.balls)
    ):
        raise ValueError("Web observations disagree with the review decision")
    for point in row.balls:
        _check_scaled_point(point, clip, scale)
        visibility = point.reported_visibility
        expected = _WEB_STATES.get(visibility) if isinstance(visibility, str) else None
        if visibility == "occluded":
            expected = "unresolved" if point.xy_image is None else "occlusion_estimated"
        if (
            point.kind != expected
            or point.occluded is not (visibility == "occluded")
            or point.confidence is not None
        ):
            raise ValueError("Web point disagrees with the reported state")
        if point.kind == "interpolated":
            start, end = _interpolation_endpoints(point, row.frame_index)
            for endpoint in (rows[start], rows[end]):
                if not isinstance(endpoint, WebFrame) or not any(
                    ball.track_id == point.track_id and ball.kind == "observed"
                    for ball in endpoint.balls
                ):
                    raise ValueError(
                        "Web interpolation endpoints must be directly observed on the same track"
                    )
            if any(
                isinstance(frame, WebFrame) and frame.break_before
                for frame in rows[start : end + 1]
            ):
                raise ValueError("Web interpolation crosses a boundary")
        elif point.support_frames is not None:
            raise ValueError("Web support requires an interpolated point")


def _check_tracknet(row: TrackNetFrame, clip: TrackNetClip) -> None:
    if row.filename != f"{row.frame_index:04d}.jpg" or row.pts != row.frame_index:
        raise ValueError("TrackNet filename or nominal PTS differs from frame index")
    located = row.kind is not None
    if (row.stored_x is not None) != located or (row.stored_y is not None) != located:
        raise ValueError("TrackNet stored coordinate disagrees with point kind")
    if (
        row.stored_x is not None
        and row.stored_y is not None
        and not inside((row.stored_x, row.stored_y), clip.image_size)
    ):
        raise ValueError("TrackNet stored point outside the image")
    if (located and row.event == "unlabeled") or (
        not located and row.event in ("hit", "bounce")
    ):
        raise ValueError("TrackNet point presence disagrees with event")
    if not clip.original_annotation_available:
        if any(
            value is not None
            for value in (row.visibility, row.raw_x, row.raw_y, row.raw_status)
        ):
            raise ValueError("TrackNet raw label without an original annotation")
        return
    visibility = row.visibility
    if visibility is None:
        raise ValueError("Missing original TrackNet visibility")
    expected = {0: None, 1: "observed", 2: "observed", 3: "occlusion_estimated"}[
        visibility
    ]
    event = "unlabeled" if row.raw_status is None else TRACKNET_EVENTS[row.raw_status]
    if row.kind != expected or row.event != event:
        raise ValueError(
            "TrackNet raw visibility or status disagrees with stored annotation"
        )
    width, height = clip.native_size
    if (row.raw_x is not None and row.raw_x > width) or (
        row.raw_y is not None and row.raw_y > height
    ):
        raise ValueError("Invalid TrackNet raw coordinate")
    if located and (
        row.raw_status is None
        or row.raw_x is None
        or row.raw_y is None
        or (row.stored_x, row.stored_y)
        != (min(row.raw_x, width - 1), min(row.raw_y, height - 1))
    ):
        raise ValueError(
            "TrackNet stored point disagrees with raw pixels and far border rule"
        )
    if not located and row.raw_status not in (None, 0):
        raise ValueError("Invisible TrackNet frame has a hit or bounce")


def _check_meiji(
    row: MeijiFrame,
    clip: MeijiClip,
    rows: tuple[FrameRecord, ...],
    scale: float,
    elapsed: float,
) -> None:
    point = row.point
    if clip.recording_kind == "3cam":
        _check_scaled_point(point, clip, scale)
        if point.kind not in _MEIJI_3CAM_STATES or (
            point.reported_visibility != _MEIJI_3CAM_STATES[point.kind]
            or point.occluded is not (point.kind == "occlusion_estimated")
            or point.track_id is None
            or point.confidence is not None
            or row.break_before is None
            or row.annotation_pts != row.pts
            or row.time_seconds is None
            or row.reported_occlusion is not None
        ):
            raise ValueError(
                "Meiji 3cam point disagrees with its original state or timing"
            )
        native, normalized = point.xy_native, row.normalized_xy
        if (native is None) != (normalized is None) or (
            native is not None
            and normalized is not None
            and any(
                not 0 <= unit <= 1 or abs(pixel - unit * size) > 1e-3
                for pixel, unit, size in zip(
                    native, normalized, clip.native_size, strict=True
                )
            )
        ):
            raise ValueError("Meiji 3cam normalized and native points disagree")
        if point.kind == "interpolated":
            start, end = _interpolation_endpoints(point, row.frame_index)
            for endpoint in (rows[start], rows[end]):
                if (
                    not isinstance(endpoint, MeijiFrame)
                    or endpoint.point.kind != "observed"
                    or endpoint.point.track_id != point.track_id
                    or endpoint.segment_id != row.segment_id
                ):
                    raise ValueError(
                        "Meiji 3cam interpolation needs observed endpoints on the same track and segment"
                    )
            if any(
                isinstance(frame, MeijiFrame) and frame.break_before
                for frame in rows[start + 1 : end + 1]
            ):
                raise ValueError("Meiji 3cam interpolation crosses a boundary")
        estimation = row.occlusion_estimation
        if estimation is not None:
            start, end = estimation.context_range_inclusive
            if (
                point.kind != "occlusion_estimated"
                or not start <= row.frame_index <= end < clip.frame_count
                or (
                    estimation.support_frames != point.support_frames
                    or any(
                        not start <= frame <= end for frame in estimation.support_frames
                    )
                )
            ):
                raise ValueError("Invalid Meiji occlusion context")
        return
    if point.track_id is not None or point.kind not in {
        "observed",
        "estimated",
        "candidate_supported",
        "interpolated",
    }:
        raise ValueError("Invalid Meiji 4cam track or point kind")
    visibility = point.reported_visibility
    if (
        visibility is not None
        and not isinstance(visibility, bool)
        and (
            not isinstance(visibility, str) or visibility not in _MEIJI_4CAM_VISIBILITY
        )
    ):
        raise ValueError("Invalid Meiji 4cam reported visibility")
    if row.reported_occlusion is not None and point.occluded != occlusion_flag(
        row.reported_occlusion
    ):
        raise ValueError("Meiji 4cam occlusion disagrees with its annotation")
    if row.annotation_pts is not None and row.annotation_pts != row.pts:
        raise ValueError("Meiji 4cam annotation PTS differs from decoded PTS")
    if row.time_seconds is not None and abs(row.time_seconds - elapsed) > 1e-6:
        raise ValueError("Meiji 4cam declared time and decoded elapsed time differ")
    if (
        point.xy_native is None
        or point.xy_image is None
        or min(*clip.native_size, *clip.image_size) < 2
    ):
        raise ValueError("Meiji 4cam requires a native and a stored coordinate")
    if point.xy_image != resize_by_endpoints(
        point.xy_native, clip.native_size, clip.image_size
    ):
        raise ValueError(
            "Meiji 4cam stored coordinate disagrees with the endpoint transform"
        )
    _check_support_frames(point.support_frames, clip.frame_count)
    if row.occlusion_estimation is not None or row.normalized_xy is not None:
        raise ValueError("Invalid Meiji 4cam coordinate evidence")


def check_frames(clip: ClipMetadata, rows: tuple[FrameRecord, ...]) -> None:
    if len(rows) != clip.frame_count:
        raise ValueError(
            f"{clip.clip_id}: {len(rows)} annotation rows for {clip.frame_count} frames"
        )
    first = rows[0]
    time_base = Fraction(clip.time_base)
    seconds_per_tick = float(time_base)
    scale = clip.image_size[0] / clip.native_size[0]
    relative_rate = (
        time_base / Fraction(clip.source_time_base)
        if isinstance(clip, WebClip) and clip.source_time_base is not None
        else None
    )
    previous_pts: int | None = None
    for index, row in enumerate(rows):
        try:
            if row.frame_index != index or (
                previous_pts is not None and row.pts <= previous_pts
            ):
                raise ValueError("Missing, duplicate or unordered frame index or PTS")
            previous_pts = row.pts
            if (
                isinstance(clip, WebClip)
                and isinstance(row, WebFrame)
                and isinstance(first, WebFrame)
            ):
                _check_web(row, clip, rows, scale)
                if relative_rate is not None:
                    assert row.source_pts is not None and first.source_pts is not None
                    assert first.source_frame_index is not None
                    if (
                        row.source_frame_index != first.source_frame_index + index
                        or (row.source_pts - first.source_pts)
                        * relative_rate.denominator
                        != (row.pts - first.pts) * relative_rate.numerator
                    ):
                        raise ValueError(
                            "Web source frame or relative PTS disagrees with the clip"
                        )
            elif isinstance(clip, TrackNetClip) and isinstance(row, TrackNetFrame):
                _check_tracknet(row, clip)
            elif isinstance(clip, MeijiClip) and isinstance(row, MeijiFrame):
                _check_meiji(
                    row, clip, rows, scale, (row.pts - first.pts) * seconds_per_tick
                )
            elif isinstance(clip, ExternalClip) and isinstance(row, ExternalFrame):
                check_external_row(clip, row)
            else:
                raise ValueError("Annotation rows do not match the dataset source")
        except ValueError as error:
            raise ValueError(f"{clip.clip_id} frame {index}: {error}") from error
    if isinstance(clip, ExternalClip):
        check_external_clip(
            clip, tuple(row for row in rows if isinstance(row, ExternalFrame))
        )


def read_frames(clip: ClipMetadata, data: bytes) -> tuple[FrameRecord, ...]:
    try:
        if isinstance(clip, WebClip):
            return tuple(WebFrame.model_validate(row) for row in json_lines(data))
        if isinstance(clip, TrackNetClip):
            return _csv_rows(data)
        if isinstance(clip, ExternalClip):
            return read_external_rows(clip, data)
        return tuple(MeijiFrame.model_validate(row) for row in json_lines(data))
    except ValueError as error:
        raise ValueError(f"{clip.annotation}: invalid annotation: {error}") from error
