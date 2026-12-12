"""Source-specific annotation parsing and validation on the clip frame axis."""

from __future__ import annotations

import csv
import io
from fractions import Fraction
from typing import Any

from src.tasks.ball_detection.data.datasets.contracts import (
    TRACKNET_COLUMNS,
    TRACKNET_EVENTS,
    BallObservation,
    ClipMetadata,
    FrameRecord,
    MeijiClip,
    MeijiFrame,
    TrackNetClip,
    TrackNetFrame,
    WebClip,
    WebFrame,
    inside,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.integrity import parse_json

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


def _check_legacy_point(point: BallObservation, clip: ClipMetadata) -> None:
    located = point.kind not in ("out_of_frame", "unresolved")
    if (point.xy_image is not None) != located or (
        not located and point.xy_native is not None
    ):
        raise ValueError("Point coordinates disagree with its kind")
    if point.xy_image is not None and not inside(point.xy_image, clip.image_size):
        raise ValueError("Point outside the stored image")
    if point.xy_native is not None and not inside(point.xy_native, clip.native_size):
        raise ValueError("Point outside the native image")
    if point.support_frames is not None and (
        len(set(point.support_frames)) != len(point.support_frames)
        or any(k >= clip.frame_count for k in point.support_frames)
    ):
        raise ValueError("Invalid or duplicate support frame")


def _check_web(row: WebFrame, clip: WebClip) -> None:
    if (row.source_pts is None) != (clip.source_time_base is None) or (
        (row.source_frame_index is None) != (row.source_pts is None)
    ):
        raise ValueError("Incomplete Web source timing")
    tracks = {point.track_id for point in row.balls}
    if None in tracks or len(tracks) != len(row.balls):
        raise ValueError("Missing or duplicate Web track ID")
    for point in row.balls:
        _check_legacy_point(point, clip)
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
        if (point.xy_native is None) != (point.xy_image is None):
            raise ValueError("Missing Web native point")
        support = point.support_frames
        if support is None:
            if point.kind == "interpolated":
                raise ValueError("Missing Web interpolation support")
        elif (
            point.kind != "interpolated"
            or len(support) != 2
            or not support[0] < row.frame_index < support[1]
        ):
            raise ValueError("Web interpolation endpoints must bracket the frame")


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


def _check_meiji(row: MeijiFrame, clip: MeijiClip) -> None:
    point = row.point
    if clip.recording_kind == "3cam":
        _check_legacy_point(point, clip)
        if point.kind not in _MEIJI_3CAM_STATES or (
            point.reported_visibility != _MEIJI_3CAM_STATES[point.kind]
            or point.occluded is not (point.kind == "occlusion_estimated")
            or point.track_id is None
            or point.confidence is not None
            or row.break_before is None
            or row.annotation_pts != row.pts
            or (point.xy_native is None) != (point.xy_image is None)
        ):
            raise ValueError(
                "Meiji 3cam point disagrees with its original state or timing"
            )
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
    if point.support_frames is not None and any(
        frame >= clip.frame_count for frame in point.support_frames
    ):
        raise ValueError("Meiji 4cam support outside clip")
    if row.occlusion_estimation is not None or row.normalized_xy is not None:
        raise ValueError("Invalid Meiji 4cam coordinate evidence")


def check_frames(clip: ClipMetadata, rows: tuple[FrameRecord, ...]) -> None:
    if len(rows) != clip.frame_count:
        raise ValueError(
            f"{clip.clip_id}: {len(rows)} annotation rows for {clip.frame_count} frames"
        )
    first = rows[0]
    relative_rate = (
        Fraction(clip.time_base) / Fraction(clip.source_time_base)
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
                _check_web(row, clip)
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
                _check_meiji(row, clip)
            else:
                raise ValueError("Annotation rows do not match the dataset source")
        except ValueError as error:
            raise ValueError(f"{clip.clip_id} frame {index}: {error}") from error


def read_frames(clip: ClipMetadata, data: bytes) -> tuple[FrameRecord, ...]:
    try:
        if isinstance(clip, WebClip):
            return tuple(WebFrame.model_validate(row) for row in json_lines(data))
        if isinstance(clip, TrackNetClip):
            return _csv_rows(data)
        return tuple(MeijiFrame.model_validate(row) for row in json_lines(data))
    except ValueError as error:
        raise ValueError(f"{clip.annotation}: invalid annotation: {error}") from error
