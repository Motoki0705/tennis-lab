"""Shared annotation facts for supervision, review and statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, get_args

import numpy as np
from numpy.typing import NDArray

from .contracts import Event, PointKind, inside
from .reader import BallSample, CameraClip

POINT_KIND_NAMES: tuple[str, ...] = get_args(PointKind)
POINT_KIND_CODES = {name: code for code, name in enumerate(POINT_KIND_NAMES)}
EVENTS: tuple[str, ...] = get_args(Event)


def excluded_by_review(sample: BallSample) -> bool:
    """Neither an unknown decision nor a blocking note permits supervision."""
    return bool(sample.presence_unknown or sample.has_blocking_note)


def unidentified_balls(sample: BallSample) -> bool:
    """Ball-YOLO boxes carry no identity: with several boxes the ball in play is unknown."""
    return sample.dataset == "ball_yolo" and len(sample.balls) > 1


def scored(sample: BallSample) -> bool:
    """Observed-only display policy. An uncertain point excludes the whole frame."""
    return (
        sample.annotated
        and not excluded_by_review(sample)
        and not unidentified_balls(sample)
        and (sample.review_notes is None or sample.is_target)
        and all(
            p.kind == "out_of_frame"
            or (
                p.kind == "observed"
                and p.reported_visibility != "out_of_frame"
                and p.xy_image is not None
                and inside(p.xy_image, sample.image_size, pixel_centers=True)
            )
            for p in sample.balls
        )
    )


@dataclass(frozen=True)
class AnnotationStates:
    annotated: NDArray[np.bool_]
    review_recorded: NDArray[np.bool_]
    reviewed: NDArray[np.bool_]
    target: NDArray[np.bool_]
    count: NDArray[np.int64]
    kinds: NDArray[np.int64]  # frames x point kinds: instance counts
    located: NDArray[np.int64]
    occluded: NDArray[np.int64]
    occluded_located: NDArray[np.int64]
    occluded_unlocated: NDArray[np.int64]
    xy: NDArray[np.float64]  # single instance only; ambiguous frames stay NaN
    track: NDArray[np.int64]
    times: NDArray[np.float64]
    boundaries: NDArray[np.bool_]
    events: NDArray[np.uint8]
    in_bounds: NDArray[np.bool_]
    unknown: NDArray[np.bool_]
    review_excluded: NDArray[np.bool_]

    @property
    def visible_observation(self) -> NDArray[np.bool_]:
        return (
            self.annotated
            & (self.count == 1)
            & (self.kinds[:, POINT_KIND_CODES["observed"]] == 1)
        )

    @property
    def evidence(self) -> NDArray[np.bool_]:
        return (
            ~self.unknown
            & self.annotated
            & self.target
            & (self.count == 1)
            & (self.kinds[:, POINT_KIND_CODES["out_of_frame"]] == 0)
        )

    @property
    def supervision(self) -> NDArray[np.bool_]:
        return (
            self.visible_observation & self.target & self.in_bounds & ~self.review_excluded
        )

    def review_records(self) -> list[dict[str, Any]]:
        records = []
        evidence = self.evidence
        for i in range(len(self.count)):
            kinds = [
                POINT_KIND_NAMES[k]
                for k in range(len(POINT_KIND_NAMES))
                for _ in range(int(self.kinds[i, k]))
            ]
            reasons = []
            if not self.target[i]:
                reasons.append("reference_only")
            if not self.annotated[i]:
                reasons.append("unreviewed")
            if self.unknown[i]:
                reasons.append("unknown")
            elif not self.count[i]:
                reasons.append("no_ball")
            elif self.count[i] > 1:
                reasons.append("multiple_balls")
            elif kinds == ["out_of_frame"]:
                reasons.append("out_of_frame")
            records.append(
                dict(
                    kinds=kinds,
                    located_count=int(self.located[i]),
                    annotated=bool(self.annotated[i]),
                    reviewed=bool(self.reviewed[i]) if self.review_recorded[i] else None,
                    is_target=bool(self.target[i]),
                    evidence=bool(evidence[i]),
                    exclusion_reasons=reasons,
                )
            )
        return records


def annotation_states(clip: CameraClip) -> AnnotationStates:
    """Count instances separately from frames. Use original pixels for motion."""
    n = len(clip)
    kinds: NDArray[np.int64] = np.zeros((n, len(POINT_KIND_NAMES)), np.int64)
    located: NDArray[np.int64] = np.zeros(n, np.int64)
    hidden: NDArray[np.int64] = np.zeros(n, np.int64)
    hidden_xy: NDArray[np.int64] = np.zeros(n, np.int64)
    xy: NDArray[np.float64] = np.full((n, 2), np.nan, np.float64)
    tracks: dict[str | None, int] = {}
    track: NDArray[np.int64] = np.full(n, -1, np.int64)
    annotated: NDArray[np.bool_] = np.zeros(n, bool)
    review_recorded: NDArray[np.bool_] = np.zeros(n, bool)
    reviewed: NDArray[np.bool_] = np.zeros(n, bool)
    target: NDArray[np.bool_] = np.zeros(n, bool)
    bounds: NDArray[np.bool_] = np.zeros(n, bool)
    unknown: NDArray[np.bool_] = np.zeros(n, bool)
    review_excluded: NDArray[np.bool_] = np.zeros(n, bool)
    breaks: NDArray[np.bool_] = np.zeros(n, bool)
    times: NDArray[np.float64] = np.zeros(n, np.float64)
    events: NDArray[np.uint8] = np.zeros(n, np.uint8)
    first = clip.rows[0].pts
    for i, sample in enumerate(clip):
        annotated[i], target[i] = sample.annotated, sample.is_target
        review_recorded[i] = sample.reviewed is not None
        reviewed[i] = sample.reviewed is True
        times[i] = float((sample.pts - first) * sample.time_base)
        breaks[i] = bool(sample.break_before)
        events[i] = EVENTS.index(sample.event)
        unknown[i] = sample.presence_unknown
        review_excluded[i] = excluded_by_review(sample)
        for point in sample.balls:
            kinds[i, POINT_KIND_CODES[point.kind]] += 1
            located[i] += int(point.xy_image is not None)
            if point.occluded:
                hidden[i] += 1
                hidden_xy[i] += int(point.xy_image is not None)
            if len(sample.balls) == 1:
                track[i] = tracks.setdefault(point.track_id, len(tracks))
                if point.xy_image is not None:
                    if point.xy_native is None:
                        if sample.image_size != sample.native_size:
                            raise ValueError(
                                "Missing native coordinate for a resized image"
                            )
                        xy[i] = point.xy_image
                    else:
                        xy[i] = point.xy_native
                    bounds[i] = point.reported_visibility != "out_of_frame" and inside(
                        point.xy_image, sample.image_size, pixel_centers=True
                    )
    return AnnotationStates(
        annotated,
        review_recorded,
        reviewed,
        target,
        kinds.sum(axis=1),
        kinds,
        located,
        hidden,
        hidden_xy,
        hidden - hidden_xy,
        xy,
        track,
        times,
        breaks,
        events,
        bounds,
        unknown,
        review_excluded,
    )
