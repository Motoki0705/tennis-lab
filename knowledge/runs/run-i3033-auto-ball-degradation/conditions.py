"""Expand the registered comparisons and apply them on one clip's frame clock."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any, cast

import numpy as np
from src.tennis_scene.evaluation.ball3d.degradation import (
    GapSide,
    eligible_gap_anchors,
    event_gap,
    event_windows,
    gaussian_error,
    outlier_error,
    retain_annotations,
    span_mask,
    uniform_missing,
    valid_block_starts,
)

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples

EVENTS = ("serve", "landing", "reply", "deciding_contact", "terminal_event")
GAP_SIDES = ("before", "after")


@dataclass(frozen=True)
class Condition:
    name: str
    family: str
    value: float | int | None = None
    seed: int | None = None
    track: str = ""
    placement: str = ""
    event: str = ""


def conditions(plan: Mapping[str, Any]) -> tuple[Condition, ...]:
    tracks = plan["detector_tracks"]
    seeds = plan["seeds"]
    factory = [Condition("annotation_ball", "annotation")]
    factory.extend(Condition(track, "detector", track=track) for track in tracks)
    for track in tracks:
        factory.append(Condition(f"mask-{track}", "detector-mask", track=track))
        factory.extend(
            Condition(f"recover-{track}-k{radius}", "recovery", radius, track=track)
            for radius in plan["event_radius_frames"]
        )
    for family, axis in (
        ("uniform", "uniform_missing_fraction"),
        ("gaussian", "gaussian_axis_sigma_m"),
        ("outlier", "outlier_fraction"),
    ):
        factory.extend(
            Condition(f"{family}-{value:g}-s{seed}", family, value, seed)
            for value, seed in product(plan[axis], seeds)
        )
    factory.extend(
        Condition(
            f"gap-{where}-l{length}-s{seed}", "gap", length, seed, placement=where
        )
        for length, where, seed in product(
            plan["gap_length_frames"], plan["gap_placement"], seeds
        )
    )
    length = plan["event_family_gap_length_frames"]
    factory.extend(
        Condition(
            f"gap-{event}-{side}-l{length}",
            "event-gap",
            length,
            placement=side,
            event=event,
        )
        for event, side in product(EVENTS, GAP_SIDES)
    )
    return tuple(factory)


def generator(seed: int, clip_index: int, stream: int) -> np.random.Generator:
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, clip_index, stream]))
    )


@dataclass(frozen=True)
class ClipBalls:
    index: int
    annotation: BallSamples
    tracks: Mapping[str, BallSamples]
    anchors: Mapping[str, tuple[int, ...]]

    @property
    def all_anchors(self) -> tuple[int, ...]:
        return tuple(
            sorted({frame for frames in self.anchors.values() for frame in frames})
        )


def gap_ball(
    clip: ClipBalls, condition: Condition, max_length: int
) -> tuple[BallSamples, int]:
    valid = clip.annotation.observed
    length = condition.value
    if type(length) is not int:
        raise ValueError("A gap must declare an integer length")
    where = condition.placement
    if condition.family == "event-gap":
        anchors = eligible_gap_anchors(valid, clip.anchors[condition.event], length)
    else:
        if condition.seed is None:
            raise ValueError("Random gaps require a seed")
        eligible = eligible_gap_anchors(valid, clip.all_anchors, max_length)
        if not eligible:
            return clip.annotation, 0
        if where == "random":
            starts = valid_block_starts(valid, max_length)
            start = int(generator(condition.seed, clip.index, 2).choice(starts))
            return retain_annotations(
                clip.annotation, ~span_mask(len(valid), [(start, start + length)])
            ), 1
        anchor = int(generator(condition.seed, clip.index, 1).choice(eligible))
        anchors = (anchor,)
    if where not in ("before", "after"):
        raise ValueError(f"Unsupported gap placement: {where}")
    side = cast(GapSide, where)
    removed = span_mask(
        len(valid), (event_gap(frame, length, side) for frame in anchors)
    )
    return retain_annotations(clip.annotation, ~removed), len(anchors)


def apply_condition(
    clip: ClipBalls, condition: Condition, *, max_gap: int, outlier_m: float
) -> tuple[BallSamples, int]:
    """Return the replay input and the count of placed gaps, if applicable."""
    family = condition.family
    annotation = clip.annotation
    if family == "annotation":
        return annotation, 0
    if family == "detector":
        return clip.tracks[condition.track], 0
    if family in ("detector-mask", "recovery"):
        keep = clip.tracks[condition.track].observed
        if family == "recovery":
            radius = condition.value
            if type(radius) is not int:
                raise ValueError("A recovery window must declare an integer radius")
            frames = annotation.observed.size
            keep = keep | span_mask(
                frames, event_windows(frames, clip.all_anchors, radius)
            )
        return retain_annotations(annotation, keep), 0
    if family in ("gap", "event-gap"):
        return gap_ball(clip, condition, max_gap)

    seed, value = condition.seed, condition.value
    if seed is None or value is None:
        raise ValueError(f"The {family} condition requires a seed and a parameter")
    if family == "uniform":
        return uniform_missing(annotation, value, generator(seed, clip.index, 0)), 0
    if family == "gaussian":
        return gaussian_error(annotation, value, generator(seed, clip.index, 3)), 0
    if family == "outlier":
        return outlier_error(
            annotation, value, outlier_m, generator(seed, clip.index, 4)
        ), 0
    raise ValueError(f"Unsupported condition: {family}")
