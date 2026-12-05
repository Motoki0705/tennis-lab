"""Vocabulary and bins for descriptive serve statistics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import product
from typing import Literal, get_args

ServeSide = Literal["deuce", "ad"]
ServeType = Literal["serve_overhead", "serve_underhand"]
ServeCourse = Literal["t", "body", "wide"]
ServePointOutcome = Literal["won", "lost"]

SERVE_ANALYSIS_VERSION = "serve_analysis.v1"
SERVE_TYPE_SHARE = "serve.type_share"
SERVE_COURSE_SHARE = "serve.course_share"
SERVE_MEAN_SPEED = "serve.mean_speed"
SERVE_TYPE_VALUES = get_args(ServeType)
SERVE_COURSE_VALUES = get_args(ServeCourse)
SERVE_BIN_VALUES = {
    "serve_side": get_args(ServeSide),
    "point_outcome": get_args(ServePointOutcome),
    "serve_type": SERVE_TYPE_VALUES,
    "serve_course": SERVE_COURSE_VALUES,
}
SERVE_CONDITION_AXES = ("serve_side", "point_outcome")
SERVE_METRIC_AXES = {
    SERVE_TYPE_SHARE: (*SERVE_CONDITION_AXES, "serve_type"),
    SERVE_COURSE_SHARE: (*SERVE_CONDITION_AXES, "serve_course"),
    SERVE_MEAN_SPEED: SERVE_CONDITION_AXES,
}


def serve_metric_bins(metric_id: str) -> Iterable[dict[str, str]]:
    axes = SERVE_METRIC_AXES[metric_id]
    for values in product(*(SERVE_BIN_VALUES[axis] for axis in axes)):
        yield dict(zip(axes, values, strict=True))


def serve_condition_key(bins: Mapping[str, str]) -> str:
    return "&".join(f"{axis}={bins[axis]}" for axis in SERVE_BIN_VALUES if axis in bins)
