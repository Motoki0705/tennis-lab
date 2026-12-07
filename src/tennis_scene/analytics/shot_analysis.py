"""Shared stroke and contact-zone conditions for non-serve shot analysis."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import TYPE_CHECKING, Literal, cast, get_args

from src.utils.schema.court import HALF_LENGTH, SERVICE_LINE_DISTANCE

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_attribution import Row

AnalysisStroke = Literal[
    "forehand", "backhand", "volley_forehand", "volley_backhand", "smash"
]
StrokeType = Literal[
    AnalysisStroke, "volley_center", "serve_overhead", "serve_underhand"
]
ContactZone = Literal[
    "net_front", "service_line", "midcourt", "baseline", "behind_baseline"
]
CONTACT_ZONE_VERSION: Literal["contact_zone.v1"] = "contact_zone.v1"
TRAJECTORY_VERSION: Literal["shot_trajectory.v1"] = "shot_trajectory.v1"
TrajectoryPoint = tuple[float, float, float, float]
CONTACT_ZONES = get_args(ContactZone)
ANALYSIS_STROKES = get_args(AnalysisStroke)
_ZONE_EDGES_M = (
    SERVICE_LINE_DISTANCE - 1.0,
    SERVICE_LINE_DISTANCE + 1.0,
    HALF_LENGTH - 1.0,
    HALF_LENGTH + 1.0,
)
_STROKE_LABELS = {
    "groundstroke_forehand": "forehand",
    "groundstroke_backhand": "backhand",
}

SHOT_MISS_RESULTS: dict[str, str | None] = {
    "shot.miss_rate": None,
    "shot.net_error_rate": "net_error",
    "shot.out_long_rate": "out_long",
    "shot.out_wide_rate": "out_wide",
    "shot.out_both_rate": "out_both",
}
SHOT_MEASUREMENT_UNITS: dict[str, Literal["kmh", "m"]] = {
    "shot.mean_speed": "kmh",
    "shot.mean_contact_height": "m",
}
SHOT_ANALYSIS_METRICS = SHOT_MISS_RESULTS.keys() | SHOT_MEASUREMENT_UNITS.keys()


def stroke_type(subtype: str | None) -> StrokeType | None:
    label = _STROKE_LABELS.get(subtype, subtype) if subtype is not None else None
    return cast(StrokeType, label) if label in get_args(StrokeType) else None


@dataclass(frozen=True)
class ContactZoneEvidence:
    zone: ContactZone | None
    missing_reason: str | None


def nearest_contact_zone(evidence: ContactZoneEvidence, y: float | None) -> ContactZone | None:
    """Assign a held boundary window by its representative contact coordinate."""
    if evidence.zone is not None:
        return evidence.zone
    if (
        evidence.missing_reason in ("contact_zone_boundary_spanned", "contact_zone_window_incomplete")
        and y is not None and isfinite(y)
    ):
        return cast(ContactZone, CONTACT_ZONES[bisect_right(_ZONE_EDGES_M, abs(y))])
    return None


def contact_zone(
    ys: Sequence[float], *, has_contact: bool, complete: bool
) -> ContactZoneEvidence:
    if not has_contact or not ys:
        return ContactZoneEvidence(None, "contact_coordinates_missing")
    low, high = min(ys), max(ys)
    nearest = 0.0 if low <= 0 <= high else min(abs(low), abs(high))
    farthest = max(abs(low), abs(high))
    index = bisect_right(_ZONE_EDGES_M, nearest)
    if index != bisect_right(_ZONE_EDGES_M, farthest):
        return ContactZoneEvidence(None, "contact_zone_boundary_spanned")
    if not complete:
        return ContactZoneEvidence(None, "contact_zone_window_incomplete")
    return ContactZoneEvidence(CONTACT_ZONES[index], None)


def merged_contact_zone(geometry: Sequence[Row]) -> ContactZoneEvidence:
    if not geometry:
        return ContactZoneEvidence(None, "shot_geometry_missing")
    observations = [row["quality_json"].get("contact_zone") for row in geometry]
    current = [row for row in observations if row is not None]
    if not current:
        return ContactZoneEvidence(None, "contact_zone_not_generated")
    if any(row["version"] != CONTACT_ZONE_VERSION for row in current):
        raise ValueError("Unexpected persisted contact-zone version")
    zones = {row["zone"] for row in current} - {None}
    reasons = {row["missing_reason"] for row in current} - {None}
    if len(zones) > 1:
        return ContactZoneEvidence(None, "overlapping_contact_zones_conflict")
    if "contact_zone_boundary_spanned" in reasons:
        return ContactZoneEvidence(None, "contact_zone_boundary_spanned")
    if zones:
        zone = next(iter(zones))
        if zone not in CONTACT_ZONES:
            raise ValueError(f"Unexpected persisted contact zone {zone!r}")
        return ContactZoneEvidence(zone, None)
    if len(reasons) == 1:
        return ContactZoneEvidence(None, next(iter(reasons)))
    return ContactZoneEvidence(None, "contact_zone_unresolved")


def shot_conditions() -> Iterable[dict[str, str]]:
    yield from ({"stroke": stroke} for stroke in ANALYSIS_STROKES)
    yield from ({"zone": zone} for zone in CONTACT_ZONES)
    yield from (
        {"stroke": stroke, "zone": zone}
        for stroke, zone in product(ANALYSIS_STROKES, CONTACT_ZONES)
    )


def shot_condition_key(bins: dict[str, str]) -> str:
    return "&".join(
        f"{axis}={bins[axis]}" for axis in ("stroke", "zone") if axis in bins
    )


def shot_trajectory_record(
    geometry: Row | None, clips: Mapping[int, Row]
) -> tuple[Row | None, str | None]:
    """Read the saved trajectory and its input pins in source court coordinates."""
    if geometry is None:
        return None, "shot_geometry_missing"
    quality = geometry["quality_json"]
    trajectory = quality.get("trajectory")
    if trajectory is None:
        return None, quality.get("trajectory_missing_reason") or "trajectory_not_generated"
    clip = clips[geometry["clip_id"]]
    if clip["scene_npz_sha256"] is None:
        return None, "trajectory_scene_provenance_missing"
    return {
        **trajectory,
        "input": {
            "scene_schema_version": quality["scene_schema_version"],
            "scene_sha256": clip["scene_npz_sha256"],
            "geometry_version": geometry["definition_version"],
            "observation_sha256": quality.get("ball_observation_sha256"),
        },
    }, None
