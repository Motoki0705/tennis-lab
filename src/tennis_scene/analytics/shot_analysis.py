"""Shared stroke and contact-zone conditions for non-serve shot analysis."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Literal, cast, get_args

from src.utils.schema.court import HALF_LENGTH, SERVICE_LINE_DISTANCE

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_attribution import Row
    from src.tennis_scene.analytics.statistics_inputs import Contact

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
_SERVES = ("serve_overhead", "serve_underhand")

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


def shot_analysis_exclusion(shot: Contact) -> str | None:
    if shot.role == "serve" or shot.stroke in _SERVES:
        return "serve_attempt"
    return shot.exclusion


def shot_analysis_coverage(contacts: Iterable[Contact]) -> dict[str, object]:
    strokes: Counter[str] = Counter()
    zones: Counter[str] = Counter()
    unknown_stroke: Counter[str] = Counter()
    missing_zones: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    volley_center = shots = 0
    for shot in contacts:
        exclusion = shot_analysis_exclusion(shot)
        if shot.stroke is None and exclusion != "serve_attempt":
            unknown_stroke[exclusion or "shot_subtype_unknown"] += 1
        if exclusion is not None:
            excluded[exclusion] += 1
            continue
        shots += 1
        if shot.stroke == "volley_center":
            volley_center += 1
        elif shot.stroke is not None:
            strokes[shot.stroke] += 1
        if shot.zone.zone is not None:
            zones[shot.zone.zone] += 1
        elif shot.zone.missing_reason is not None:
            missing_zones[shot.zone.missing_reason] += 1
    return {
        "analyzed_shots": shots,
        "by_stroke": dict.fromkeys(ANALYSIS_STROKES, 0) | dict(strokes),
        "by_zone": dict.fromkeys(CONTACT_ZONES, 0) | dict(zones),
        "zone_missing_by_reason": dict(missing_zones),
        "unknown_stroke": sum(unknown_stroke.values()),
        "unknown_stroke_by_reason": dict(unknown_stroke),
        "volley_center": volley_center,
        "excluded_by_reason": dict(excluded),
    }
