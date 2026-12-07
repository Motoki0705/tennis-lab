"""Read pinned geometry inputs and report extraction coverage."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.tennis_scene.analytics.ball_observation import assembly_observation_pins
from src.tennis_scene.analytics.geometry import (
    BIN_VERSION,
    DEFINITION_VERSION,
    DEPTH_BIN_EDGES_M,
    DEPTH_BINS,
    HEIGHT_BIN_WIDTH_M,
    LANES,
    BallTrajectory,
    GeometryEvent,
    GeometryResult,
    MatchFormat,
)
from src.tennis_scene.analytics.ingest.annotation import (
    SPLITS,
    decode_annotation_events,
    validate_annotation_coverage,
)
from src.tennis_scene.ball_event_schema import (
    BALL_EVENT_FIELDS,
    validate_ball_event_columns,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.identity.benchmark import IdentityClip

@dataclass(frozen=True, slots=True)
class GeometryClip:
    clip_id: str
    split: str
    scene_npz_sha256: str
    annotation_sha256: str
    component_sha256: str
    trajectory: BallTrajectory
    events: tuple[GeometryEvent, ...]
    match_format: MatchFormat = "doubles"
    native_clip: IdentityClip | None = None

    @property
    def scene_schema_version(self) -> int:
        return 5 if self.native_clip is not None else 4


def geometry_provenance(
    clip: Mapping[str, Any], manifest_sha256: str
) -> dict[str, int | str]:
    metadata = clip["metadata_json"]
    pins = {
        "manifest_sha256": manifest_sha256,
        "scene_schema_version": clip["scene_schema_version"],
    }
    if "scene_assembly" in metadata:
        return {**pins, **assembly_observation_pins(metadata)}
    return {
        **pins,
        "scene_npz_sha256": clip["scene_npz_sha256"],
        "event_detection_sha256": clip["metadata_json"]["event_detection"]["sha256"],
    }


def read_native_geometry(clip: IdentityClip) -> GeometryClip:
    """Read S4 samples from the pinned v5 export and IDs from its component."""
    metadata = clip.metadata.read_json()
    labels = metadata["ball_events"]
    side_size = metadata["players_per_side"]
    if (
        metadata["scene_schema_version"] != 5
        or metadata["dataset_clip_id"] != clip.clip_id
        or labels["source"] != "annotation"
        or labels["provenance"]["annotation_sha256"] != clip.annotation_sha256
        or type(side_size) is not int
        or side_size not in (1, 2)
    ):
        raise ValueError(
            f"{clip.clip_id}: invalid v5 geometry annotation or match format"
        )
    component = clip.component.read_json()
    evidence = component["payload"]["event_evidence"]
    with clip.open_archive() as archive:
        positions = archive["ball_3d"]
        valid = archive["ball_3d_valid"]
        arrays = {
            name: archive[name] for name in BALL_EVENT_FIELDS if name in archive.files
        }
    if positions.shape != (clip.frames, 3) or positions.dtype != np.float32:
        raise ValueError(f"{clip.clip_id}: invalid v5 ball_3d geometry samples")
    validate_ball_event_columns(metadata, clip.frames, arrays, version=5)
    coverage = arrays["ball_event_coverage"]
    validate_annotation_coverage(coverage, evidence["unlabelable"])
    events = decode_annotation_events(arrays, labels, evidence, clip.frames)
    return GeometryClip(
        clip.clip_id,
        clip.split,
        clip.scene.sha256,
        clip.annotation_sha256,
        clip.component.sha256,
        BallTrajectory(positions, valid, clip.fps, coverage),
        tuple(
            GeometryEvent(
                event.source_event_id,
                event.frame,
                event.kind,
                event.subtype,
                event.frame_uncertainty,
                event.court_side or 0,
                event.status,
                in_point=event.in_point,
                excluded_reason=event.excluded_reason,
            )
            for event in events
        ),
        match_format="singles" if side_size == 1 else "doubles",
        native_clip=clip,
    )


def _bin_counts(
    results: Sequence[GeometryResult],
    height_ids: set[str],
) -> dict[str, dict[str, int]]:
    axes: dict[str, Counter[str]] = {
        "contact_height": Counter(dict.fromkeys(height_ids, 0)),
        "landing_depth": Counter(dict.fromkeys(DEPTH_BINS, 0)),
        "landing_lane": Counter(dict.fromkeys(LANES, 0)),
        "landing_course": Counter({"crosscourt": 0, "down_the_line": 0}),
    }
    for counts in axes.values():
        counts["unassigned"] = 0
    for result in results:
        for shot in result.shots:
            for axis, counts in axes.items():
                counts[shot.bins.get(axis, "unassigned")] += 1
    return {axis: dict(counts) for axis, counts in axes.items()}


def _availability(results: Sequence[GeometryResult]) -> dict[str, Any]:
    count = sum(len(result.shots) for result in results)
    reasons: dict[str, Counter[str]] = {
        field: Counter()
        for field in (
            "contact_zone",
            "contact_height",
            "analysis_contact_position",
            "incoming_speed",
            "outgoing_speed",
            "outgoing_heading",
            "net_crossing",
            "primary_net_crossing",
            "net_center_height",
            "net_clearance_center",
            "net_clearance_bottom",
            "time_to_net",
            "first_bounce",
            "landing_depth",
            "landing_depth_bin",
            "landing_lane",
            "landing_course",
            "line_margin",
            "landing_result",
        )
    }
    shot_statuses: Counter[str] = Counter()
    arc_statuses: Counter[str] = Counter()
    landing_sources: Counter[str] = Counter()
    crossing_directions: Counter[int] = Counter()
    outside_span = 0
    for result in results:
        by_arc = {arc.arc_index: arc.shot_event for arc in result.arcs}
        statuses_by_shot: dict[str, set[str]] = {}
        primary_shots: set[str] = set()
        timed_crossings: set[str] = set()
        for crossing in result.crossings:
            arc_statuses[crossing.status] += 1
            shot_event = by_arc[crossing.arc_index]
            if shot_event is not None:
                statuses_by_shot.setdefault(shot_event.source_event_id, set()).add(
                    crossing.status
                )
                if crossing.is_primary:
                    primary_shots.add(shot_event.source_event_id)
                if crossing.time_to_net_s is not None:
                    timed_crossings.add(shot_event.source_event_id)
            if crossing.direction_y is not None:
                crossing_directions[crossing.direction_y] += 1
                outside_span += crossing.crossing_in_net_span is False

        for shot in result.shots:
            key = shot.shot_event.source_event_id
            found = statuses_by_shot.get(key, set())
            status = next(
                (
                    s
                    for s in ("crossed", "unknown_gap", "no_crossing_confirmed")
                    if s in found
                ),
                "not_applicable",
            )
            shot_statuses[status] += 1
            primary = key in primary_shots
            landing = shot.landing
            if landing.position is not None:
                landing_sources[landing.position.source_kind] += 1
            else:
                landing_sources["missing"] += 1
            landing_reason = (
                landing.missing_reason
                or shot.quality.get("landing_context_reason")
                or shot.quality.get("line_call_held_reason")
                or "boundary_ambiguous"
            )
            contact_reason = shot.quality["contact"]["fit_missing_reason"] or "hitter_side_unknown"
            zone = shot.quality["contact_zone"]
            if zone["zone"] is None:
                reasons["contact_zone"][zone["missing_reason"]] += 1
            if shot.contact_height_m is None:
                reasons["contact_height"][contact_reason] += 1
            if shot.analysis_contact_xyz is None:
                reasons["analysis_contact_position"][contact_reason] += 1
            if shot.incoming is None:
                reason = (
                    contact_reason
                    if shot.quality["incoming_speed_applicable"]
                    else "not_applicable"
                )
                reasons["incoming_speed"][reason] += 1
            if shot.outgoing is None:
                reasons["outgoing_speed"][contact_reason] += 1
            if shot.outgoing_heading_rad is None:
                reason = contact_reason
                if shot.outgoing is not None:
                    reason = (
                        "hitter_side_unknown"
                        if shot.shot_event.court_side == 0
                        else "no_horizontal_motion"
                    )
                reasons["outgoing_heading"][reason] += 1

            if status != "crossed":
                for field in (
                    "net_crossing",
                    "net_center_height",
                    "net_clearance_center",
                    "net_clearance_bottom",
                ):
                    reasons[field][status] += 1
            if not primary:
                reason = "no_opponent_directed_crossing" if status == "crossed" else status
                reasons["primary_net_crossing"][reason] += 1
                reasons["time_to_net"][reason] += 1
            elif key not in timed_crossings:
                reasons["time_to_net"][
                    contact_reason if shot.contact_position is None else "crossing_before_contact"
                ] += 1
            for field, value in (
                ("first_bounce", landing.position),
                ("landing_depth", landing.depth_m),
                ("landing_depth_bin", landing.depth_bin),
                ("landing_lane", landing.lane),
                ("landing_course", landing.course),
                ("line_margin", landing.line_margin_m),
                (
                    "landing_result",
                    None
                    if landing.result in ("uncertain", "not_applicable")
                    else landing.result,
                ),
            ):
                if value is None:
                    bin_field = {
                        "landing_depth_bin": "landing_depth",
                        "landing_lane": "landing_lane",
                        "landing_course": "landing_course",
                    }.get(field)
                    bin_reason = (
                        shot.quality.get("landing_bin_evidence", {})
                        .get(bin_field, {})
                        .get("held_reason")
                        if bin_field is not None
                        else None
                    )
                    reasons[field][bin_reason or landing_reason] += 1

    available = {}
    for field, missing in reasons.items():
        valid = count - missing.total()
        available[field] = {
            "available": valid,
            "shots": count,
            "rate": valid / count if count else None,
            "missing_reasons": dict(missing),
        }
    return {
        "clips": len(results),
        "shots": count,
        "availability": available,
        "shot_crossing_statuses": dict(shot_statuses),
        "arc_crossing_row_statuses": dict(arc_statuses),
        "crossing_directions": {
            str(key): value for key, value in crossing_directions.items()
        },
        "crossings_outside_net_span": outside_span,
        "landing_sources": dict(landing_sources),
    }


def audit_geometry(
    clips: Sequence[GeometryClip],
    results: Mapping[str, GeometryResult],
    *,
    manifest_sha256: str,
    ingest_run_id: int | None,
) -> dict[str, Any]:
    by_split = {
        split: [results[clip.clip_id] for clip in clips if clip.split == split]
        for split in SPLITS
    }
    height_ids = {
        height_id
        for split in ("train", "val")
        for result in by_split[split]
        for shot in result.shots
        for height_id in shot.quality["contact_height_bin_candidates"]
    }
    bins = {
        split: _bin_counts(by_split[split], height_ids) for split in ("train", "val")
    }
    profiles = {
        result.profile.profile_key: result.profile.to_record()
        for result in results.values()
    }
    scene_version = clips[0].scene_schema_version
    return {
        "scene_schema_version": scene_version,
        "manifest_sha256": manifest_sha256,
        "ingest_run_id": ingest_run_id,
        "definition_version": DEFINITION_VERSION,
        "bin_version": BIN_VERSION,
        "bin_settings": {
            "contact_height_width_m": HEIGHT_BIN_WIDTH_M,
            "landing_depth_edges_m": list(DEPTH_BIN_EDGES_M),
            "landing_depth_ids": list(DEPTH_BINS),
            "landing_lane_ids": list(LANES),
            "landing_lane_edges": [-1 / 3, 1 / 3],
            "landing_lane_edge_unit": "fraction_of_half_court_width",
        },
        "profile": next(iter(profiles.values())) if len(profiles) == 1 else None,
        "profiles": profiles,
        "overall": _availability(list(results.values())),
        "splits": {split: _availability(group) for split, group in by_split.items()},
        "train_val_bins": bins,
        "clips": {
            clip.clip_id: {
                "split": clip.split,
                "component_sha256": clip.component_sha256,
                "annotation_sha256": clip.annotation_sha256,
                "valid_ball_frames": int(clip.trajectory.valid.sum()),
                "profile_key": results[clip.clip_id].profile.profile_key,
                "excluded_contact_boundaries": sum(
                    e.excluded_reason is not None for e in clip.events
                ),
                "net_contact_subtypes": dict(
                    Counter(
                        e.subtype
                        for e in clip.events
                        if e.kind == "net" and e.subtype is not None
                    )
                ),
                **_availability([results[clip.clip_id]]),
            }
            for clip in clips
        },
    }
