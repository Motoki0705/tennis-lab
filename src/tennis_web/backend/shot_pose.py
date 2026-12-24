"""Present the saved analytics shot pose samples under the match API."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from src.tennis_scene.analytics.contact_form import (
    contact_form,
    hip_speed_missing_reason,
)
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.shot_pose import shot_pose_coverage, shot_pose_groups
from src.tennis_scene.analytics.shot_pose_contract import (
    FEATURE_WINDOW_S,
    MIN_DISTRIBUTION_POINTS,
    MIN_DISTRIBUTION_SHOTS,
    SHOT_POSE_FEATURES,
    SKELETON_WINDOW_S,
    TIMING_GATES_DEG,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_web.backend.player_names import display_name
from src.tennis_web.backend.schemas import (
    CourtEndSource,
    EstimationSource,
    ShotPoseContactWindow,
    ShotPoseCoverage,
    ShotPoseDefinition,
    ShotPoseDetail,
    ShotPoseFeatureValue,
    ShotPoseFrame,
    ShotPoseGroup,
    ShotPosePage,
    ShotPoseQuery,
    ShotPoseRow,
    ShotPoseSequence,
    ShotPoseTimingGates,
    ShotPoseUnavailableReason,
)
from src.tennis_web.backend.shots import ShotProjection

DEFINITION = ShotPoseDefinition(
    feature_window_sec=FEATURE_WINDOW_S,
    skeleton_window_sec=SKELETON_WINDOW_S,
    timing_gates_deg=ShotPoseTimingGates.model_validate(TIMING_GATES_DEG),
    min_distribution_shots=MIN_DISTRIBUTION_SHOTS,
    min_distribution_points=MIN_DISTRIBUTION_POINTS,
)
_FEATURE_FIELDS = {"trunk_lean_deg": "trunk_lean", "knee_flexion_deg": "knee_flexion"}


def shot_id(ball_event_id: int) -> str:
    return f"s-{ball_event_id}"


def _point_id(row: Row) -> str:
    return f"p-{row['point_id']}" if row["point_id"] is not None else f"held-clip-{row['clip_id']}"


def _feature(row: Row, name: str) -> ShotPoseFeatureValue:
    quality = row["quality_json"].get(name, {})
    return ShotPoseFeatureValue(
        value_deg=row[name],
        missing_reason=row[f"{_FEATURE_FIELDS[name]}_missing_reason"],
        window_coverage=quality.get("window_coverage"),
        timing_spread_deg=quality.get("timing_spread_deg"),
    )


CourtEnd = tuple[int | None, CourtEndSource | None, str | None]
CourtEnds = Callable[[Row], CourtEnd]


def court_ends(shots: ShotProjection, contacts: Mapping[int, Contact], events: Mapping[int, Row]) -> CourtEnds:
    """The court end of pair A the shot list uses to draw each sample's contact."""

    def end(row: Row) -> CourtEnd:
        if row["pose_missing_reason"] is not None:
            return None, None, row["pose_missing_reason"]
        contact = contacts.get(row["ball_event_id"])
        # A contact outside the canonical list is drawn at its own event, like the shot list.
        found: CourtEnd = (
            shots.contact_end(contact) if contact is not None else shots.event_end(events[row["ball_event_id"]])
        )
        return found

    return end


def _tenth_mm(*values: float) -> list[float]:
    """Far below the error of the measures, and free of the last bits that differ between CPUs."""
    return [round(value, 4) + 0.0 for value in values]  # adding zero turns -0.0 into 0.0


def _contact_form(row: Row, geometry: Row | None, fps: float, end: CourtEnd) -> dict[str, Any]:
    if row["pose_missing_reason"] is not None:
        return {"contact_form": None, "contact_form_missing_reason": row["pose_missing_reason"]}
    form, reason = contact_form(geometry, row["hip_window"], row["frame"], fps)
    a_end, _, end_reason = end
    if form is None or a_end is None:
        return {"contact_form": None, "contact_form_missing_reason": reason or end_reason}
    sign = -a_end

    def court(point: tuple[float, float, float]) -> list[float]:
        return _tenth_mm(sign * point[0], sign * point[1], point[2])

    [height, front, side] = _tenth_mm(form.height_m, form.front_m, form.side_m)
    speed = forward_speed = velocity = None
    speed_reason = hip_speed_missing_reason(row["stroke"])
    if speed_reason is None:
        velocity = _tenth_mm(sign * form.velocity[0], sign * form.velocity[1])
        [speed, forward_speed] = _tenth_mm(form.speed_mps, form.forward_speed_mps)
    return {
        "contact_form": {
            "offset_sec": round(form.offset_s, 5), "ball": court(form.ball), "hip": court(form.hip),
            "height_m": height, "front_m": front, "side_m": side,
            "velocity": velocity, "speed_mps": speed, "forward_speed_mps": forward_speed,
            "speed_missing_reason": speed_reason,
        },
        "contact_form_missing_reason": None,
    }


def project_row(
    row: Row, clip: Row, names: Mapping[str, str], end: CourtEnd, geometry: Row | None,
) -> ShotPoseRow:
    evidence = row["evidence_json"]
    outcome = evidence["outcome"]
    projected: ShotPoseRow = ShotPoseRow.model_validate({
        "shot_id": shot_id(row["ball_event_id"]),
        "point_id": _point_id(row),
        "clip_id": clip["clip_id"],
        "frame": row["frame"],
        "time_sec": row["frame"] / clip["fps"],
        "frame_uncertainty": row["frame_uncertainty"],
        "stroke": row["stroke"],
        "player_id": row["player_id"],
        "display_name": display_name(names, row["player_id"]),
        "side": row["side"],
        "hitter_slot": row["hitter_slot"],
        "pose_missing_reason": row["pose_missing_reason"],
        "outcome": {
            "group": row["outcome"],
            "basis": row["outcome_basis"],
            "miss_kind": row["miss_kind"],
            "held_reason": row["outcome_held_reason"],
            "routes": outcome["routes"],
            "sources": outcome["sources"],
            "outcome_gt_label_ids": outcome["outcome_gt_label_ids"],
        },
        **{_FEATURE_FIELDS[name]: _feature(row, name) for name in SHOT_POSE_FEATURES},
        **_contact_form(row, geometry, clip["fps"], end),
        "sequence_missing_reason": end[2] if end[0] is None else None,
        "input": evidence["input"],
        "input_sha256": row["input_sha256"],
        "evidence": {key: value for key, value in evidence.items() if key not in ("input", "outcome")},
    })
    return projected


def _group(group: Row) -> ShotPoseGroup:
    features = {}
    for name in SHOT_POSE_FEATURES:
        summary = dict(group["features"][name])
        example = summary.pop("example_ball_event_id")
        features[_FEATURE_FIELDS[name]] = {**summary, "example_shot_id": shot_id(example) if example else None}
    projected: ShotPoseGroup = ShotPoseGroup.model_validate({
        **{key: group[key] for key in ("player_id", "stroke", "outcome", "miss_kind", "shot_count", "point_count")},
        **features,
    })
    return projected


def _coverage(rows: list[Row]) -> ShotPoseCoverage:
    coverage = shot_pose_coverage(rows)
    features = coverage.pop("features")
    projected: ShotPoseCoverage = ShotPoseCoverage.model_validate({
        **coverage, **{_FEATURE_FIELDS[name]: features[name] for name in SHOT_POSE_FEATURES},
    })
    return projected


def unavailable_reason(mode: str, rows: list[Row]) -> ShotPoseUnavailableReason | None:
    """Why the match has no pose samples at all."""
    if mode != REVIEWED_SEQUENCE:
        return "reviewed_sequence_required"
    return None if rows else "shot_pose_requires_extraction"


def shot_pose_page(
    rows: list[Row], clips: Mapping[int, Row], mode: str, query: ShotPoseQuery, *,
    generation: str, source: EstimationSource, names: Mapping[str, str], ends: CourtEnds,
    geometries: Mapping[int, Row],
) -> ShotPosePage:
    filters = query.model_dump(include={"player_id", "stroke", "outcome"}, exclude_none=True)
    selected = [row for row in rows if all(row[key] == value for key, value in filters.items())]
    return ShotPosePage(
        source=source,
        generation=generation,
        unavailable_reason=unavailable_reason(mode, rows),
        definition=DEFINITION,
        rows=[
            project_row(row, clips[row["clip_id"]], names, ends(row), geometries.get(row["ball_event_id"]))
            for row in selected[query.offset : query.offset + query.limit]
        ],
        total=len(selected),
        offset=query.offset,
        limit=query.limit,
        coverage=_coverage(rows),
        groups=[_group(group) for group in shot_pose_groups(rows)],
    )


def _sequence(row: Row, clip: Row, end: CourtEnd) -> ShotPoseSequence | None:
    skeleton = row["skeleton_json"]
    a_end, end_source, _ = end
    if a_end is None or end_source is None:
        return None
    if skeleton is None:
        raise ValueError(f"Shot pose sample {row['id']} has no skeleton but no missing reason")
    sign, fps, frame = -a_end, clip["fps"], row["frame"]

    def court(point: list[float] | None) -> tuple[float, float, float] | None:
        return (sign * point[0], sign * point[1], point[2]) if point is not None else None

    start = skeleton["start_frame"]
    width = row["frame_uncertainty"]
    return ShotPoseSequence(
        fps=fps,
        contact_frame=frame,
        start_frame=start,
        contact_window=ShotPoseContactWindow(start=-width / fps, end=width / fps) if width is not None else None,
        frames=[
            ShotPoseFrame(t=(start + index - frame) / fps, joints=[court(joint) for joint in joints])
            for index, joints in enumerate(skeleton["frames"])
        ],
        ball=[court(point) for point in skeleton["ball"]],
        court_end_source=end_source,
    )


def shot_pose_detail(
    row: Row, clip: Row, *, generation: str, source: EstimationSource, names: Mapping[str, str], ends: CourtEnds,
    geometries: Mapping[int, Row],
) -> ShotPoseDetail:
    end = ends(row)
    return ShotPoseDetail(
        source=source, generation=generation,
        shot=project_row(row, clip, names, end, geometries.get(row["ball_event_id"])),
        sequence=_sequence(row, clip, end),
    )
