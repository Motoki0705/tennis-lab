"""Read best-estimate shot geometry without modifying the saved S4 observations."""

from __future__ import annotations

from dataclasses import asdict
from math import dist, hypot, sqrt
from typing import TypeAlias

from src.tennis_scene.analytics.geometry import (
    XYZ,
    analysis_xyz,
    diagonal_service_box,
    height_bin,
    landing_line_call,
    representative_landing_bins,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.shot_analysis import contact_zone
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput

GeometryInputs: TypeAlias = dict[str, tuple[EstimatedInput, ...]]
_FRAME_RULES = {
    "trajectory_time_unresolved": "use_annotated_frame",
    "trajectory_ground_contact_unresolved": "use_annotated_ground_contact",
    "trajectory_coverage_gap": "interpolate_3d",
    "tracking_gap": "use_observed_bounce",
    "ambiguous_event_order": "use_annotated_order",
}


def geometry_input(row: Row, field: str, reason: str, rule: str, value: object) -> EstimatedInput:
    return EstimatedInput("shot_geometry_features", row["id"], field, reason, rule, value)


def _between(left: list[float], right: list[float], frame: float) -> XYZ:
    weight = (frame - left[0]) / (right[0] - left[0])
    x, y, z = (left[i] + weight * (right[i] - left[i]) for i in (1, 2, 3))
    return x, y, z


def _interpolate(support: Row) -> XYZ | None:
    if "neighbors" not in support:
        return None
    left, right = support["neighbors"]
    return _between(left, right, support["frame"])


def _event_position(
    row: Row, field: str, reason: str, evidence: Row, support: Row,
    *, radius: float | None = None,
) -> tuple[EstimatedInput, ...]:
    """Choose position and time together. Coordinates are in the source court frame."""
    fit = evidence.get("fit")
    extra: tuple[EstimatedInput, ...] = ()
    if reason in ("trajectory_residual_too_large", "trajectory_flights_disagree") and fit:
        rule, time_s, xyz = "use_best_fit", fit["time_s"], fit["position_xyz_m"]
    elif reason == "trajectory_coverage_gap" and (refit := support.get("refit")):
        rule, time_s, xyz = "fit_across_gap", refit["frame"] / support["fps"], refit["xyz"]
    elif reason in _FRAME_RULES and support:
        rule = _FRAME_RULES[reason]
        xyz = None if rule == "interpolate_3d" else support.get("anchor")
        if xyz is None:
            xyz = _interpolate(support)
            if xyz is None:
                return ()
            if reason == "tracking_gap":
                rule = "interpolate_3d"
            elif rule != "interpolate_3d":
                extra = (geometry_input(row, f"{field}/position_xyz_m", reason, "interpolate_3d", list(xyz)),)
        time_s = support["frame"] / support["fps"]
    else:
        return ()
    value = {"time_s": time_s, "xyz_m": [xyz[0], xyz[1], radius if radius is not None else xyz[2]]}
    return (geometry_input(row, field, reason, rule, value), *extra)


def _contact(row: Row, support: Row, inputs: GeometryInputs) -> None:
    quality = row["quality_json"]
    evidence = quality.get("contact", {})
    reason = evidence.get("fit_missing_reason")
    if reason and (estimates := _event_position(row, "contact", reason, evidence, support)):
        position = estimates[0]
        xyz = position.value["xyz_m"]
        row.update(contact_time_s=position.value["time_s"], contact_x_m=xyz[0], contact_y_m=xyz[1],
                   contact_z_m=xyz[2])
        normalized = analysis_xyz(xyz, quality["hitter_court_side"])
        if normalized is not None:
            quality["contact_analysis_xyz_m"] = list(normalized)
        inputs["contact"] = estimates

    zone = quality.get("contact_zone")
    y = row.get("contact_y_m")
    if zone and zone["zone"] is None and y is not None and (
        zone["missing_reason"] == "contact_zone_boundary_spanned" or "contact" in inputs
    ):
        center = contact_zone(y, 0)
        inputs["zone"] = (*inputs.get("contact", ()), geometry_input(
            row, "contact_zone", zone["missing_reason"], "use_center_zone", center.zone,
        ))
        quality["contact_zone"] = asdict(center)

    contact = quality.get("contact_analysis_xyz_m")
    if contact is not None and quality.get("contact_x_side") == 0:
        side = 1 if contact[0] >= 0 else -1
        quality["contact_x_side"] = side
        inputs["contact_x_side"] = (*inputs.get("contact", ()), geometry_input(
            row, "contact_x_side", "contact_x_side_unresolved", "use_center_side", side,
        ))

    _measurements(row, support, inputs)


def _outgoing_speed(row: Row, support: Row) -> tuple[str, float] | None:
    """Prefer the flight after the hit. The bracketing samples also contain the incoming ball."""
    contact = row["quality_json"].get("contact", {})
    velocity = (contact.get("fit") or {}).get("after", {}).get("velocity_xyz_mps")
    if contact.get("fit_missing_reason") == "trajectory_coverage_gap":
        velocity = support.get("refit", {}).get("outgoing_velocity_mps")
    if velocity is not None:
        return "outgoing_flight_speed", hypot(*velocity)
    if "neighbors" not in support:
        return None
    left, right = support["neighbors"]
    return "difference_3d", dist(left[1:], right[1:]) * support["fps"] / (right[0] - left[0])


def _measurements(row: Row, support: Row, inputs: GeometryInputs) -> None:
    if row.get("outgoing_speed_mps") is None and (estimate := _outgoing_speed(row, support)) is not None:
        rule, speed = estimate
        row["outgoing_speed_mps"] = speed
        inputs["outgoing_speed_mps"] = (geometry_input(
            row, "outgoing_speed_mps", "outgoing_speed_missing", rule, speed,
        ),)
    interpolated = _interpolate(support)
    if interpolated is not None and row.get("contact_height_m") is None:
        row["contact_height_m"] = interpolated[2]
        inputs["contact_height_m"] = (geometry_input(
            row, "contact_height_m", "contact_height_missing", "interpolate_3d", interpolated[2],
        ),)
    if "contact_height" not in row["bins_json"]:
        if row["quality_json"].get("contact_height_bin_ambiguous"):
            reason, rule, z = "contact_height_boundary_spanned", "use_center_bin", row.get("contact_height_m")
        else:
            reason, rule = "contact_height_bin_unassigned", "interpolate_3d"
            z = interpolated[2] if interpolated is not None else None
        if z is not None and (bin_id := height_bin(z)) is not None:
            row["bins_json"]["contact_height"] = bin_id
            inputs["contact_height"] = (*inputs.get("contact_height_m", ()), geometry_input(
                row, "bins_json/contact_height", reason, rule, bin_id,
            ))


def _extrapolate(row: Row, support: Row, radius: float) -> EstimatedInput | None:
    """Project the last measured velocity to the descending ball-centre ground crossing."""
    if "tail" not in support:
        return None
    left, right = support["tail"]
    duration = (right[0] - left[0]) / support["fps"]
    vx, vy, vz = ((right[i] - left[i]) / duration for i in (1, 2, 3))
    gravity = 9.81
    vz -= gravity * duration / 2
    discriminant = vz**2 + 2 * gravity * (right[3] - radius)
    if discriminant < 0:
        return None
    dt = (vz + sqrt(discriminant)) / gravity
    if dt < 0:
        return None
    return geometry_input(row, "first_bounce", "point_truncated", "extrapolate_last_flight", {
        "time_s": right[0] / support["fps"] + dt,
        "xyz_m": [right[1] + vx * dt, right[2] + vy * dt, radius],
    })


def _recover_landing(row: Row, profile: CourtNetProfile, support: Row, inputs: GeometryInputs) -> None:
    quality = row["quality_json"]
    reason = row["landing_missing_reason"]
    gap: tuple[EstimatedInput, ...] = ()
    if reason == "tracking_gap" and "flight_gaps" in support:
        # Store the first and last interpolated samples of each linear run.
        segments = [
            [[frame, *_between(left, right, frame)] for frame in sorted({left[0] + 1, right[0] - 1})]
            for left, right in support["flight_gaps"]
        ]
        gap = (geometry_input(row, "flight_gaps", reason, "interpolate_3d", segments),)
    if reason == "tracking_gap" and support.get("after_gap") is not None:
        reason = support["after_gap"]
        gap = (*gap, geometry_input(row, "flight_end", "tracking_gap", "follow_annotated_flight", reason))
        if reason in ("net_stopped", "intercepted_before_bounce", "service_let", "let_after_bounce", "bounce_outside_point"):
            inputs["landing"] = gap
            row["landing_missing_reason"] = reason
            return
    radius = profile.ball_radius_m
    if reason == "point_truncated":
        position = _extrapolate(row, support, radius)
        if position is None:
            return
        estimates: tuple[EstimatedInput, ...] = (position,)
    else:
        estimates = _event_position(
            row, "first_bounce", reason, quality.get("first_bounce_evidence", {}),
            support.get("bounce", {}), radius=radius,
        )
        if not estimates:
            return
        position = estimates[0]
    x, y, z = position.value["xyz_m"]
    normalized = analysis_xyz((x, y, z), quality["hitter_court_side"])
    if normalized is None:
        return
    inputs["landing"] = (*gap, *estimates)
    if normalized[1] <= 0:
        row["landing_missing_reason"] = "self_court_bounce"
        return
    quality["landing_analysis_xyz_m"] = list(normalized)
    if "bounce" in support:
        row["first_bounce_frame"] = support["bounce"]["frame"]
    row.update(first_bounce_x_m=x, first_bounce_y_m=y, first_bounce_z_m=z,
               first_bounce_time_s=position.value["time_s"], landing_source_kind="estimated",
               landing_depth_m=profile.half_length - normalized[1], landing_missing_reason=None)


def _landing(row: Row, profile: CourtNetProfile, inputs: GeometryInputs) -> None:
    quality = row["quality_json"]
    landing = quality.get("landing_analysis_xyz_m")
    if landing is None or quality.get("match_format") not in ("singles", "doubles"):
        return
    x, y, _ = landing
    width = profile.singles_width_m if quality["match_format"] == "singles" else profile.doubles_width_m
    side = quality.get("contact_x_side")
    recovered = inputs.get("landing", ())
    bins = representative_landing_bins(
        x, profile.half_length - y, half_width=width / 2, contact_x=None, radius=profile.ball_radius_m,
    )
    if side:
        bins["landing_course"] = "crosscourt" if side != (1 if x >= 0 else -1) else "down_the_line"
    for axis, value in bins.items():
        if axis in row["bins_json"]:
            continue
        reason = quality.get("landing_bin_evidence", {}).get(axis, {}).get("held_reason")
        sources = recovered
        if axis == "landing_course":
            if not recovered and reason not in ("contact_x_side_unresolved", "landing_x_side_unresolved"):
                continue
            sources = (*sources, *inputs.get("contact_x_side", ()))
            if reason == "landing_x_side_unresolved":
                sources = (*sources, geometry_input(
                    row, "landing_x_side", reason, "use_center_side", 1 if x >= 0 else -1,
                ))
        elif not recovered and reason != "boundary_spanned":
            continue
        if recovered:
            reason = recovered[-1].reason
        inputs[axis] = (*sources, geometry_input(row, f"bins_json/{axis}", reason, "use_center_bin", value))
        row["bins_json"][axis] = value
        if axis in ("landing_lane", "landing_course"):
            row[axis] = value

    region = quality.get("landing_region")
    if region not in ("service_box", "opponent_half") or (not recovered and row["landing_result"] != "uncertain"):
        return
    left, right, far = -width / 2, width / 2, profile.half_length
    line_inputs = recovered
    if region == "service_box":
        if not side:
            return
        left, right = diagonal_service_box(profile, side)
        far = profile.service_line_m
        line_inputs = (*line_inputs, *inputs.get("contact_x_side", ()))
    margin, call = landing_line_call(x, y, left, right, far, profile.ball_radius_m)
    line_reason = recovered[-1].reason if recovered else "geometry_line_call_uncertain"
    inputs["line"] = (*line_inputs, geometry_input(row, "geometry_line_call", line_reason, "call_at_center", call))
    row.update(landing_result=call, line_margin_m=margin)


def _inactive_landing(
    row: Row, support: Row, outside_play: tuple[EstimatedInput, ...],
) -> EstimatedInput | None:
    """Check the original annotation frame even if the fit had no usable position."""
    frame = row.get("first_bounce_frame")
    if frame is None:
        frame = row["quality_json"].get("first_bounce_evidence", {}).get("original_frame")
    if frame is None:
        frame = support.get("bounce", {}).get("frame")
    if frame is None and row.get("first_bounce_time_s") is not None and "fps" in support:
        frame = row["first_bounce_time_s"] * support["fps"]
    if frame is None:
        return None
    return next((item for item in outside_play if item.value[0] <= frame < item.value[1]), None)


def _exclude_landing(row: Row, inputs: GeometryInputs, interval: EstimatedInput) -> None:
    row.update(landing_source_kind=None, landing_missing_reason="no_active_ball", landing_result="not_applicable",
               first_bounce_frame=None, first_bounce_time_s=None, first_bounce_x_m=None, first_bounce_y_m=None,
               first_bounce_z_m=None, landing_depth_m=None, landing_lane=None, landing_course=None, line_margin_m=None)
    row["quality_json"].pop("landing_analysis_xyz_m", None)
    row["bins_json"] = {axis: value for axis, value in row["bins_json"].items() if not axis.startswith("landing_")}
    inputs["landing"] = (interval,)


def estimate_geometry(
    original: Row, profile: CourtNetProfile | None, *, outside_play: tuple[EstimatedInput, ...] = (),
    practical: bool = False,
) -> tuple[Row, GeometryInputs]:
    """Bind a private copy and index substituted inputs by the fields that depend on them."""
    row = {**original, "quality_json": original["quality_json"].copy(), "bins_json": original["bins_json"].copy()}
    inputs: GeometryInputs = {}
    support = row["quality_json"].get("estimation_support", {})
    if not practical:
        _contact(row, support.get("contact", {}), inputs)
    if outside_play and (interval := _inactive_landing(row, support, outside_play)):
        _exclude_landing(row, inputs, interval)
        return row, inputs
    if practical:
        return row, inputs
    # A stored nominal S4 call already includes the match-specific court
    # dimensions, service region and ball radius used for that observation.
    nominal = row["quality_json"].get("line_call_nominal")
    if row["landing_source_kind"] == "observed" and row["landing_result"] == "uncertain" and nominal in (
        "in", "out_wide", "out_long", "out_both",
    ):
        row["landing_result"] = nominal
        inputs["line"] = (geometry_input(row, "geometry_line_call", "geometry_line_call_uncertain",
                                         "call_at_center", nominal),)
    if profile is not None:
        if row["landing_source_kind"] is None:
            _recover_landing(row, profile, support, inputs)
            if outside_play and (interval := _inactive_landing(row, support, outside_play)):
                _exclude_landing(row, inputs, interval)
                return row, inputs
        if row["landing_source_kind"] == "observed" or (
            row["landing_source_kind"] == "estimated" and "landing" in inputs
        ):
            _landing(row, profile, inputs)
    if row.get("landing_missing_reason") == "net_stopped":
        inputs["landing"] = (*inputs.get("landing", ()), geometry_input(
            row, "landing_applicable", "net_stopped", "exclude_no_landing", False,
        ))
    return row, inputs
