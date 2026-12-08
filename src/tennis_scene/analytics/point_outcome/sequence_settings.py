"""Versioned rules for annotated whole-match inference."""

from typing import Literal

SequenceRules = Literal["legacy", "bounded_single_point"]
SEQUENCE_RULES: tuple[SequenceRules, ...] = ("legacy", "bounded_single_point")
ONE_POINT_PER_CLIP_INFEASIBLE = "one_point_per_clip_infeasible"

CONTACT_TIME_GUARD_FRAMES = 1

# E002/E006: hide the central sample in seven-frame quadratic fits on the training split.
# Round the clip-bootstrap 95% upper bound of the p99 residual (0.11494 m) up.
FLIGHT_MEASUREMENT_ERROR_M = 0.12
# E002/E006: round up ½ρAv²(Cd + |Cl|)/m using 1.3 kg/m³, a 37 mm radius,
# 70 m/s, drag and lift coefficients 1.0 and 0.6, and a 30 g ball.
SOFT_TENNIS_RESIDUAL_ACCELERATION_MPS2 = 800.0
# E008: use the E002 train residual estimate as a distinct service-line clearance.
DETAILED_SERVICE_LINE_ERROR_M = 0.12
# E003/E009: round the training-split clip-bootstrap 95% upper bound of the p95
# absolute contact timing residual up to a whole frame.
CONTACT_SEARCH_RADIUS_FRAMES = 3
# E009: round the training-split clip-bootstrap 95% upper bound of the p99.9
# downward acceleration (53.90 m/s²) up. Fits span seven post-bounce frames.
MAX_VERTICAL_DECELERATION_MPS2 = 54.0


def bounded_contacts_enabled(sequence_rules: SequenceRules) -> bool:
    if sequence_rules not in SEQUENCE_RULES:
        raise ValueError("Choose explicit rules for whole-match inference")
    return sequence_rules == "bounded_single_point"


def sequence_rule_settings(sequence_rules: SequenceRules) -> dict[str, str | float]:
    if bounded_contacts_enabled(sequence_rules):
        return {
            "clip_policy": "one_point_per_clip",
            "point_evidence": "whole_clip.v1",
            "flight_measurement_error_m": FLIGHT_MEASUREMENT_ERROR_M,
            "flight_residual_acceleration_mps2": SOFT_TENNIS_RESIDUAL_ACCELERATION_MPS2,
            "detailed_service_line_error_m": DETAILED_SERVICE_LINE_ERROR_M,
            "contact_time_radius_frames": CONTACT_SEARCH_RADIUS_FRAMES,
            "post_bounce_max_vertical_deceleration_mps2": MAX_VERTICAL_DECELERATION_MPS2,
        }
    return {"clip_policy": "variable_points"}
