"""Where and how fast the hitter met the ball (``contact_form.v1``).

The measures join two saved results: the ball at the fitted contact time of
the shot geometry, and the hitter's triangulated hips in the shot pose
skeleton window. They are read together or not at all. A shot without an
accepted contact fit has no substitute at the annotated frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, hypot
from typing import Any, Final, Literal

import numpy as np

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.statistics_attribution import Row

CONTACT_FORM_VERSION: Final[Literal["contact_form.v1"]] = "contact_form.v1"
HIP_WINDOW_S: Final = (-0.10, 0.10)
MIN_HIP_COVERAGE: Final = 0.80
_HIP_DEGREE = 2


@dataclass(frozen=True)
class ContactForm:
    """Positions in SceneResult court coordinates; measures are the same from either end."""

    offset_s: float  # fitted contact time minus the annotated frame's time
    ball: tuple[float, float, float]
    hip: tuple[float, float, float]
    velocity: tuple[float, float]  # horizontal velocity of the hip midpoint
    front_m: float  # ball ahead of the hips, towards the net
    side_m: float  # ball beside the hips, along the net
    speed_mps: float
    forward_speed_mps: float  # towards the net

    @property
    def height_m(self) -> float:
        return self.ball[2]


def accepted_contact(geometry: Row) -> tuple[float, tuple[float, float, float]] | str:
    contact = geometry["quality_json"]["contact"]
    if "fit_missing_reason" not in contact:
        return "contact_fit_not_generated"
    if contact["fit_missing_reason"] is not None:
        return str(contact["fit_missing_reason"])
    x, y, z = contact["position_xyz_m"]
    if z < 0:
        return "contact_below_ground"
    return float(contact["time_s"]), (float(x), float(y), float(z))


def hip_speed_missing_reason(stroke: str | None) -> str | None:
    """Independent camera pairs do not agree on how fast a server's hips move."""
    return "hip_speed_unreliable_for_serves" if stroke in SERVE_SUBTYPES else None


def contact_form(
    geometry: Row | None, hips: dict[str, Any], frame: int, fps: float
) -> tuple[ContactForm | None, str | None]:
    """Measure one contact, or name why it has no measures.

    ``hips`` holds the skeleton window's ``start_frame`` and its left and right
    hip positions in alternating order, with null where a joint is unsupported.
    """
    if geometry is None:
        return None, "shot_geometry_missing"
    accepted = accepted_contact(geometry)
    if isinstance(accepted, str):
        return None, accepted
    contact_s, ball = accepted
    contact_frame = contact_s * fps
    low, high = (ceil(contact_frame + HIP_WINDOW_S[0] * fps), floor(contact_frame + HIP_WINDOW_S[1] * fps))
    samples = []
    for wanted in range(low, high + 1):
        index = 2 * (wanted - hips["start_frame"])
        pair = hips["positions"][index : index + 2] if index >= 0 else []
        if len(pair) == 2 and None not in pair:
            left, right = pair
            samples.append((wanted / fps - contact_s, *((a + b) / 2 for a, b in zip(left, right, strict=True))))
    if len(samples) < MIN_HIP_COVERAGE * (high - low + 1):
        return None, "hip_window_incomplete"
    values = np.array(samples)
    # In window half-widths the powers of time have a similar size.
    design = np.vander(values[:, 0] / HIP_WINDOW_S[1], _HIP_DEGREE + 1, increasing=True)
    position, slope, _ = np.linalg.lstsq(design, values[:, 1:], rcond=None)[0].tolist()
    velocity = [axis / HIP_WINDOW_S[1] for axis in slope]
    towards_net = 1.0 if position[1] < 0 else -1.0
    return ContactForm(
        offset_s=contact_s - frame / fps,
        ball=ball,
        hip=(position[0], position[1], position[2]),
        velocity=(velocity[0], velocity[1]),
        front_m=(ball[1] - position[1]) * towards_net,
        side_m=abs(ball[0] - position[0]),
        speed_mps=hypot(velocity[0], velocity[1]),
        forward_speed_mps=velocity[1] * towards_net,
    ), None
