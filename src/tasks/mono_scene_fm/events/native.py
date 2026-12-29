"""The adopted 3D of a clip at every frame of cam0, and what it says about the contacts.

What is measured here decides which contacts an AI looks at again. It never becomes the
time of a contact or its hitter where the videos were looked at.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.hitter import HitterScene, ShotHitter, estimate_hitter
from src.tennis_scene.ball_events.observations import PlayerEvidence
from src.utils.physics.ball.localization import fit_ball_event

from .sources import FPS, ClipRecord, Contact

Vector: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]
BALL_RADIUS = 0.033  # of a soft tennis ball, and within a millimetre of a hard one
SEARCH = 4.0  # frames around a recorded contact
DRAG = 0.012  # per metre, only to extend a flight over a tenth of a second
KINK_MPS = 5.0
KINK_REACH = 6  # frames on each side
KINK_RMS = 0.08
APART = 8


@dataclass(frozen=True)
class Kink:
    frame: int
    change: float  # of the velocity, m/s


class Native:
    def __init__(self, teacher: Path, match: str, clip: str):
        native = teacher / "native" / match
        with np.load(native / "support" / f"{clip}.npz") as z:
            self.ball: Vector = z["xyz"].astype(np.float64)
            self.direct: Mask = z["direct"]
            self.estimated: Mask = z["estimated"]
            self.observed: Mask = z["observed"]
        with np.load(native / "placed" / f"{clip}.npz") as z:
            self.position, self.position_valid = z["position"], z["position_valid"]
            self.joints, self.joint_valid = z["joints"], z["joint_valid"]

    @cached_property
    def players(self) -> HitterScene:
        return HitterScene(
            self.ball.astype(np.float32),
            self.direct,
            PlayerEvidence.from_pose(
                self.position,
                self.position_valid,
                self.joints,
                self.joint_valid,
                np.arange(len(self.position), dtype=np.int32),
            ),
            FPS,
        )

    def hitter(self, contact: Contact) -> ShotHitter:
        """The rule on distances, on the side that the contact names."""
        half = 4 if contact.half_width is None else min(4, int(contact.half_width))
        side = 0 if contact.side is None else -1 if contact.side == "near" else 1
        return estimate_hitter(
            self.players, frame=contact.frame, frame_uncertainty=half, court_side=side
        )


def shifts(record: ClipRecord, native: Native) -> dict[str, float | None]:
    """Where two flights of the direct 3D ball meet, in frames after each contact.

    None: the ball is not seen well enough on both sides, or no meeting explains it.
    """
    result: dict[str, float | None] = {}
    contacts = record.inside()
    for first, last in record.play:
        own = [c for c in contacts if first <= c.frame <= last]
        for i, contact in enumerate(own):
            after = own[i + 1].frame - 1 if i + 1 < len(own) else record.frames - 1
            fit = fit_ball_event(
                native.ball,
                native.direct,
                fps=FPS,
                center_frame=contact.frame,
                frame_uncertainty=max(SEARCH, contact.half_width or SEARCH),
                first_frame=own[i - 1].frame + 1 if i else first,
                last_frame=after,
                drag_per_m=DRAG,
                bounce_height_m=BALL_RADIUS if contact.kind == "bounce" else None,
            ).estimate
            result[contact.id] = (
                None if fit is None else fit.fractional_frame - contact.frame
            )
    return result


def _flight(ball: Vector, frames: NDArray[np.int64], at: int) -> tuple[Vector, float]:
    """The velocity at ``at`` of a free fall through these frames, and its residual."""
    t = (frames - at) / FPS
    fall = 0.5 * np.outer(t**2, (0, 0, -9.81))
    design = np.c_[np.ones_like(t), t]
    state = np.linalg.lstsq(design, ball[frames] - fall, rcond=None)[0]
    error = design @ state + fall - ball[frames]
    return state[1], float(np.sqrt((error**2).sum(1).mean()))


def kinks(native: Native, first: int, last: int) -> list[Kink]:
    """Where the velocity of the direct ball jumps, the largest of each neighbourhood."""
    change: Vector = np.zeros(last - first + 1)
    for frame in range(first + 3, last - 2):
        sides = []
        for a, b in (
            (max(first, frame - KINK_REACH), frame),
            (frame, min(last, frame + KINK_REACH)),
        ):
            seen = a + np.flatnonzero(native.direct[a : b + 1])
            if len(seen) >= 4:
                sides.append(_flight(native.ball, seen, frame))
        if len(sides) == 2 and max(rms for _, rms in sides) < KINK_RMS:
            change[frame - first] = np.linalg.norm(sides[1][0] - sides[0][0])
    left = np.flatnonzero(change > KINK_MPS)
    found = []
    while len(left):
        peak = int(left[np.argmax(change[left])])
        found.append(Kink(peak + first, float(change[peak])))
        left = left[np.abs(left - peak) > APART]
    return sorted(found, key=lambda k: k.frame)


def unmatched(record: ClipRecord, native: Native, margin: int = 5) -> list[Kink]:
    """Kinks in play that no recorded contact explains."""
    frames: Sequence[int] = [c.frame for c in record.inside()]
    return [
        kink
        for first, last in record.play
        for kink in kinks(native, first, last)
        if all(abs(kink.frame - f) > margin for f in frames)
    ]
