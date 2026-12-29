"""What the adopted 3D of a training clip says about its contacts and flights.

Every contact and every flight counts once: the 30 Hz frames are those of cam0. The ball
is taken only where it was triangulated from its own frame (``direct``), which knows no
physics. Left out are flights whose 2D points were drawn from a curve, and frames at which
the 3D ball is wrong. What the losses compute is computed in the same way here.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ..features.inputs import Arrays, Row
from ..models.feedback import LimbFK
from ..models.state import Scene
from ..selfcorrect.config import EventSettings
from ..selfcorrect.contacts import Known, Targets, as_seen, inside, of_view
from ..selfcorrect.geometry import joints
from ..selfcorrect.network import present
from ..selfcorrect.objective import WRISTS
from ..selfcorrect.physics import GRAVITY, at_contacts
from ..training.data import Example
from .native import Native
from .sources import FPS

Vector: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]
CPU = torch.device("cpu")
COCO_WRISTS = (9, 10)
MODELS = {"gravity": 6, "drag": 7, "spin": 10}  # and their parameters
OUTLIER = 0.02  # metres, from where on a point counts less in the fit of a flight


@dataclass(frozen=True)
class Clip:
    name: str
    row: Row  # of the event table
    known: Known
    example: Example  # its ball counts only where it was measured
    seconds: Vector
    ball: Vector
    counted: Mask  # where the losses have a target
    moving: Mask  # and where that for the velocity has one
    direct: Mask  # and it was measured
    joints: Vector  # F,P,22,3 of the body model
    who: list[int]

    def targets(self, cfg: EventSettings) -> Targets:
        return of_view(self.known, self.example, self.who, cfg, None, CPU)

    @property
    def flight(self) -> NDArray[np.int64]:
        return inside(self.seconds, self.known.flights)

    @property
    def near(self) -> Vector:
        """Seconds to the nearest contact."""
        at = np.array([c.seconds for c in self.known.contacts])
        if not len(at):
            return np.full(len(self.seconds), np.inf)
        found: Vector = np.abs(self.seconds[:, None] - at).min(1)
        return found


def usable(row: Row, name: str, frames: Vector, copied: Row) -> Mask:
    """Frames of cam0 at which the 3D ball is a measurement."""
    if name in copied["clips"]:
        return np.zeros(len(frames), bool)
    drawn = {f["first"] for f in copied["flights"] if f["clip"] == name}
    return outside(
        [(d["first"], d["last"]) for d in row["disorder"]]
        + [(a, b) for a, b in row["flights"] if a in drawn],
        frames,
    )


def outside(stretches: Sequence[tuple[float, float]], frames: Vector) -> Mask:
    use: Mask = np.ones(len(frames), bool)
    for first, last in stretches:
        use &= (frames < first) | (frames > last)
    return use


def read(teacher: Path, name: str, row: Row, copied: Row, fk: LimbFK) -> Clip:
    with np.load(teacher / "teacher" / f"{name}-cam0.npz") as z:
        t = {key: z[key] for key in z}
    truth = Scene.from_arrays(t)
    with torch.no_grad():
        body = joints(fk, Scene(*(x[None].float() for x in truth)))[0]
    return of_arrays(name, row, t, copied, body.double().numpy())


def of_arrays(name: str, row: Row, t: Arrays, copied: Row, body: Vector) -> Clip:
    """``t`` is the teacher as cam0 sees it, ``body`` [F,4,22,3] its joints."""
    frames = t["cam0_frame"].astype(np.float64)
    counted = t["ball_weight"] > 0
    direct = counted & t["ball_direct"]
    moving = direct & outside(
        [(d["first"], d["last"]) for d in row["disorder"]], frames
    )
    direct = direct & usable(row, name, frames, copied)
    slots = tuple(bool(v) for v in t["player_slots"])
    who = present((slots[0], slots[1], slots[2], slots[3]))
    measured = t | dict(ball_weight=np.where(direct, t["ball_weight"], 0))
    return Clip(
        name,
        row,
        as_seen(
            row,
            half_turn=False,
            flipped=False,
            players_per_side=row["players_per_side"],
        ),
        Example(dict(clip=name, camera="cam0"), {}, measured, torch.empty(0)),
        frames / FPS,
        t["ball_3d"].astype(np.float64),
        counted,
        moving,
        direct,
        body[:, who],
        who,
    )


# Contacts


def places(clip: Clip, cfg: EventSettings) -> tuple[Vector, Vector, Mask]:
    """The ball and its velocity at each contact [E,2,3], from the flight on each side."""
    targets = clip.targets(cfg)
    at = at_contacts(torch.from_numpy(clip.ball).float(), targets, cfg.drag)
    return (
        at.place.double().numpy(),
        at.velocity.double().numpy(),
        targets.sides.numpy(),
    )


def _length(x: Vector) -> Vector:
    found: Vector = np.linalg.norm(x, axis=-1)
    return found


def contact_rows(clip: Clip, cfg: EventSettings) -> list[Row]:
    """One row for each contact. NaN is what there is no flight or no body for."""
    place, velocity, sides = places(clip, cfg)
    place, velocity = (np.where(sides[..., None], x, np.nan) for x in (place, velocity))
    events = {e["id"]: e for e in clip.row["events"]}
    rows = []
    for e, contact in enumerate(clip.known.contacts):
        event = events[contact.name]
        row: Row = dict(
            clip=clip.name,
            match=clip.row["match"],
            players_per_side=clip.row["players_per_side"],
            id=contact.name,
            kind=event["kind"],
            frame=event["frame"],
            sigma_frames=event["frame_sigma"],
            recorded_as=event["recorded_as"],
            before=bool(sides[e, 0]),
            after=bool(sides[e, 1]),
            gap_m=float(_length(place[e, 0] - place[e, 1])),
            height_m=float(place[e, :, 2].mean()),
        )
        for side, name in enumerate(("before", "after")):
            for axis, value in zip("xyz", velocity[e, side], strict=True):
                row[f"v{axis}_{name}"] = float(value)
        if event["kind"] == "shot":
            row |= {
                k: event[k] for k in ("side", "stroke", "hand", "hitter_source")
            } | _reach(clip, contact.seconds, contact.who, place[e], event["hand"])
        rows.append(row)
    return rows


def _between(clip: Clip, seconds: float, values: Vector, valid: Mask) -> Vector | None:
    """At a time between two frames that both have a value."""
    after = int(np.searchsorted(clip.seconds, seconds))
    if not 0 < after < len(clip.seconds) or not valid[after - 1 : after + 1].all():
        return None
    first, last = clip.seconds[after - 1 : after + 1]
    share = (seconds - first) / (last - first)
    found: Vector = (1 - share) * values[after - 1] + share * values[after]
    return found


def _reach(
    clip: Clip, seconds: float, who: tuple[int, ...], place: Vector, hand: str
) -> Row:
    """From the ball to the hands and the body of the hitter, and to the others."""
    if len(who) != 1 or np.isnan(place).all():
        return {}
    ball = np.nanmean(place, axis=0)
    t = clip.example.teacher
    posed = t["player_weight"][:, clip.who] > 0
    row: Row = {}
    used = dict(left=0, right=1)[hand]
    nearest = []
    for p, slot in enumerate(clip.who):
        body = _between(clip, seconds, clip.joints[:, p], posed[:, p])
        if body is None:
            continue
        hands = _length(body[list(WRISTS)] - ball)
        if slot != who[0]:
            nearest.append(float(hands.min()))
            continue
        row |= dict(wrist_left_m=float(hands[0]), wrist_right_m=float(hands[1]))
        row["pelvis_m"] = float(_length(body[0] - ball))
        row["shoulder_m"] = float(_length(body[[16, 17]] - ball).min())
        row["stature_m"] = float(t["scale"][slot])
        row["reach_m"] = float(hands[used])
        row["other_hand_m"] = float(hands[1 - used])
        joint = COCO_WRISTS[used]
        wrist = _between(
            clip,
            seconds,
            t["player_kp_3d"][:, slot, joint].astype(float),
            t["player_kp_3d_vis"][:, slot, joint],
        )
        if wrist is not None:
            row["reach_triangulated_m"] = float(_length(wrist - ball))
        row |= _around(clip, seconds, p, slot, used)
    if nearest:
        row["others_m"] = min(nearest)
    return row


def _around(clip: Clip, seconds: float, p: int, slot: int, used: int) -> Row:
    """The hand with the racket: its speed, and the measured ball beside it from five
    frames before the contact to five after it."""
    wrist = clip.joints[:, p, WRISTS[used]]
    posed = clip.example.teacher["player_weight"][:, slot] > 0
    after = int(np.searchsorted(clip.seconds, seconds))
    first, last = after - 2, after + 1
    row: Row = {}
    if first >= 0 and last < len(posed) and posed[first : last + 1].all():
        apart = clip.seconds[last] - clip.seconds[first]
        row["wrist_mps"] = float(_length(wrist[last] - wrist[first]) / apart)
    both = posed & clip.direct
    for step in (*range(-5, 0), *range(1, 6)):  # 0 is the contact, see ``reach_m``
        at = after + step - (step > 0)
        if 0 <= at < len(both) and both[at]:
            row[f"reach_{step:+d}_m"] = float(_length(wrist[at] - clip.ball[at]))
    return row


# Flights


def bending(t: Vector, x: Vector, stride: int, drag: float) -> tuple[Vector, Vector]:
    """What gravity and drag leave of the curve through every three frames, in metres as
    in the loss and in m/s². The frames need not be equally far apart."""
    w = stride
    h0, h1 = (t[w:-w] - t[: -2 * w])[:, None], (t[2 * w :] - t[w:-w])[:, None]
    back, ahead = x[w:-w] - x[: -2 * w], x[2 * w :] - x[w:-w]
    speed = (h0**2 * ahead + h1**2 * back) / (h0 * h1 * (h0 + h1))
    curve = 2 * (h0 * ahead - h1 * back) / (h0 + h1)
    fall = -drag * _length(speed)[:, None] * speed
    fall[:, 2] -= GRAVITY
    left: Vector = curve - h0 * h1 * fall
    return left, left / (h0 * h1)


def differences(clip: Clip, stride: int, drag: float) -> dict[str, Vector]:
    """The residual of the loss at every middle of three frames of one flight.

    ``near`` is the time from a contact to the closest of the three. ``measured`` tells
    the three that are measurements from those that only count for the losses.
    """
    w = stride
    residual, acceleration = bending(clip.seconds, clip.ball, stride, drag)

    def three(values: NDArray[np.generic]) -> NDArray[np.generic]:
        return np.stack((values[: -2 * w], values[w:-w], values[2 * w :]))

    flight = three(np.where(clip.counted, clip.flight, -1))
    use = (flight == flight[1]).all(0) & (flight[1] >= 0)
    return dict(
        residual=residual[use],
        acceleration=acceleration[use],
        near=three(clip.near).min(0)[use],
        flight=flight[1][use],
        measured=three(clip.direct).all(0)[use],
    )


def fly(start: Vector, drag: Vector, spin: Vector, frames: int) -> Vector:
    """Positions [frames,N,3] of N balls. ``spin`` [N,3] turns the velocity sideways."""

    def acceleration(v: Vector) -> Vector:
        a: Vector = np.cross(spin, v) - (drag * _length(v))[:, None] * v
        a[:, 2] -= GRAVITY
        return a

    x, v, h = start[:, :3], start[:, 3:], 1 / FPS
    found = [x]
    for _ in range(frames - 1):
        a = acceleration(v)
        b = acceleration(v + h / 2 * a)
        c = acceleration(v + h / 2 * b)
        d = acceleration(v + h * c)
        x = x + h * v + h**2 / 6 * (a + b + c)
        v = v + h / 6 * (a + 2 * b + 2 * c + d)
        found.append(x)
    return np.stack(found)


SCALE = np.array([1, 1, 1, 10, 10, 10, 0.01, 0.1, 0.1, 0.1])


def fit_flight(ball: Vector, seen: Mask, model: str) -> tuple[Vector, Vector] | None:
    """The parameters in SI units, and the residual [F,3], NaN where nothing is seen.

    The start and its velocity, the drag per metre, and the spin times its strength: only
    this product shows in a path, and only what is across the velocity.
    """
    count, at = MODELS[model], np.flatnonzero(seen)

    def path(params: Vector) -> Vector:
        full = np.zeros((len(params), 10))
        full[:, :count] = params
        full *= SCALE
        return fly(full[:, :6], full[:, 6], full[:, 7:], len(ball))[at]

    def error(params: Vector) -> Vector:
        found: Vector = (path(params[None])[:, 0] - ball[at]).ravel()
        return found

    def slope(params: Vector) -> Vector:
        step = 1e-5
        moved = path(np.vstack((params, params + step * np.eye(count))))
        found: Vector = (moved[:, 1:] - moved[:, :1]).transpose(0, 2, 1) / step
        return found.reshape(-1, count)

    seconds = (at[-1] - at[0]) / FPS
    first = np.zeros(count)
    velocity = (ball[at[-1]] - ball[at[0]]) / seconds
    velocity[2] += GRAVITY * seconds / 2
    first[:6] = np.r_[ball[at[0]], velocity] / SCALE[:6]
    fit = least_squares(
        error, first, jac=slope, loss="soft_l1", f_scale=OUTLIER, max_nfev=60
    )
    if not fit.success:
        return None
    residual = np.full_like(ball, np.nan)
    residual[at] = ball[at] - path(fit.x[None])[:, 0]
    return fit.x * SCALE[:count], residual


def _flown(params: Vector, residual: Vector) -> Row:
    """The speed at both ends, and what drag alone leaves along the path over the ground,
    across it, and in height."""
    path = fly(params[None, :6], params[6:], np.zeros((1, 3)), len(residual))[:, 0]
    speed = np.gradient(path, axis=0) * FPS
    level = _length(speed[:, :2])
    along = speed[:, :2] / level[:, None]
    parts = dict(
        along=(residual[:, :2] * along).sum(1),
        across=residual[:, 0] * along[:, 1] - residual[:, 1] * along[:, 0],
        height=residual[:, 2],
    )
    seconds = (len(residual) - 1) / FPS
    return dict(
        speed_mps=float(_length(speed[0])),
        speed_end_mps=float(_length(speed[-1])),
        slowing_mps2=float((level[0] - level[-1]) / seconds),
        **{
            f"rms_{name}_m": float(np.sqrt(np.nanmean(part**2)))
            for name, part in parts.items()
        },
    )


def flight_rows(
    native: Native, name: str, row: Row, copied: Row, *, clear: float, shortest: float
) -> Iterator[tuple[Row, dict[str, Vector]]]:
    """Of every flight of 60 Hz its length and what the models of a flight leave.

    ``clear`` seconds at both ends are left out. The residuals start at the frame
    ``start`` of the row.
    """
    frames = np.arange(len(native.ball))
    use = native.direct & usable(row, name, frames.astype(np.float64), copied)
    kinds = {e["frame"]: e["kind"] for e in row["events"]}
    for first, last in row["flights"]:
        start = int(np.ceil(first + clear * FPS - 1e-6))
        stop = int(np.floor(last - clear * FPS + 1e-6)) + 1
        found: Row = dict(
            clip=name,
            match=row["match"],
            players_per_side=row["players_per_side"],
            first=first,
            last=last,
            begins=kinds[first],
            ends=kinds[last],
            seconds=(last - first) / FPS,
            start=start,
        )
        residuals: dict[str, Vector] = {}
        seen = use[start:stop]
        if (last - first) / FPS >= shortest and seen.sum() >= 10:
            for model in MODELS:
                fit = fit_flight(native.ball[start:stop], seen, model)
                if fit is None:
                    continue
                params, residual = fit
                residuals[model] = residual
                found[f"rms_{model}_m"] = float(np.sqrt(np.nanmean(residual**2) * 3))
                if model == "drag":
                    found |= _flown(params, residual)
                if len(params) > 6:
                    found[f"drag_{model}"] = float(params[6])
                if len(params) > 7:
                    found["spin"] = float(_length(params[7:]))
        yield found, residuals


def with_values(cfg: EventSettings, **values: object) -> EventSettings:
    return EventSettings.model_validate(cfg.model_dump() | values)


def views(clips: Mapping[str, Row], split: str) -> Sequence[str]:
    return sorted(name for name, row in clips.items() if row["split"] == split)
