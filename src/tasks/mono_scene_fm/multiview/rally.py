"""Follow the rules of tennis through one clip's contacts: which are in the point.

A point runs from a serve to its last contact, as in the match_001 annotations: a net
fault, an outside bounce or the second bounce of an unreturned ball. What follows is
outside. A faulty serve is a point of its own. ``doubts`` say why a contact may be
wrong; ``checks`` are the ones that could move the end of the point.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal, TypeAlias

import numpy as np

from src.utils.schema.court import HALF_LENGTH, SERVICE_LINE_DISTANCE

from .events import FPS, GRAVITY, SHARP_FRAMES, Array, Contact, Mask, flight

LINE_M = 0.15  # calls closer to a line than this are not trusted
HEIGHT_ERROR = 3  # added per metre by which a bounce misses the ground
PLAYED_ON_M = 0.5
NET_BAND_M = 0.5
UNRETURNED_FRAMES = 20  # seen flight after a bounce that shows that nobody hit it
LONG_GAP_FRAMES = 10
LANDING_FRAMES = 12

Doubt: TypeAlias = Literal[
    "gap",  # the ball is not seen at the contact
    "line",  # too close to a line to call
    "played_on",  # called out, but both players hit the ball again
    "net_cord",  # touched the net and went over
    "same_side",  # two hits on one side: something in between was missed
    "missing_bounce",  # a deep hit without a bounce before it
    "bounce_or_shot",  # both at the same time
    "own_side",  # landed on the hitter's side and not at the net
    "end_unseen",  # the ball is lost before the point is over
    "replayed",  # another serve in the clip follows a serve that was good
    "order",  # the next serve comes from the wrong box for this call
]
End: TypeAlias = Literal[
    "net",
    "out",
    "second_bounce",
    "unreturned",  # a good bounce, and the second one is not seen
    "own_side",
    "clip_end",  # the ball is still in the air
    "landing",  # not seen: where the last flight reaches the ground
]


@dataclass(frozen=True)
class Step:
    contact: Contact
    point: int | None  # index of the point it belongs to; None outside of the points
    doubts: tuple[Doubt, ...]


@dataclass(frozen=True)
class Check:
    reason: Doubt
    contact: Contact


@dataclass(frozen=True)
class Point:
    serve: Contact
    last: Contact
    end: End
    end_frame: int  # of ``last``, except for ``landing``
    fault: bool | None  # None if the ball is lost before the call
    shots: int  # with the serve
    checks: tuple[Check, ...]
    attempt: int = 1  # 2 for a second serve


def margin(bounce: Contact, serve: Contact | None, half_width: float) -> float:
    """Distance inside the area the ball must land in (m), negative outside."""
    x, y, _ = bounce.position
    if serve is None:
        return float(min(half_width - abs(x), HALF_LENGTH - abs(y)))
    across = -float(np.sign(serve.position[0])) * x
    return float(min(half_width - abs(x), SERVICE_LINE_DISTANCE - abs(y), across))


def landing(points: Array, valid: Mask, contact: Contact) -> float | None:
    """Frame at which the flight after ``contact`` reaches the ground, without drag."""
    seen = np.flatnonzero(valid)
    seen = seen[seen >= contact.high]
    lost = np.flatnonzero(np.diff(seen) > SHARP_FRAMES)
    seen = seen[: lost[0] + 1 if len(lost) else None][-LANDING_FRAMES:]
    if len(seen) < 3:
        return None
    state, _ = flight(points[seen], (seen - seen[-1]).astype(float))
    z, up, g = state[0, 2], state[1, 2], -GRAVITY[2]
    return float(seen[-1] + (up + np.sqrt(up**2 + 2 * g * max(z, 0))) / g * FPS)


def _side(contact: Contact) -> int:
    return 1 if contact.position[1] > 0 else -1


def follow(
    contacts: Sequence[Contact],
    points: Array,
    valid: Mask,
    *,
    half_width: float,
    box_half_width: float,
) -> tuple[list[Step], list[Point]]:
    """``half_width`` is the court in play, ``box_half_width`` the service boxes."""
    bounds = [i for i, c in enumerate(contacts) if c.kind == "serve"] + [len(contacts)]
    steps = [Step(c, None, ()) for c in contacts[: bounds[0]]]
    result: list[Point] = []
    for start, stop in pairwise(bounds):
        serve, rest = contacts[start], contacts[start + 1 : stop]
        served_again = stop < len(contacts)
        side, bounced, serving = _side(serve), False, True
        last = serve
        end: End | None = None
        fault: bool | None = None
        checks: list[Check] = []
        steps.append(Step(serve, len(result), () if serve.sharp else ("gap",)))
        for k, c in enumerate(rest):
            if end is not None:
                steps.append(Step(c, None, ()))
                continue
            doubts: list[Doubt] = [] if c.sharp else ["gap"]
            after = rest[k + 1 :]
            # Players stop after an outside ball; a rally shows that it was in.
            rally = len({_side(r) for r in after if r.kind == "shot"}) == 2
            if c.kind == "net":
                over = after and _side(after[0]) != side
                if over and abs(after[0].position[1]) > NET_BAND_M:
                    doubts.append("net_cord")
                    if all(r.kind != "shot" for r in after):
                        checks.append(Check("net_cord", c))
                else:
                    end = "net"
            elif c.kind == "bounce":
                if (
                    after
                    and after[0].kind == "shot"
                    and after[0].frame - c.frame <= SHARP_FRAMES
                ):
                    doubts.append("bounce_or_shot")
                if _side(c) == side:
                    if abs(c.position[1]) < NET_BAND_M:
                        end = "net"
                    else:
                        end = "own_side"
                        checks.append(Check("own_side", c))
                elif bounced:
                    end = "second_bounce"
                    if "bounce_or_shot" in doubts:
                        checks.append(Check("bounce_or_shot", c))
                else:
                    bounced = True
                    width = box_half_width if serving else half_width
                    inside = margin(c, serve if serving else None, width)
                    good = inside > 0
                    if abs(inside) < LINE_M + HEIGHT_ERROR * abs(c.position[2]):
                        doubts.append("line")
                        good = (good or rally) and not (serving and served_again)
                        if not rally:
                            checks.append(Check("line", c))
                    elif not good and rally and inside > -PLAYED_ON_M:
                        doubts.append("played_on")
                        checks.append(Check("played_on", c))
                    if not good:
                        end = "out"
                    elif serving:
                        fault = False
            else:
                here = _side(c)
                if here == side:
                    doubts.append("same_side")
                    checks.append(Check("same_side", c))
                elif not bounced and (
                    serving or abs(c.position[1]) > SERVICE_LINE_DISTANCE
                ):
                    doubts.append("missing_bounce")
                side, bounced, serving = here, False, False
            if end is not None and serving and fault is None:
                fault = True
            last = c
            steps.append(Step(c, len(result), tuple(doubts)))
        frame = last.frame
        if end is None:
            limit = contacts[stop].frame if served_again else len(valid)
            down = landing(points[:limit], valid[:limit], last)
            if last.kind == "bounce" and (
                valid[last.high + 1 : limit].sum() >= UNRETURNED_FRAMES
            ):
                end = "unreturned"
            elif down is not None and down >= limit and not served_again:
                end = "clip_end"
                if not valid[limit - LONG_GAP_FRAMES : limit].any():
                    checks.append(Check("end_unseen", last))
            else:
                end = "landing"
                frame = last.frame if down is None else min(round(down), limit - 1)
                checks.append(Check("end_unseen", last))
        long = last.high - last.low > LONG_GAP_FRAMES
        if long and all(c.reason != "end_unseen" for c in checks):
            checks.append(Check("gap", last))
        if fault is False and served_again:
            checks.append(Check("replayed", last))
        own = [s for s in steps if s.point == len(result)]
        shots = sum(s.contact.kind in ("serve", "shot") for s in own)
        result.append(Point(serve, last, end, frame, fault, shots, tuple(checks)))
    return steps, result


def _box(serve: Contact) -> float:
    return float(np.sign(serve.position[0] * serve.position[1]))


def serve_order(points: Sequence[Point]) -> tuple[list[Point], list[int]]:
    """Check the calls of consecutive points against the boxes of the next serves.

    A second serve comes from the same box and the next point from the other one. This
    settles a close call of a first serve, and finds lets and missed serves. The second
    result holds the points whose call does not fit the next serve.
    """
    result: list[Point] = []
    wrong: list[int] = []
    for point in points:
        previous = result[-1] if result else None
        if previous and _side(previous.serve) == _side(point.serve):
            same = _box(previous.serve) == _box(point.serve)
            retry = previous.fault is not False and previous.attempt == 1
            if same and retry:
                point = replace(point, attempt=2)
            if previous.fault is not None and same != retry:
                wrong.append(len(result) - 1)
                # A longer rally was not a let: a point is missing after it.
                if previous.shots <= 2:
                    let = Check("order", previous.serve)
                    result[-1] = replace(previous, checks=(*previous.checks, let))
            elif same and previous.fault:
                kept = tuple(c for c in previous.checks if c.reason != "line")
                result[-1] = replace(previous, checks=kept)
        result.append(point)
    return result, wrong
