"""The contacts of one view, and what the losses of conditions D and E take from them.

The event table (``allmatch-events-v1``) has the contacts of a clip in frames of cam0, and
says for each kind in which stretches none can be missing. Outside of these a contact is
unknown. That is no example of a time without one, and no flight.

It also marks where the ball of the teacher is not measured: the frames of a view with an
estimated ball, and the stretches in which the ball leaves its path without a contact. Only
the loss of the velocity takes the motion of that ball for the truth, and leaves both out.
What else is taken there from the estimate of the network is counted, see ``Targets.marked``.

All times are seconds of cam0. The frames of a view are not equally far apart: where its
video was brought to 30 Hz, one or two steps of a clip have half the length.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import FileRef

from ..features.inputs import Row
from ..redraw.flip import slot_order
from ..training.data import Example
from .config import Config, ContactSettings, EventSettings, PhysicsSettings
from .network import present

VERSION = "allmatch-events-v1"
KINDS = ("shot", "bounce", "net")
SHOT, BOUNCE, NET = range(3)
RATE = 60000 / 1001  # frames of cam0 in a second
SAME = 1e-4  # seconds, between times that are one time
HANDS = {
    "left": (True, False),
    "right": (False, True),
    "both": (True, True),
    "unknown": (True, True),
}
Vector: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]


class Contact(NamedTuple):
    """As this view sees it: from the other side of the net, near and far change."""

    name: str
    kind: int
    seconds: float
    who: tuple[int, ...]  # the slots that may have hit it. None if that is unknown
    hands: tuple[bool, bool]  # left and right


class Known(NamedTuple):
    contacts: tuple[Contact, ...]
    known: tuple[Vector, ...]  # by kind [n,2]: nothing of it is missing in there
    flights: Vector  # n,2
    disorder: Vector  # n,2: the ball of the teacher is wrong in there
    # The frames of this view with an estimated ball. None: nobody has looked.
    estimated: tuple[int, ...] | None = None


def turned(slot: int, players_per_side: int) -> int:
    """The same player, seen from the other side of the net."""
    return 3 - slot if players_per_side == 2 else 2 - slot


def as_seen(
    clip: Row, *, half_turn: bool, flipped: bool, players_per_side: int
) -> Known:
    """A clip of the table in one view, which may be mirrored after it was turned."""
    order = list(slot_order(players_per_side))

    def slot(value: int) -> int:
        value = turned(value, players_per_side) if half_turn else value
        return order.index(value) if flipped else value

    def contact(e: Row) -> Contact:
        kind, hands = KINDS.index(e["kind"]), (True, True)
        who: tuple[int, ...] = ()
        if e["kind"] == "shot":
            state = e["hitter_state"]
            if state == "person":
                who = (slot(e["hitter"]),)
            elif state in ("side_only", "ambiguous") and e["side"] is not None:
                first = {"near": 0, "far": 2}[e["side"]]
                pair = range(first, first + players_per_side)
                who = tuple(sorted(map(slot, pair)))
            elif state not in ("side_only", "ambiguous", "unknown"):
                raise ValueError(f"{e['id']}: unknown state of the hitter: {state}")
            hands = HANDS[e["hand"]]
            hands = hands[::-1] if flipped else hands
        return Contact(e["id"], kind, e["frame"] / RATE, who, hands)

    contacts = sorted(map(contact, clip["events"]), key=lambda c: c.seconds)
    return Known(
        tuple(contacts),
        tuple(spans(clip["known"][kind]) for kind in KINDS),
        spans(clip["flights"]),
        # Two reasons may name the same frames.
        spans([(d["first"], d["last"]) for d in clip["disorder"]], apart=False),
    )


def spans(frames: Sequence[Sequence[float]], *, apart: bool = True) -> Vector:
    found = np.asarray(frames, np.float64).reshape(-1, 2) / RATE
    overlap = apart and (found[1:, 0] < found[:-1, 1]).any()
    if (found[:, 0] > found[:, 1]).any() or overlap:
        raise ValueError("Expected stretches of time in order")
    return found


class EventTable:
    def __init__(self, path: Path, digest: str, inputs_sha256: str):
        doc = FileRef(path, digest).read_json()
        if doc["version"] != VERSION or doc["inputs_sha256"] != inputs_sha256:
            raise ValueError(f"{path}: expected {VERSION} of the same inputs")
        self.sha256, self.clips = digest, doc["clips"]

    def require(self, rows: Iterable[Row]) -> None:
        if missing := sorted({row["clip"] for row in rows} - self.clips.keys()):
            raise ValueError(f"The table of the contacts lacks {', '.join(missing)}")

    def of(self, example: Example) -> Known:
        row = example.row
        clip = self.clips[row["clip"]]
        found = as_seen(
            clip,
            half_turn=bool(example.table["half_turn"]),
            flipped=bool(row.get("flipped")),
            players_per_side=row["players_per_side"],
        )
        return found._replace(
            estimated=estimated(clip["views"][row["camera"]], example)
        )


def estimated(view: Row, example: Example) -> tuple[int, ...]:
    """The marks of the table are numbers of frames, so its frames must be these."""
    if "ball_estimated" not in view:
        raise ValueError(f"{example.name}: the table has no marks of estimated balls")
    here = np.asarray(example.teacher["cam0_frame"], np.float64)
    there = np.asarray(view["cam0_frame"], np.float64)
    if here.shape != there.shape or np.abs(here - there).max() > SAME * RATE:
        raise ValueError(f"{example.name}: the table has other frames of this view")
    marks = tuple(view["ball_estimated"])
    if any(not 0 <= i < len(here) for i in marks):
        raise ValueError(f"{example.name}: estimated balls outside of the view")
    return marks


class Targets(NamedTuple):
    """For F frames, P players on the court, E contacts, H of them hits with a hitter."""

    seconds: Tensor  # F
    heat: Tensor  # F,3
    heat_weight: Tensor  # F,3
    until: Tensor  # F,3: seconds until the nearest contact, negative after it
    until_weight: Tensor  # F,3
    hit_times: Tensor  # H,F
    hit_who: Tensor  # H,P
    # The ball at the time of a contact, from the flight before and after it: the place
    # and the velocity are ``fit @ ball - bend * acceleration``.
    kinds: Tensor  # E
    fit: Tensor  # E,2,2,F
    bend: Tensor  # E,2,2
    sides: Tensor  # E,2: whether there is such a fit
    reach_at: Tensor  # R: which contact
    reach_who: Tensor  # R: which player
    reach_hands: Tensor  # R,2
    reach_wrist: Tensor  # R,F: between the two frames around the contact
    reach_weight: Tensor  # R
    move: Tensor  # L,F: by lag, where a difference of two frames begins
    bent: Tensor  # F: the middle of a difference of three
    play: Tensor  # F
    # Of ``move``, ``bent`` and ``fit``, what has a ball that nobody has measured. The
    # moves with one are left out. All others are of the estimate of the network alone.
    marked: dict[str, int]

    def counts(self) -> dict[str, float]:
        """How much there is of everything, for the log of an update."""
        kind = [self.kinds == k for k in range(3)]
        both, one = self.sides.all(1), self.sides.sum(1) == 1
        found = dict(
            shots=kind[SHOT],
            bounces=kind[BOUNCE],
            nets=kind[NET],
            heat_times=self.heat_weight > 0,
            tte_times=self.until_weight > 0,
            hitters=self.hit_who.sum(1) == 1,
            hitter_sides=self.hit_who.sum(1) > 1,
            reaches=self.reach_weight > 0,
            reaches_from_one_side=one[self.reach_at],
            fits=self.sides,
            contacts=both,
            bounces_from_both_sides=both & kind[BOUNCE],
            moves=self.move > 0,
            bends=self.bent > 0,
            play_times=self.play > 0,
        )
        numbers = torch.stack([x.sum() for x in found.values()]).tolist()
        marked = {name: float(count) for name, count in self.marked.items()}
        return dict(zip(found, map(float, numbers), strict=True)) | marked


def inside(time: Vector, stretches: Vector) -> NDArray[np.int64]:
    """[F]: which of the stretches holds each time, or -1."""
    found = np.full(len(time), -1)
    for i, (first, last) in enumerate(stretches):
        found[(time >= first - SAME) & (time <= last + SAME)] = i
    return found


def heat_map(
    time: Vector, known: Known, cfg: ContactSettings
) -> tuple[Vector, Vector, Vector, Vector]:
    """Targets and weights [F,3] of the kinds and of the time until them."""
    shape = len(time), len(KINDS)
    heat, weight, until, near = (np.zeros(shape) for _ in range(4))
    for kind, stretches in enumerate(known.known):
        held = inside(time, stretches)
        sure = held >= 0
        weight[sure, kind] = 1
        tau = np.array([c.seconds for c in known.contacts if c.kind == kind])
        tau = tau[inside(tau, stretches) >= 0]
        if not len(tau) or not sure.any():
            continue
        apart = tau - time[:, None]
        heat[:, kind] = np.exp(-0.5 * (apart / cfg.sigma) ** 2).max(1) * sure
        weight[:, kind] *= 1 + (cfg.positive[kind] - 1) * heat[:, kind]
        nearest = np.abs(apart).argmin(1)
        until[:, kind] = apart[np.arange(len(time)), nearest]
        # A contact that is not in the table may only be farther away.
        first, last = stretches[held].T
        room = np.minimum(time - first, last - time) + SAME
        distance = np.abs(until[:, kind])
        near[:, kind] = sure & (distance <= cfg.tte_window) & (distance <= room)
    return heat, weight, until * (near > 0), near


def side_fit(offset: Vector, use: Mask) -> tuple[Vector, Vector]:
    """Place and velocity at offset 0 [2,F], and [2]: their share of the acceleration.

    Least squares for a straight line, after the curve of the acceleration is taken away.
    """
    x = offset[use]
    line = np.linalg.pinv(np.stack((np.ones_like(x), x), 1))
    fit = np.zeros((2, len(offset)))
    fit[:, use] = line
    return fit, line @ (x**2 / 2)


def of_view(
    known: Known,
    example: Example,
    who: Sequence[int],
    events: ContactSettings,
    physics: PhysicsSettings | None,
    device: torch.device,
) -> Targets:
    """``who`` are the taken slots, in the order of the players of the network."""
    t = example.teacher
    time = np.asarray(t["cam0_frame"], np.float64) / RATE
    frames = len(time)
    if frames > 1 and np.diff(time).min() <= 0:
        raise ValueError(f"{example.name}: the frames are not in order")
    seen, posed = t["ball_weight"] > 0, t["player_weight"] > 0
    if physics is not None and known.estimated is None:
        raise ValueError(f"{example.name}: unknown which balls are estimated")
    guessed: Mask = np.zeros(frames, bool)
    guessed[list(known.estimated or ())] = True
    wrong: Mask = inside(time, known.disorder) >= 0
    heat, heat_weight, until, until_weight = heat_map(time, known, events)

    contacts, flights = known.contacts, known.flights
    tau = np.array([c.seconds for c in contacts])
    flight = inside(time, flights)
    fit = np.zeros((len(contacts), 2, 2, frames))
    bend = np.zeros((len(contacts), 2, 2))
    sides: Mask = np.zeros((len(contacts), 2), bool)
    for e, at in enumerate(tau):
        for side, edge in ((0, 1), (1, 0)):  # the flight that ends here, that begins
            joined = np.flatnonzero(np.abs(flights[:, edge] - at) <= SAME)
            if not len(joined):
                continue
            offset = time - at
            apart = np.abs(offset)
            use = (flight == joined[0]) & seen & (apart <= events.side_window + SAME)
            use &= (offset < 0) if side == 0 else (offset > 0)
            use &= apart >= events.side_gap - SAME
            if use.sum() >= events.side_frames:
                fit[e, side], bend[e, side] = side_fit(offset, use)
                sides[e, side] = True

    hits = [c for c in contacts if c.kind == SHOT and c.who]
    unexpected = {i for c in hits for i in c.who} - set(who)
    if unexpected:
        raise ValueError(f"{example.name}: hit by empty slots {sorted(unexpected)}")
    distance = np.array([c.seconds for c in hits])[:, None] - time
    hit_times = np.exp(-0.5 * (distance / events.sigma) ** 2)
    hit_times[np.abs(distance) > 3 * events.sigma] = 0
    hit_who = np.array([[i in c.who for i in who] for c in hits], bool)

    reach = []
    for e, c in enumerate(contacts):
        after = int(np.searchsorted(time, c.seconds))
        if c.kind != SHOT or len(c.who) != 1 or not sides[e].any():
            continue
        if not 0 < after < frames or not posed[after - 1 : after + 1, c.who[0]].all():
            continue
        share = (c.seconds - time[after - 1]) / (time[after] - time[after - 1])
        wrist = np.zeros(frames)
        wrist[after - 1], wrist[after] = 1 - share, share
        weight = 1.0
        if isinstance(events, EventSettings) and not sides[e].all():
            weight = events.one_side
        reach.append((e, list(who).index(c.who[0]), c.hands, wrist, weight))

    lags: tuple[int, ...] = ()
    move, bent = np.zeros((0, frames)), np.zeros(frames)
    fitted: Mask = (fit != 0).any(2)[sides]  # by fit, F
    marked = {
        "fits_with_estimated": int((fitted & guessed).any(1).sum()),
        "fits_with_disorder": int((fitted & wrong).any(1).sum()),
    }
    if physics is not None:
        near = np.full(frames, np.inf)
        if len(tau):
            near = np.abs(time[:, None] - tau).min(1)
        free = np.where(seen & (near >= physics.clear - SAME), flight, -1)
        lags = physics.lags
        move = np.zeros((len(lags), frames))
        marked |= dict(moves_left_out_estimated=0, moves_left_out_disorder=0)
        for row, lag in zip(move, lags, strict=True):
            within = (free[lag:] == free[:-lag]) & (free[lag:] >= 0)
            of_guess = guessed[lag:] | guessed[:-lag]
            of_wrong = wrong[lag:] | wrong[:-lag]
            row[:-lag] = within & ~of_guess & ~of_wrong
            marked["moves_left_out_estimated"] += int((within & of_guess).sum())
            marked["moves_left_out_disorder"] += int(
                (within & of_wrong & ~of_guess).sum()
            )
        w = physics.stride
        three = np.stack((free[: -2 * w], free[w:-w], free[2 * w :]))
        curved = (three >= 0).all(0) & (three == three[1]).all(0)
        bent[w:-w] = curved
        for name, held in dict(estimated=guessed, disorder=wrong).items():
            one = held[: -2 * w] | held[w:-w] | held[2 * w :]
            marked[f"bends_with_{name}"] = int((curved & one).sum())

    def number(x: object) -> Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    def index(x: object) -> Tensor:
        return torch.as_tensor(np.asarray(x, np.int64), device=device)

    def mask(x: object, *shape: int) -> Tensor:
        return torch.as_tensor(np.asarray(x, bool).reshape(shape), device=device)

    return Targets(
        # From the first frame on: FP32 has no milliseconds after some hours.
        number(time - time[0]),
        number(heat),
        number(heat_weight),
        number(until),
        number(until_weight),
        number(hit_times.reshape(-1, frames)),
        mask(hit_who, len(hits), len(who)),
        index([c.kind for c in contacts]),
        number(fit),
        number(bend),
        mask(sides, len(contacts), 2),
        index([r[0] for r in reach]),
        index([r[1] for r in reach]),
        mask([r[2] for r in reach], len(reach), 2),
        number(np.array([r[3] for r in reach]).reshape(-1, frames)),
        number([r[4] for r in reach]),
        number(move),
        number(bent),
        number(t["ball_in_play"]),
        marked,
    )


def all_views(
    table: EventTable, examples: Iterable[Example], cfg: Config
) -> dict[str, float]:
    """What there is of everything in these views together. A view that does not fit its
    contacts stops here, and not at the update that comes to it."""
    if cfg.events is None:
        raise ValueError("No settings for the contacts")
    total: Counter[str] = Counter()
    cpu = torch.device("cpu")
    for example in examples:
        who = present(example.player_slots or (True,) * 4)
        known = table.of(example)
        found = of_view(known, example, who, cfg.events, cfg.physics, cpu).counts()
        total.update(found | dict(views=1, views_without_contact=not known.contacts))
    return {name: float(value) for name, value in total.items()}
