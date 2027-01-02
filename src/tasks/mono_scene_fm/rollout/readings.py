"""What the saved generations of one view are worth, against its teacher. CPU only.

Three parts, from the cheap one to the whole:

    nodes     the main errors of the estimate of every step that was made
    ends      for every condition the errors of its scene, as in the tables of E034 to E036,
              with the ball and the hands at the contacts
    said      for the conditions that are reported: how sure the steps are, the states of
              the feet, the floor, the distance at a shot and the contacts

Every scene has the order of the players of the teacher before anything is measured, by the
rule of ``selfcorrect.errors``. What a number is the mean of comes with it where that is not
the same for all conditions of a view.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch
from torch import Tensor

from ..evaluation.body import Body, Motion
from ..evaluation.metrics import Metrics, score
from ..events import detections
from ..events.detections import THRESHOLDS
from ..events.from_scene import read_scene
from ..events.scores import FPS, Found, hands, known_in, score_contacts
from ..events.sources import KINDS
from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..selfcorrect.data import Views
from ..selfcorrect.errors import Truth, errors, order_of, truth_of
from ..selfcorrect.geometry import joints
from ..selfcorrect.network import JOINTS, present
from ..selfcorrect.objective import WRISTS
from ..selfcorrect.physics import at_contacts
from ..selfcorrect.score import scene_of
from ..selfcorrect.tables import in_the_image
from ..training.data import Example
from .config import Config
from .foot_teacher import STATES, UNKNOWN
from .generations import Kept, load
from .geometry import on_image
from .motion import at_shot, change, meeting
from .tables import Tables
from .terms import View, points_of

AT_ONCE = 16  # scenes, for the memory
# Steps of a factor of 2 in the variance, if its limits are 1/64 and 64.
BINS = 12
KNOWN_STATES = tuple(
    s for s in STATES if s != "sliding"
)  # the teacher has no other one
Counts: TypeAlias = dict[str, float]


def in_order(kept: Kept, order: np.ndarray) -> Kept:
    """``order`` [N,P] has the found player of every one of the teacher's."""

    def players(array: np.ndarray, axis: int) -> np.ndarray:
        shape = [1] * array.ndim
        shape[0], shape[axis] = order.shape
        found: np.ndarray = np.take_along_axis(array, order.reshape(shape), axis)
        return found

    spread = kept.log_variance
    body = spread[:, :, 1:].reshape(*spread.shape[:2], -1, JOINTS, 2)
    body = players(body, 2).reshape(*spread.shape[:2], -1, 2)
    return kept._replace(
        players=players(kept.players, 2),
        static=players(kept.static, 1),
        log_variance=np.concatenate((spread[:, :, :1], body), 2),
        hitter=players(kept.hitter, 2),
        feet=players(kept.feet, 2),
    )


def of_nodes(fk: LimbFK, kept: Kept, truth: Truth) -> tuple[list[Metrics], np.ndarray]:
    """The errors of every step, and the order of its players."""
    rows: list[Metrics] = []
    orders = []
    for begin in range(0, len(kept.ball), AT_ONCE):
        some = range(begin, min(begin + AT_ONCE, len(kept.ball)))
        scenes = kept.of(some).scenes()
        found = {k: v.tolist() for k, v in errors(fk, scenes, truth).items()}
        # A view without any label of a kind has no error of it.
        rows += [
            {k: None if v[i] != v[i] else v[i] for k, v in found.items()}
            for i in range(len(some))
        ]
        orders.append(order_of(scenes.players[..., :3].double(), truth).numpy())
    return rows, np.concatenate(orders)


def one(scenes: Scene, i: int) -> Scene:
    return Scene(*(x[i] for x in scenes))


def of_end(
    e: Example, clip: Row, truth: Motion, scene: Scene, body: Body
) -> tuple[Row, Motion]:
    """``clip`` is of the event table, ``scene`` has four players."""
    motion = body(scene)
    row = score(e, truth, motion)
    motion = motion.ordered(row["order"])
    contact, counts, _ = score_contacts(e, clip, truth, motion)
    metrics = row["metrics"] | in_the_image(e, truth, motion)[0]
    return dict(metrics=metrics, contact=contact, counts=counts), motion


# How sure a step is


def certainty(view: View, scene: Scene, log_variance: Tensor) -> Row:
    """By kind of the points: [BINS,3] with the points whose variance is in the bin, the sum
    of these variances and that of their square errors, all in the units of the loss. Both
    axes of the image have one variance, so half the square of the distance goes with it.
    """
    cfg, clip, truth = view.cfg, view.clip, view.truth
    body = joints(view.fk, Scene(*(x[None] for x in scene)))[0]
    place, near = on_image(clip.camera, points_of(scene, body))
    units = torch.tensor([cfg.nll_pixels, cfg.nll_pixels, cfg.nll_metres])
    square = ((place - truth.place) / units).double().square()
    square = torch.stack((square[..., :2].sum(-1) / 2, square[..., 2]), -1)
    valid = truth.valid & torch.stack((near, torch.ones_like(near)), -1)
    low, high = cfg.log_variance
    logs = log_variance.double()
    bins = ((logs - low) / (high - low) * BINS).long().clamp(0, BINS - 1)
    found = {}
    for part, which in (("ball", slice(0, 1)), ("joints", slice(1, None))):
        for axis, name in enumerate(("image", "depth")):
            use = valid[:, which, axis]
            at = bins[:, which, axis][use]
            table = torch.zeros(BINS, 3, dtype=torch.float64)
            columns = (
                torch.ones(len(at)),
                logs[:, which, axis][use].exp(),
                square[:, which, axis][use],
            )
            for k, values in enumerate(columns):
                table[:, k].index_add_(0, at, values.double())
            found[f"{part}_{name}"] = table.tolist()
    return found


# The players


def foot_states(view: View, scores: Tensor) -> Counts:
    """How many feet of each state of the teacher got each state, ``teacher>found``."""
    states, said = view.players.states, scores.argmax(-1)
    if ((states != UNKNOWN) & (states == STATES.index("sliding"))).any():
        raise ValueError("Nothing has told yet when a foot slides")
    return {
        f"{a}>{b}": int(((states == STATES.index(a)) & (said == j)).sum())
        for a in KNOWN_STATES
        for j, b in enumerate(STATES)
    }


def on_the_floor(view: View, scene: Scene, found: Found, end: str = "") -> None:
    """Where the soles are and how they move, at the times and points that the teacher
    fixes. ``end`` names whose they are."""
    t, allowed = view.players, view.cfg.players.floor_allowance
    soles = view.soles(scene)
    under = (
        t.floor[:, None] - soles[..., 2].amin(-1)
    ).double()  # F,P,2: the lowest point
    here = t.floor_use[..., None].expand_as(under)
    found.add(f"sole_under_floor_cm{end}", (100 * under.clamp_min(0))[here].numpy())
    found.add(f"sole_under_floor_share{end}", (under > allowed)[here].numpy())
    still = here & (t.states == STATES.index("still"))
    found.add(
        f"still_sole_over_floor_cm{end}", (-100 * under).clamp_min(0)[still].numpy()
    )
    speed = torch.linalg.vector_norm(change(soles[..., :2]), dim=-1).double()
    share = t.still / t.still.sum(-1, keepdim=True).clamp_min(1)
    found.add(f"still_sole_mps{end}", (speed * share).sum(-1)[t.still.any(-1)].numpy())


def at_the_shots(view: View, scene: Scene, found: Found, end: str = "") -> None:
    """The distance from the hand to the ball. The same shots for all conditions: those
    with a distance of the teacher, and those with the band alone."""
    reach, cfg = view.reach, view.cfg
    body = joints(view.fk, Scene(*(x[None] for x in scene)))[0]
    at = at_contacts(scene.ball, view.targets, cfg.events.drag)
    wrists = body[:, :, WRISTS]
    apart = torch.linalg.vector_norm(
        at_shot(wrists, reach) - meeting(at, reach), dim=-1
    )
    least, most = cfg.events.reach
    beyond = (least - apart).clamp_min(0) + (apart - most).clamp_min(0)
    both = reach.measured
    found.add(
        f"reach_wrong_m/by_distance{end}", (apart - reach.distance).abs()[both].numpy()
    )
    for name, here in dict(by_distance=both, by_band=~both).items():
        found.add(f"reach_m/{name}{end}", apart[here].numpy())
        found.add(f"reach_outside/{name}{end}", (beyond > 0)[here].numpy())
        found.add(f"reach_beyond_m/{name}{end}", beyond[here].numpy())


def arms_at_the_shots(view: View, scene: Scene, truth: Scene, found: Found) -> None:
    """The wrist that hits, from the pelvis of its player."""

    def wrist(x: Scene) -> Tensor:
        body = joints(view.fk, Scene(*(v[None] for v in x)))[0]
        return at_shot(body[:, :, WRISTS] - x.players[:, :, None, :3], view.reach)

    wrong = 1000 * torch.linalg.vector_norm(wrist(scene) - wrist(truth), dim=-1)
    for name, here in dict(
        by_distance=view.reach.measured, by_band=~view.reach.measured
    ).items():
        found.add(f"hitting_wrist_mm/{name}", wrong[here].numpy())


# The contacts


def heard(said: detections.Said, known: Any) -> dict[str, Counts]:
    """As ``events.compare.said``."""
    return {
        f"{name}/{t}": detections.count(said, known, kind, t)
        for kind, name in enumerate(KINDS)
        for t in THRESHOLDS
    } | dict(hitter=detections.hitters(said, known))


def contacts(
    e: Example, clip: Row, motion: Motion, logits: np.ndarray, hitter: np.ndarray
) -> Row:
    """What the last step says, and what the scene shows. ``motion`` has the order of the
    teacher, and so has ``hitter`` [F,P]."""
    known = known_in(clip, e)
    seconds = e.teacher["cam0_frame"].astype(np.float64) / FPS
    slots = e.player_slots or (True,) * 4
    four = np.full((e.frames, 4), -np.inf)
    four[:, list(present(slots))] = hitter
    everyone = np.broadcast_to(np.array(slots), (e.frames, 4))
    said = detections.Said(seconds, logits.astype(np.float64), four)
    shown = read_scene(seconds, motion.ball.astype(np.float64), hands(motion), everyone)
    return dict(said=heard(said, known), scene=heard(shown, known))


class Scorer:
    """What all views have in common, for one process."""

    def __init__(
        self,
        cfg: Config,
        data: Views,
        tables: Tables,
        fk: LimbFK,
        body: Body,
        stats: Statistics,
    ):
        self.cfg, self.data, self.tables = cfg, data, tables
        self.fk, self.body, self.stats = fk, body, stats
        self.cpu = torch.device("cpu")

    def example(self, row: Row) -> Example:
        v = self.data.view(row)
        return Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)

    def read(self, place: Path, part: str, row: Row) -> tuple[Row, Kept]:
        if row["split"] != "val":
            raise ValueError("Only views that train nothing are scored")
        found: tuple[Row, Kept] = load(place, part, row["file"])
        return found

    def score(
        self, part: str, e: Example, record: Row, kept: Kept, reported: Collection[str]
    ) -> Row:
        slots = e.player_slots or (True,) * 4
        if record["slots"] != list(slots) or record["frames"] != e.frames:
            raise ValueError(f"{e.name}: generated for other players or times")
        clip = self.tables.contacts.clips[e.row["clip"]]
        with torch.no_grad():
            nodes, order = of_nodes(
                self.fk, kept, truth_of(e, slots, self.fk, self.stats.mean, self.cpu)
            )
            kept = in_order(kept, order)
            truth, scenes = self.body(e.target()), kept.scenes()
            view: View | None = None
            ends, said, same = {}, {}, {}
            for name, path in record["conditions"].items():
                last = path[-1]
                if (
                    last not in same
                ):  # a condition may be another one under a second name
                    scene = scene_of(one(scenes, last), self.stats, slots)
                    same[last] = of_end(e, clip, truth, scene, self.body)
                ends[name], motion = same[last]
                if name not in reported:
                    continue
                if view is None:
                    view = View.of(
                        self.cfg, self.fk, self.tables, e, self.stats, self.cpu
                    )
                said[name] = self.more(view, e, clip, kept, path, motion)
            return dict(
                set=part,
                clip=e.row["clip"],
                camera=e.row["camera"],
                match=e.row["match"],
                frames=e.frames,
                file=e.row["file"],
                record={
                    k: v for k, v in record.items() if k not in ("nodes", "conditions")
                },
                conditions=record["conditions"],
                nodes=[
                    made | dict(errors=found, order=its.tolist())
                    for made, found, its in zip(
                        record["nodes"], nodes, order, strict=True
                    )
                ],
                ends=ends,
                said=said,
            )

    def more(
        self,
        view: View,
        e: Example,
        clip: Row,
        kept: Kept,
        path: Sequence[int],
        motion: Motion,
    ) -> Row:
        scenes, last, found = kept.scenes(), path[-1], Found()
        scene, truth = one(scenes, last), view.teacher.physical
        for whose, end in ((scene, ""), (truth, "_teacher")):
            on_the_floor(view, whose, found, end)
            at_the_shots(view, whose, found, end)
        arms_at_the_shots(view, scene, truth, found)
        return dict(
            certainty=[
                certainty(view, one(scenes, i), torch.from_numpy(kept.log_variance[i]))
                for i in path
            ],
            feet=foot_states(view, torch.from_numpy(kept.feet[last])),
            players=found.metrics,
            counts=found.counts | dict(reach_left_out=int(view.reach.left_out)),
            contacts=contacts(e, clip, motion, kept.logits[last], kept.hitter[last]),
        )
