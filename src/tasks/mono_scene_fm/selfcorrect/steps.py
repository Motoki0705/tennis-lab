"""How the estimate of the end of the path changes from step to step. CPU only.

``estimates`` saved what every step of a generation saw. For each of them this measures
the errors, how natural the motion is, and the move from the estimate before. Everything
has the places of these files: ``i`` is the estimate of step ``i + 1``, and the last one is
the scored scene. A move belongs to where it ends, so the first place has none, and
neither has the last one, which is the estimate of the last step again.

``of_view`` refuses files that are not from the generation whose scenes are scored.
``steps_summary`` has the sets, and what is written of them. E035.md fixed what is measured
before any of its numbers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json

from ..allmatch.inputs import occupied
from ..allmatch.tables import file_of
from ..evaluation.body import Body, Motion
from ..evaluation.common import player_sides
from ..evaluation.metrics import (
    Metrics,
    acceleration,
    avg,
    correspondence,
    distance,
    present_slots,
    reprojection,
    shake,
)
from ..evaluation.postprocess import load_prediction
from ..events.scores import score_contacts
from ..features.inputs import Row
from ..models.state import Scene
from ..models.state import Statistics as Moments
from ..training.data import Example
from ..training.objective import weighted
from . import estimates
from .contacts import EventTable
from .data import Views
from .schedule import drawing_steps
from .score import REGISTERED, Sampler

# Mean distances between two scenes of a view that have to be the same: of the ball, of
# the pelvis, and of the 22 joints around it. ``ACROSS`` is for the same generation in two
# jobs: other rounding in BF16 alone moves it by up to 18 mm, 11 mm and 0.6 mm.
LIMITS = dict(ball_m=0.005, pelvis_m=0.005, mpjpe_mm=0.5)
ACROSS = dict(ball_m=0.05, pelvis_m=0.05, mpjpe_mm=2.0)
FAR = 0.01  # metres. The direction of a shorter move is noise
MAIN, GEOMETRY, ON_THE_WAY = "main", "geometry", "halfway"
ONE = Sampler(1, "every-4")  # its only step sees what the first of any other one sees
COUNT = REGISTERED.steps + 1
DRAWN = drawing_steps(REGISTERED.steps, REGISTERED.drawings)
Vector: TypeAlias = NDArray[np.float64]
SIGHT = (
    "視線方向は、カメラの中心から教師の位置への向きで測った奥行き。この向きに動いても、画像の上の"
    "位置は変わらない。直交方向は、それを除いた残り。**`visual.json` と events の表の `ball_depth_m` は、"
    "カメラの光軸の向きの大きさで、`steps.json`・`rise.json` の `ball_depth_m`（視線方向）とは別の値。**"
)


class Measure(NamedTuple):
    title: str
    unit: str
    digits: int
    better: str | None = "low"  # or "high", or "one" for that of the teacher
    of: str = "estimate"  # or "move"

    @property
    def head(self) -> str:
        return f"{self.title} {self.unit}".strip()


def _moves() -> dict[str, Measure]:
    found: dict[str, Measure] = {}
    for place, name in (("ball", "球"), ("pelvis", "骨盤")):
        for part, title in (
            ("", ""),
            ("_depth", "の視線方向"),
            ("_across", "の直交方向"),
        ):
            key, whose = f"{place}{part}", f"{name}{title}"
            found |= {
                f"move_{key}_m": Measure(f"{whose}の動き", "m", 3, None, "move"),
                f"gain_{key}_m": Measure(
                    f"{whose}の減った誤差", "m", 4, "high", "move"
                ),
                f"closer_{key}": Measure(
                    f"{whose}の誤差が減った時刻の割合", "", 2, "high", "move"
                ),
                f"moved_{key}": Measure(
                    f"{whose}が {100 * FAR:g} cm 以上動いた時刻の割合",
                    "",
                    2,
                    None,
                    "move",
                ),
                f"cosine_{key}": Measure(
                    f"{whose}の動きと教師への向きの余弦", "", 2, "high", "move"
                ),
            }
    return found | dict(
        move_pose_mm=Measure("姿勢の動き", "mm", 1, None, "move"),
        gain_pose_mm=Measure("姿勢の減った誤差", "mm", 2, "high", "move"),
        closer_pose=Measure("姿勢の誤差が減った時刻の割合", "", 2, "high", "move"),
    )


ERRORS = dict(
    ball_m=Measure("球", "m", 3),
    pelvis_m=Measure("骨盤", "m", 3),
    mpjpe_mm=Measure("MPJPE", "mm", 1),
    ball_px=Measure("球", "px", 1),
    pelvis_px=Measure("骨盤", "px", 1),
    smpl22_px=Measure("22関節", "px", 1),
)
NATURAL = {
    "ball_m/flight": Measure("飛行中の球の誤差", "m", 3),
    "ball_m/shot": Measure("打点の近くの球の誤差", "m", 3),
    "ball_m/bounce": Measure("バウンドの近くの球の誤差", "m", 3),
    "change_kept/shot": Measure("打点の前後で残った速度の変化", "", 2, "one"),
    "change_kept/bounce": Measure("バウンドの前後で残った速度の変化", "", 2, "one"),
    "acceleration_mps2": Measure("飛行中の球の加速度の誤差", "m/s²", 1),
    "motion_mps2": Measure("飛行中の運動方程式の残差", "m/s²", 1),
    "smpl22_accel_mm": Measure("22関節の加速度の誤差", "mm/フレーム²", 1),
    "shake_px": Measure("画像の上の体の揺れ", "px", 2, None),
}
# The error of the pose less that with the shape of the teacher. It may be 0 or negative,
# so no share of it means anything.
SHAPE = "mpjpe_mm/of_the_shape"
# What an error is made of. The depth is along the line of sight to the teacher, and not
# along the axis of the camera as the ``ball_depth_m`` of the tables.
SPLIT = {
    "ball_depth_m": Measure("球の視線方向の誤差", "m", 3),
    "ball_across_m": Measure("球の直交方向の誤差", "m", 3),
    "pelvis_depth_m": Measure("骨盤の視線方向の誤差", "m", 3),
    "pelvis_across_m": Measure("骨盤の直交方向の誤差", "m", 3),
    **{
        f"{key}/{side}": Measure(f"{name}の選手の{title}", "m", 3)
        for side, name in (("near", "手前"), ("far", "奥"))
        for key, title in (
            ("pelvis_m", "骨盤の誤差"),
            ("pelvis_depth_m", "骨盤の視線方向の誤差"),
            ("pelvis_across_m", "骨盤の直交方向の誤差"),
        )
    },
    "mpjpe_mm/teacher_shape": Measure("教師の体型を入れた MPJPE", "mm", 1),
    "mpjpe_mm/mean_shape": Measure("学習の平均の体型を入れた MPJPE", "mm", 1),
    SHAPE: Measure("MPJPE のうち体型の分", "mm", 2),
    "shape_error": Measure("体型の誤差（正規化した二乗平均）", "", 2),
}
MEASURES = ERRORS | NATURAL | SPLIT | _moves()
ESTIMATES = (*ERRORS, *NATURAL, *SPLIT)
MOVES = tuple(key for key, measure in MEASURES.items() if measure.of == "move")
# What the teacher has itself, by the name that it has beside the measure.
OF_THE_TEACHER = dict(motion_mps2="motion_mps2_teacher", shake_px="shake_teacher_px")
AS_THE_TEACHER = {f"change_kept/{kind}": 1.0 for kind in ("shot", "bounce")}


# Whether two scenes are the same


def between(a: Motion, b: Motion, who: Sequence[int]) -> dict[str, float]:
    """The means over all times, of the ball and of the players in the slots ``who``."""
    players = list(who)
    return dict(
        ball_m=float(distance(a.ball, b.ball).mean()),
        pelvis_m=float(distance(a.pelvis, b.pelvis)[:, players].mean()),
        mpjpe_mm=1000 * float(distance(a.relative, b.relative)[:, players].mean()),
    )


def same_bits(a: Scene, b: Scene) -> bool:
    return all(p.equal(q) for p, q in zip(a, b, strict=True))


def require_same(
    found: Sequence[Row], what: str, limits: Mapping[str, float] = LIMITS
) -> Row:
    """Within ``limits``. Also refuses what is no number. Says which view is the furthest."""
    wrong = [r for r in found if any(not r[k] <= limit for k, limit in limits.items())]
    if wrong or not found:
        raise ValueError(f"{what}: not those of the evaluation: {wrong}")
    furthest = {k: max(found, key=lambda r: float(r[k])) for k in limits}
    return dict(
        compared=len(found),
        limits=dict(limits),
        largest={k: r[k] for k, r in furthest.items()},
        largest_in={k: r["view"] for k, r in furthest.items()},
    )


# One view


def along(x: Vector, direction: Vector) -> Vector:
    found: Vector = (x * direction).sum(-1, keepdims=True) * direction
    return found


def of_move(move: Vector, before: Vector, part: str) -> Metrics:
    """``before`` leads from the estimate before to the teacher. Both are [N,3]."""
    size, wrong = (np.linalg.norm(x, axis=-1) for x in (move, before))
    gain = wrong - np.linalg.norm(before - move, axis=-1)
    far = size >= FAR
    sure = far & (wrong > 0)
    cosine = (move * before).sum(-1)[sure] / (size * wrong)[sure]
    return {
        f"move_{part}_m": avg(size),
        f"gain_{part}_m": avg(gain),
        f"closer_{part}": avg(gain > 0),
        f"moved_{part}": avg(far),
        f"cosine_{part}": avg(cosine),
    }


def moves(e: Example, truth: Motion, before: Motion, after: Motion) -> Metrics:
    """From one estimate to another one, both in the order of the teacher."""
    posed = e.teacher["player_smpl_valid"]
    found: Metrics = {}
    for name, use, *places in (
        ("ball", e.teacher["ball_weight"] > 0, truth.ball, before.ball, after.ball),
        ("pelvis", posed, truth.pelvis, before.pelvis, after.pelvis),
    ):
        right, start, end = (x[use].astype(np.float64) for x in places)
        move, wrong, line = end - start, right - start, sight(e, right)
        depths = along(move, line), along(wrong, line)
        found |= of_move(move, wrong, name)
        found |= of_move(*depths, f"{name}_depth")
        found |= of_move(move - depths[0], wrong - depths[1], f"{name}_across")
    pose = [x.relative[posed].astype(np.float64) for x in (truth, before, after)]
    gain = distance(pose[1], pose[0]) - distance(pose[2], pose[0])
    return found | dict(
        move_pose_mm=avg(1000 * distance(pose[2], pose[1])),
        gain_pose_mm=avg(1000 * gain),
        closer_pose=avg(gain.mean(-1) > 0),
    )


def sight(e: Example, places: Vector) -> Vector:
    """The unit vectors from the camera to these places."""
    found: Vector = places - e.camera().center
    return found / np.linalg.norm(found, axis=-1, keepdims=True)


def of_the_errors(e: Example, truth: Motion, seen: Motion) -> Metrics:
    """The errors of the tables, and the two parts of those of a place."""
    ball, posed = e.teacher["ball_weight"] > 0, e.teacher["player_smpl_valid"]
    every = np.broadcast_to(posed[..., None], seen.relative.shape[:-1])
    mine, theirs = (m.relative + m.pelvis[..., None, :] for m in (seen, truth))
    camera = e.camera()
    pelvis = distance(seen.pelvis, truth.pelvis)
    found = dict(
        ball_m=avg(distance(seen.ball, truth.ball)[ball]),
        pelvis_m=avg(pelvis[posed]),
        mpjpe_mm=avg((distance(seen.relative, truth.relative).mean(-1) * 1000)[posed]),
        shake_px=shake(e, seen, posed),
        shake_teacher_px=shake(e, truth, posed),
        **acceleration(mine, theirs, posed, "smpl22"),
        **reprojection(camera, seen.ball, truth.ball, ball, "ball"),
        **reprojection(camera, seen.pelvis, truth.pelvis, posed, "pelvis"),
        **reprojection(camera, mine, theirs, every, "smpl22"),
    )
    sides = player_sides(posed)
    found |= {f"pelvis_m/{side}": avg(pelvis[keep]) for side, keep in sides.items()}
    for name, a, b, uses in (
        ("ball", seen.ball, truth.ball, {"": ball}),
        (
            "pelvis",
            seen.pelvis,
            truth.pelvis,
            {"": posed} | {f"/{side}": keep for side, keep in sides.items()},
        ),
    ):
        right: Vector = b.astype(np.float64)
        wrong = a.astype(np.float64) - right
        depth = along(wrong, sight(e, right))
        for end, use in uses.items():
            found[f"{name}_depth_m{end}"] = avg(np.linalg.norm(depth, axis=-1)[use])
            across = np.linalg.norm(wrong - depth, axis=-1)
            found[f"{name}_across_m{end}"] = avg(across[use])
    return found


def of_the_shape(
    e: Example, truth: Motion, seen: Scene, own: float | None, body: Body, mean: Moments
) -> Metrics:
    """``seen`` has the order of the teacher. Its poses with other shapes."""
    posed, right = e.teacher["player_smpl_valid"], e.target().static

    def error(static: Tensor) -> float | None:
        relative = body.skeleton(seen._replace(static=static)).relative
        found: float | None = avg(
            (distance(relative, truth.relative).mean(-1) * 1000)[posed]
        )
        return found

    weights = e.weights().static
    wrong = ((seen.static - right) / mean.std.static).square().mean(-1)
    theirs = error(right)
    return {
        "mpjpe_mm/teacher_shape": theirs,
        "mpjpe_mm/mean_shape": error(mean.mean.static),
        SHAPE: None if own is None or theirs is None else own - theirs,
        # As the loss has it. The mean of the training data gets about 1.
        "shape_error": float(weighted(wrong, weights)) if weights.any() else None,
    }


def of_generation(
    e: Example,
    clip: Row,
    truth: Motion,
    seen: Sequence[Scene],
    body: Body,
    mean: Moments,
) -> tuple[Row, Metrics]:
    """What the steps of one generation did, and what the teacher has."""
    posed, present = e.teacher["player_smpl_valid"], present_slots(e)
    rows, orders, ordered = [], [], []
    for scene in seen:
        motion = body.skeleton(scene)
        order, _ = correspondence(motion.pelvis, truth.pelvis, posed, present)
        motion = motion.ordered(order)
        again = Scene(scene.ball, scene.players[:, order], scene.static[order])
        found = of_the_errors(e, truth, motion)
        found |= of_the_shape(e, truth, again, found["mpjpe_mm"], body, mean)
        rows.append(found | score_contacts(e, clip, truth, motion)[0])
        orders.append(order)
        ordered.append(motion)
    nothing: Metrics = dict.fromkeys(MOVES)
    made = [moves(e, truth, a, b) for a, b in pairwise(ordered[:-1])]
    steps = [a | b for a, b in zip(rows, (nothing, *made, nothing), strict=True)]
    result = dict(
        steps={key: [row[key] for row in steps] for key in MEASURES},
        whole=moves(e, truth, ordered[0], ordered[-1]),
        reordered=[False, *(a != b for a, b in pairwise(orders))],
    )
    return result, {key: rows[0][name] for key, name in OF_THE_TEACHER.items()}


class Generation(NamedTuple):
    run: Path  # the output of its job
    seen: Path  # where this job left what every step saw
    sampler: Sampler

    def files(self, part: str, file: str) -> tuple[Path, Path]:
        name = self.sampler.name
        return (
            self.run / name / part / "predictions" / file,
            self.seen / name / part / file,
        )


class Reader(NamedTuple):
    data: Views
    body: Body
    table: EventTable
    made: Mapping[str, Generation]  # with ``MAIN`` and ``GEOMETRY``
    run: Path  # the evaluation that has ``ONE``
    moments: Moments  # of the training data, as the network has them

    def rows(self) -> list[tuple[str, Row]]:
        parts = self.data.scored_rows().items()
        return [(part, row) for part, rows in parts for row in rows]

    def identity(self) -> Row:
        self.table.require(row for _, row in self.rows())
        return dict(
            event_table_sha256=self.table.sha256,
            seen_sha256={
                name: {
                    row["file"]: file_sha256(made.files(part, row["file"])[1])
                    for part, row in self.rows()
                }
                for name, made in self.made.items()
            },
        )


Steps = dict[str, dict[str, list[Row]]]  # by set and file, the errors of every step


def steps_of(directory: Path, sampler: Sampler, data: Views) -> Steps:
    """What the job itself measured."""
    result: Steps = {}
    for part, rows in data.scored_rows().items():
        views = load_json(directory / sampler.name / part / "views.json")
        result[part] = {file_of(v): v["steps"] for v in views}
        if result[part].keys() != {r["file"] for r in rows} or any(
            [s["step"] for s in steps] != [*range(1, sampler.steps + 1)]
            for steps in result[part].values()
        ):
            raise ValueError(f"{directory}: expected every step of every view")
    return result


def of_view(row: Row, part: str, reader: Reader) -> Row:
    """Every generation of a view, and how far apart the scenes are that have to be the
    same."""
    table, slots = reader.data.source.read(row), occupied(row)
    e = Example(
        row, table, reader.data.teacher.read(row, table), (), player_slots=slots
    )
    body = reader.body.skeleton
    who, truth = np.flatnonzero(slots).tolist(), body(e.target())
    clip = reader.table.clips[row["clip"]]
    scenes: dict[str, list[Scene]] = {}
    for name, made in reader.made.items():
        path, steps = made.files(part, row["file"])
        seen, scored = estimates.load(steps), load_prediction(path, row["frames"])
        if seen.slots != slots or len(seen.scenes) != COUNT:
            raise ValueError(f"{path}: other players or steps than in the estimates")
        if not same_bits(seen.scenes[-1], scored):
            raise ValueError(f"{path}: the estimates are not of this prediction")
        scenes[name] = seen.scenes
    found = {
        name: of_generation(e, clip, truth, seen, reader.body, reader.moments)
        for name, seen in scenes.items()
    }
    main, geometry = ([body(x) for x in scenes[name]] for name in (MAIN, GEOMETRY))
    one = Generation(reader.run, reader.run, ONE).files(part, row["file"])[0]
    alone = load_prediction(one, row["frames"])
    return dict(
        file=row["file"],
        set=part,
        clip=row["clip"],
        camera=row["camera"],
        frames=row["frames"],
        scores={name: result for name, (result, _) in found.items()},
        teacher=found[MAIN][1] | AS_THE_TEACHER,
        apart=[between(a, b, who) for a, b in zip(main, geometry, strict=True)],
        first=[
            between(main[0], body(alone), who)
            | dict(same_bits=same_bits(scenes[MAIN][0], alone))
        ],
        last=[between(body(x[-2]), body(x[-1]), who) for x in scenes.values()],
    )
