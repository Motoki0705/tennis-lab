"""What a person needs to judge the 3D and the 2D detections of one clip.

``inspect_meiji3`` and ``inspect_match`` read the clips of the two reconstructions in
the same form, for any number of cameras and players. The movie draws the detections as
they were found, before left and right are put in order, at the instants of the pictures
shown. The document holds the 3D on the movie's own frames, and the summary the shares
that sort the clips from bad to good. None is what a reconstruction does not have.
An earlier set of the same clips can be put next to the values.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.pipeline.contracts import ClipSource
from src.utils.geometry.rotation_conversions import matrix_to_rotation_6d
from src.utils.geometry.triangulation import PinholeCamera

from ..evaluation.body import Motion
from ..features.inputs import Row
from ..generate_dataset.inputs import (
    IMAGE_SIZE,
    STEP,
    Arrays,
    nearest_frames,
    timetable,
)
from ..generate_dataset.players import body_rotations
from ..models.state import Scene
from ..visualization.multicamera import FPS, People, View, follow
from .ball_check import HIT_PX
from .disagreement import HEIGHT, apart
from .players import Views
from .teacher import ball_arrays, between, play_intervals

# As the first camera sees them. A stands left of B for most of the clip.
SINGLES = ("near", "far")
DOUBLES = ("near-a", "near-b", "far-a", "far-b")
NAMES = {
    "near": "手前",
    "far": "奥",
    "near-a": "手前A",
    "near-b": "手前B",
    "far-a": "奥A",
    "far-b": "奥B",
}
KINDS = dict(shot="hit", bounce="bounce", net="net", unknown="unknown")
COURT = "m（原点はネットの中央の地面、x 横、y 縦、z 上）"
# A share or an error from its limit on is worth a note.
MISSING, APART, EXCHANGED, OFF_PX, MISSED_BALL = 0.2, 0.2, 0.5, 5.0, 0.3
GUESSED, NOTHING = 0.3, 0.05
# A camera that moved by more than this puts the 3D off. From SHAKEN on it is worth a
# note. Stretches less than half a second apart are one.
MOVED_PX, SHAKEN_PX, PAUSE = 2.0, 5.0, FPS // 2
# What an earlier set says about the same clip, in its document and in its summary.
EARLIER_DATA = ("joints", "body", "undecided", "swapped", "apart")
EARLIER_QUALITY = ("cover", "pose", "swapped", "dropped", "apart", "px")
# This much worse than there is worth a note: shares, and pixels as a ratio too.
LESS, MORE_APART, MORE_PX, TIMES_PX = 0.02, 0.03, 0.5, 1.25


Filmed: TypeAlias = Callable[
    [int, NDArray[np.int64], NDArray[np.float64]], NDArray[np.float64]
]


@dataclass(frozen=True)
class Clip:
    """Arrays are [player, view, frame of the view, ...] or as in the versions of
    ``players`` and ``ball3d``. An array that a reconstruction does not make is absent.
    """

    name: str  # recording-clip
    split: str | None  # None: the match has no split
    who: tuple[str, ...]  # near before far
    cameras: tuple[PinholeCamera, ...]
    source: ClipSource
    observations: tuple[Views, ...]  # one per method
    players: Arrays
    ball: Arrays
    detected: tuple[NDArray[np.floating], ...]  # [own frame, 2] of every view, or NaN
    # [own frame] of every view: annotated without seeing the ball. None: the 2D is of
    # a detector, which the 3D did not use.
    guessed: tuple[NDArray[np.bool_], ...] | None
    events: Sequence[Row]
    points: Sequence[Row]
    starts: Literal["release", "serve"]  # what ``release`` of the points holds
    placed: Arrays | None  # the bodies, or None before a version of them exists
    # ``rows`` of the players that the windows of the movie follow, if not those shown.
    followed: NDArray[np.int64] | None = None
    # Of every view: own frames, and how many pixels the picture lies off there from
    # where it is for most of the recording. None: not measured.
    motion: Sequence[tuple[NDArray[np.int64], NDArray[np.float64]]] | None = None
    # ``cameras`` to pictures, for points [n,...,2] of a view in its own frames [n].
    # None: the pictures are those of the cameras.
    filmed: Filmed | None = None
    height_share: float = HEIGHT  # of ``disagreement``, for this version of the 3D

    @property
    def shown(self) -> NDArray[np.int64]:
        """Frames of cam0 at 30 Hz: those of the inputs of the scene model."""
        count = self.players["joint_valid"].shape[1]
        table = timetable(np.arange(count, dtype=np.int64) * STEP)
        return table["frame"].astype(np.int64)


def own_frames(clip: Clip) -> NDArray[np.int64]:
    """[view, movie frame] The picture of every view nearest to cam0's instant."""
    time = clip.ball["view_frame"][0][:, clip.shown]
    last = clip.ball["view_frame"].shape[2] - 1
    result: NDArray[np.int64] = np.rint(time).astype(np.int64).clip(0, last)
    return result


def gather(
    views: Views, v: int, rows: NDArray[np.int64], seen: NDArray[np.bool_]
) -> People:
    detection, pose = views.detections[v], views.poses[v]
    index = np.where(seen, rows, 0)
    return People(
        np.where(seen[..., None], detection.boxes_xyxy[index], 0).astype(float),
        np.where(seen[..., None, None], pose.keypoints[index], 0).astype(float),
        seen,
    )


def everyone(views: Views, v: int, frames: NDArray[np.int64]) -> People:
    """Every detection, for comparing two methods."""
    offsets = views.detections[v].frame_offsets
    first, count = offsets[frames], offsets[frames + 1] - offsets[frames]
    order = np.arange(max(1, int(count.max())))
    return gather(views, v, first[:, None] + order, order < count[:, None])


def projected(
    camera: PinholeCamera, xyz: NDArray[np.floating], valid: NDArray[np.bool_]
) -> NDArray[np.float64]:
    uv, front = camera.project(np.where(valid[..., None], xyz, 0).astype(float))
    return np.where((valid & front)[..., None], uv, np.nan)


def space(
    clip: Clip, v: int, frames: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Joints and ball of the teacher in the pictures ``frames`` of view ``v``."""
    data, ball, camera = clip.players, clip.ball, clip.cameras[v]
    time = ball["view_frame"][v, 0, frames]
    players = len(clip.who)
    joints = np.full((len(frames), players, 17, 2), np.nan)
    for p in range(players):
        for j in range(17):
            use = data["joint_valid"][p, :, j]
            xyz, valid = between(data["joints"][p, :, j], time, use)
            joints[:, p, j] = projected(camera, xyz, valid)
    sampled = dict(xyz=ball["ball_3d"][v, frames], valid=ball["valid"][v, frames])
    teacher = ball_arrays(sampled, clip.points, time, False)
    uv = projected(camera, teacher["ball_3d"], teacher["ball_weight"] > 0)
    if clip.filmed is not None:
        return clip.filmed(v, frames, joints), clip.filmed(v, frames, uv)
    return joints, uv


def ascii_name(who: str) -> str:
    side, _, letter = who.partition("-")
    return f"{side} {letter.upper()}".strip()


def shown_views(clip: Clip) -> list[View]:
    result = []
    for v, frames in enumerate(own_frames(clip)):
        rows = clip.players["rows"][:, v][:, frames].T
        chosen = gather(clip.observations[0], v, rows, rows >= 0)
        people = (
            (chosen,)
            if len(clip.observations) == 1
            else tuple(everyone(o, v, frames) for o in clip.observations)
        )
        joints, ball = space(clip, v, frames)
        followed = chosen
        if clip.followed is not None:
            other = clip.followed[:, v][:, frames].T
            followed = gather(clip.observations[0], v, other, other >= 0)
        windows = tuple(
            follow(followed.boxes[:, p], followed.seen[:, p])
            for p in range(len(clip.who))
        )
        nothing: NDArray[np.bool_] = np.zeros(len(frames), np.bool_)
        result.append(
            View(
                clip.source.camera_ids[v],
                clip.source.videos[v].path,
                clip.source.size,
                frames,
                people,
                clip.detected[v][frames].astype(float),
                joints,
                ball,
                windows,
                tuple(ascii_name(w) for w in clip.who),
                nothing if clip.guessed is None else clip.guessed[v][frames],
            )
        )
    return result


def runs(flags: NDArray[np.bool_]) -> list[list[int]]:
    """[start, stop) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    stretches: list[list[int]] = edges.reshape(-1, 2).tolist()
    return stretches


def joined(stretches: list[list[int]], gap: int) -> list[list[int]]:
    """Stretches less than ``gap`` apart become one."""
    result: list[list[int]] = []
    for start, stop in stretches:
        if result and start - result[-1][1] < gap:
            result[-1][1] = stop
        else:
            result.append([start, stop])
    return result


def motion(clip: Clip) -> NDArray[np.float64] | None:
    """[view, movie frame] pixels that the camera has moved, as measured closest by."""
    if clip.motion is None:
        return None
    pairs = zip(own_frames(clip), clip.motion, strict=True)
    return np.stack([px[nearest_frames(frame, own)] for own, (frame, px) in pairs])


def moves(px: NDArray[np.float64], limit: float) -> list[tuple[int, int, int, float]]:
    """(view, start, stop, largest px) of every stretch beyond ``limit``."""
    return [
        (v, start, stop, round(float(row[start:stop].max()), 1))
        for v, row in enumerate(px)
        for start, stop in joined(runs(row > limit), PAUSE)
    ]


def position_only(clip: Clip) -> NDArray[np.bool_] | None:
    """[player, frame of cam0] The pelvis is known and the pose is not."""
    if clip.placed is None or "position_valid" not in clip.placed:
        return None
    result: NDArray[np.bool_] = clip.placed["position_valid"] & ~clip.placed["valid"]
    return result


def centimetres(xyz: NDArray[np.floating], valid: NDArray[np.bool_]) -> list[Any]:
    whole = np.rint(np.where(valid[..., None], xyz, 0) * 100).astype(int).tolist()
    return [p if ok else None for p, ok in zip(whole, valid.tolist(), strict=True)]


def joints_of(
    xyz: NDArray[np.floating], valid: NDArray[np.bool_], shown: NDArray[np.int64]
) -> list[Any]:
    """The 17 joints of every movie frame. A frame without any joint is None."""
    return [
        centimetres(xyz[f], valid[f]) if valid[f].any() else None
        for f in shown.tolist()
    ]


def in_play(points: Sequence[Row], time: NDArray[np.int64]) -> NDArray[np.bool_]:
    """``time`` in frames of cam0."""
    first, last = play_intervals(points).T
    inside = (time[:, None] >= first) & (time[:, None] <= last)
    result: NDArray[np.bool_] = inside.any(1)
    return result


def happenings(clip: Clip) -> list[Row]:
    """Everything inside the points, on the nearest movie frame."""
    marks = [(e["frame"], KINDS[e["kind"]]) for e in clip.events if e["in_point"]]
    for point in clip.points:
        release = point["release"]
        if clip.starts == "release" and release and release["frame"] is not None:
            marks.append((release["frame"], "release"))
        marks.append((point["end_frame"], "end"))
    marks.sort()
    nearest = nearest_frames(clip.shown, np.array([f for f, _ in marks], np.int64))
    return [dict(f=f, k=k) for f, (_, k) in zip(nearest.tolist(), marks, strict=True)]


def placed_joints(clip: Clip, body: Callable[[Scene], Motion]) -> Row:
    """The same 17 joints of the placed bodies."""
    placed, shown = clip.placed, clip.shown
    if placed is None:
        raise ValueError(f"{clip.name}: no version of the bodies")
    valid = placed["valid"][:, shown]
    rotations = body_rotations(
        placed["yaw"][:, shown],
        placed["global_orient"][:, shown],
        placed["body_pose"][:, shown],
        valid,
        np.eye(3, dtype=np.float32),
    )
    rotations[~valid] = np.eye(3)
    players = np.concatenate(
        [
            np.where(valid[..., None], placed["position"][:, shown], 0),
            matrix_to_rotation_6d(torch.from_numpy(rotations)).flatten(2).numpy(),
        ],
        -1,
    )
    static = np.column_stack([placed["betas"], placed["scale"]])
    motion = body(
        Scene(
            torch.zeros(len(shown), 3),
            torch.from_numpy(players.swapaxes(0, 1).astype(np.float32)),
            torch.from_numpy(static.astype(np.float32)),
        )
    )
    every: NDArray[np.int64] = np.arange(len(shown))
    return {
        w: joints_of(motion.coco[:, p], np.repeat(valid[p, :, None], 17, 1), every)
        for p, w in enumerate(clip.who)
    }


def guesses(clip: Clip) -> NDArray[np.bool_] | None:
    """[frame of cam0] The 3D ball rests on fewer than two views that saw the ball."""
    if clip.guessed is None:
        return None
    seen = []
    for v, guessed in enumerate(clip.guessed):
        known = np.isfinite(clip.detected[v]).all(1) & ~guessed
        frames = np.rint(clip.ball["view_frame"][0, v]).astype(np.int64)
        inside = (frames >= 0) & (frames < len(known))
        seen.append(inside & known[frames.clip(0, len(known) - 1)])
    result: NDArray[np.bool_] = clip.ball["valid"][0] & (np.sum(seen, 0) < 2)
    return result


def document(
    clip: Clip, body: Mapping[str, Any] | None = None, earlier: Row | None = None
) -> Row:
    """``body`` comes from ``placed_joints`` once a version of the bodies exists.
    ``earlier`` is the document of the same clip in another set."""
    data, ball, shown = clip.players, clip.ball, clip.shown
    who, guessed = list(enumerate(clip.who)), guesses(clip)
    undecided, exchanged = data.get("undecided"), data.get("exchanged")
    filled, only, moved = data.get("filled"), position_only(clip), motion(clip)
    if earlier is not None and earlier["frames"] != len(shown):
        raise ValueError(f"{clip.name}: the earlier set has other frames")
    return dict(
        frames=len(shown),
        court=COURT,
        joints={
            w: joints_of(data["joints"][p], data["joint_valid"][p], shown)
            for p, w in who
        },
        body=body,
        apart={w: runs(apart(data, p, clip.height_share)[shown]) for p, w in who},
        undecided=None
        if undecided is None
        else {w: runs(undecided[p, shown]) for p, w in who},
        swapped=None
        if exchanged is None
        else {
            w: [
                [v, *run]
                for v in range(len(clip.cameras))
                for run in runs(exchanged[p, v, shown])
            ]
            for p, w in who
        },
        # Where a skeleton that the detector or its choice had missed was put in.
        filled=None if filled is None else {w: runs(filled[p, shown]) for p, w in who},
        place=None
        if clip.placed is None or only is None
        else {
            w: centimetres(clip.placed["position"][p, shown], only[p, shown])
            for p, w in who
        },
        moved=None if moved is None else moves(moved, MOVED_PX),
        before=None if earlier is None else {k: earlier[k] for k in EARLIER_DATA},
        ball=centimetres(ball["ball_3d"][0, shown], ball["valid"][0, shown]),
        guessed=None if guessed is None else runs(guessed[shown]),
        play=runs(in_play(clip.points, shown)),
        starts=clip.starts,
        events=happenings(clip),
    )


def share(flags: NDArray[np.bool_]) -> float | None:
    return round(float(flags.mean()), 3) if flags.size else None


def median(values: NDArray[np.floating]) -> float | None:
    return round(float(np.median(values)), 1) if values.size else None


def player_quality(clip: Clip, p: int) -> Row:
    """``px``: the used 2D joints of every view against the 3D."""
    data, shown = clip.players, clip.shown
    used = data["inliers"][p] & data["joint_valid"][p]
    undecided, exchanged = data.get("undecided"), data.get("exchanged")
    filled, only = data.get("filled"), position_only(clip)
    pose = nothing = None
    if clip.placed is not None:
        pose = share(clip.placed["valid"][p, shown])
        if only is not None:
            nothing = share(~clip.placed["position_valid"][p, shown])
    return dict(
        cover=share(data["joint_valid"][p, shown].any(1)),
        pose=pose,  # with a body, which some times with joints do not have
        px=[
            median(e[u]) for e, u in zip(data["reprojection_px"][p], used, strict=True)
        ],
        apart=share(apart(data, p, clip.height_share)[shown]),
        swapped=None if exchanged is None else share(exchanged[p][:, shown].any(0)),
        dropped=None if undecided is None else share(undecided[p, shown]),
        filled=None if filled is None else share(filled[p, shown]),
        place=None if only is None else share(only[p, shown]),
        nothing=nothing,  # neither a pose nor a position
    )


def hits(clip: Clip, views: Sequence[View]) -> list[float | None]:
    """How often the detection drawn in the movie lies on the 3D ball."""
    result = []
    for view in views:
        uv = view.space_ball
        limit = HIT_PX * view.size[0] / IMAGE_SIZE[0]
        with np.errstate(invalid="ignore"):
            counted = ((uv >= 0) & (uv < view.size)).all(1)
            near = np.linalg.norm(view.ball - uv, axis=1) <= limit
        result.append(share(near[counted]))
    return result


def ball_quality(clip: Clip, views: Sequence[View]) -> Row:
    """In play only. ``px``: the annotated 2D against the 3D, in the pictures of the
    lens. ``hit`` needs a detector and ``guessed`` an annotation."""
    ball, guessed = clip.ball, guesses(clip)
    known = ball["valid"][0]
    playing = in_play(clip.points, clip.shown)
    use = known & in_play(clip.points, np.arange(len(known), dtype=np.int64))
    return dict(
        cover=share(known[clip.shown][playing]),
        px=[
            median(e[u & use])
            for e, u in zip(ball["reprojection_px"][0], ball["used"][0], strict=True)
        ],
        hit=hits(clip, views) if guessed is None else None,
        guessed=None if guessed is None else share(guessed[clip.shown][playing]),
    )


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def notes(players: Mapping[str, Row], ball: Row, cameras: Sequence[str]) -> list[str]:
    result = []
    for side, q in players.items():
        who, lost = f"{NAMES[side]}の選手", 1 - q["cover"]
        if q["nothing"] is not None:
            lost = 1 - q["pose"]
            if lost >= MISSING:
                kept = percent(q["place"])
                result.append(
                    f"{who}の姿勢が{percent(lost)}ない（うち{kept}は位置だけある）"
                )
            if q["nothing"] > NOTHING:
                result.append(
                    f"{who}の位置も姿勢もない時刻が{percent(q['nothing'])}ある"
                )
        elif lost >= MISSING:
            why = ""
            if q["dropped"] is not None:
                why = f"（左右が決まらず外した{percent(q['dropped'])}を含む）"
            result.append(f"{who}の3Dが{percent(lost)}ない{why}")
        if q["apart"] >= APART:
            result.append(
                f"{who}の3Dが{percent(q['apart'])}の時刻で映像の骨格から外れる"
            )
        if q["swapped"] is not None and q["swapped"] >= EXCHANGED:
            result.append(f"{who}の左右を{percent(q['swapped'])}の時刻で直した")
        off = [
            f"{camera} {x:.1f} px"
            for camera, x in zip(cameras, q["px"], strict=True)
            if x is not None and x >= OFF_PX
        ]
        if off:
            result.append(f"{who}の2Dと3Dのずれが大きい（{'、'.join(off)}）")
    if ball["cover"] is None:
        if ball["guessed"] is None:
            text = "ポイントの始まりが決まらず、球を正解に使っていない"
        else:
            text = "プレー中の接触がなく、球を確かめる時刻がない"
        return [*result, text]
    if 1 - ball["cover"] >= MISSING:
        result.append(f"球の3Dが{percent(1 - ball['cover'])}ない")
    if ball["guessed"] is not None and ball["guessed"] >= GUESSED:
        result.append(
            f"球の3Dの{percent(ball['guessed'])}は、球が2台以上で見えない時刻の推定"
        )
    missed = [
        f"{camera} {percent(1 - x)}"
        for camera, x in zip(cameras, ball["hit"] or [None] * len(cameras), strict=True)
        if x is not None and 1 - x >= MISSED_BALL
    ]
    if missed:
        result.append(f"球の2D検出の抜け・外れが多い（{'、'.join(missed)}）")
    return result


def shaken(px: NDArray[np.float64], cameras: Sequence[str]) -> list[str]:
    """``px`` of :func:`motion`."""
    return [
        f"{cameras[v]} が{start / FPS:.1f}〜{stop / FPS:.1f}秒に最大{most:.1f} px 動いた"
        for v, start, stop, most in moves(px, SHAKEN_PX)
    ]


def worse(
    players: Mapping[str, Row], earlier: Mapping[str, Row], cameras: Sequence[str]
) -> list[str]:
    result = []
    for side, now in players.items():
        who, old = f"{NAMES[side]}の選手", earlier[side]
        # Sets without bodies are compared by their joints.
        bodies = None not in (old["pose"], now["pose"])
        what, key = ("姿勢", "pose") if bodies else ("3D", "cover")
        if (less := old[key] - now[key]) >= LESS:
            result.append(
                f"{who}の{what}がある時刻が、前の版より{100 * less:.0f}ポイント減った"
            )
        if (more := now["apart"] - old["apart"]) >= MORE_APART:
            result.append(
                f"{who}の3Dが映像の骨格から外れる時刻が、"
                f"前の版より{100 * more:.0f}ポイント増えた"
            )
        off = [
            f"{camera} {a:.1f}→{b:.1f} px"
            for camera, a, b in zip(cameras, old["px"], now["px"], strict=True)
            if None not in (a, b) and b - a >= MORE_PX and b >= TIMES_PX * a
        ]
        if off:
            result.append(f"{who}の2Dと3Dのずれが前の版より大きい（{'、'.join(off)}）")
    return result


def badness(players: Mapping[str, Row], ball: Row) -> float:
    """Missing 3D and 3D apart from the views count fully. The worst view of the ball
    detections, or the 3D ball that no two views saw, counts by half, and repaired left
    and right by a quarter. Every side counts by its worse player, so that clips with
    two and four players have one scale."""

    def worst(value: Callable[[Row], float]) -> float:
        sides: dict[str, list[float]] = {}
        for who, q in players.items():
            sides.setdefault(who.split("-")[0], []).append(value(q))
        return sum(max(v) for v in sides.values())

    missing = worst(lambda q: 1 - q["cover"] + q["apart"]) + 1 - (ball["cover"] or 0)
    if ball["guessed"] is not None:
        lost = ball["guessed"]
    else:
        lost = max((1 - x for x in ball["hit"] or [] if x is not None), default=1)
    repaired = worst(lambda q: q["swapped"] or 0)
    return round(float(missing + lost / 2 + repaired / 4), 3)


def summary(clip: Clip, views: Sequence[View], earlier: Row | None = None) -> Row:
    """``earlier`` is the summary of the same clip in another set."""
    players = {w: player_quality(clip, p) for p, w in enumerate(clip.who)}
    ball, cameras = ball_quality(clip, views), clip.source.camera_ids
    frames, px = len(clip.shown), motion(clip)
    texts, before = notes(players, ball, cameras), None
    if px is not None:
        texts += shaken(px, cameras)
    if earlier is not None:
        before = {w: {k: earlier[w][k] for k in EARLIER_QUALITY} for w in clip.who}
        texts += worse(players, before, cameras)
    return dict(
        id=clip.name,
        rec=clip.name.split("-")[0],
        split=clip.split,
        frames=frames,
        fps=FPS,
        sec=round(frames / FPS, 1),
        cameras=list(cameras),
        **players,
        ball=ball,
        moved=None
        if px is None
        else dict(
            px=round(float(px.max()), 1), share=share((px > MOVED_PX).any(axis=0))
        ),
        before=before,
        notes=texts,
        rank=badness(players, ball),
    )
