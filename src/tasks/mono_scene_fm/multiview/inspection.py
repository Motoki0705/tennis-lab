"""What a person needs to judge the 3D and the 2D detections of one clip.

The movie draws the detections as they were found, before left and right are put in
order, at the instants of the pictures shown. The document holds the 3D on the movie's
own frames, and the summary the shares that sort the clips from bad to good.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.tennis_scene.pipeline.contracts import ClipSource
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
from ..models.state import Scene
from ..visualization.multicamera import FPS, People, View, follow
from .ball2d import identity, load_view
from .ball_check import HIT_PX
from .disagreement import apart
from .inputs import MeijiInputs
from .people import Videos
from .players import PLAYERS, Views, load_tracked, read_views
from .source import CAMERAS, SIZE
from .teacher import (
    ball_arrays,
    between,
    play_intervals,
    player_arrays,
    verified,
)

SIDES = ("near", "far")  # as cam0 sees them: the players at -Y and +Y
NAMES = dict(near="手前", far="奥")
VALIDATION = ("video_002",)
KINDS = dict(shot="hit", bounce="bounce", net="net")
COURT = "m（原点はネットの中央の地面、x 横、y 縦、z 上）"
# A share or an error from its limit on is worth a note.
MISSING, APART, EXCHANGED, OFF_PX, MISSED_BALL = 0.2, 0.2, 0.5, 5.0, 0.3


@dataclass(frozen=True)
class Versions:
    """The versions shown. ``other`` is a second version of the observations."""

    videos: Videos
    inputs: MeijiInputs
    players: Path
    observations: Path
    ball2d: Path  # every frame, from ``ball2d detect``
    ball3d: Path
    events: Mapping[str, Sequence[Row]]
    points: Sequence[Row]
    other: Path | None = None

    @property
    def names(self) -> list[str]:
        raw = (self.players / "manifest.json").read_bytes()
        return [r["clip"] for r in json_object(raw, "players")["clips"]]

    @property
    def label(self) -> str:
        digest: str = file_sha256(self.players / "manifest.json")
        return f"{self.players.parent.name}-{digest[:8]}"


@dataclass(frozen=True)
class Clip:
    name: str
    cameras: tuple[PinholeCamera, ...]
    source: ClipSource
    observations: tuple[Views, ...]  # one per method
    players: Arrays
    ball: Arrays
    detected: tuple[NDArray[np.floating], ...]  # [own frame, 4] of every view
    events: Sequence[Row]
    points: Sequence[Row]

    @property
    def shown(self) -> NDArray[np.int64]:
        """Frames of cam0 at 30 Hz: those of the inputs of the scene model."""
        count = self.players["undecided"].shape[1]
        table = timetable(np.arange(count, dtype=np.int64) * STEP)
        return table["frame"].astype(np.int64)


def read(versions: Versions, name: str) -> Clip:
    source, cameras = versions.videos.source(name), versions.videos.cameras(name)
    stores = [versions.observations, versions.other]
    tracks, _ = verified(versions.ball3d)
    with np.load(tracks[name].verify(), allow_pickle=False) as data:
        ball = dict(data)
    rows = {r["camera"]: r for r in versions.inputs.rows if r["clip"] == name}
    detected = []
    for camera in CAMERAS:
        row = rows[camera]
        meta = identity(row, versions.inputs.manifest_sha)
        raw = load_view(versions.ball2d / row["file"], meta, row["num_frames"])
        detected.append(raw["a1024_dp"])
    players = load_tracked(versions.players, name)
    if (players["joint_valid"].any(-1) & players["undecided"]).any():
        raise ValueError(f"{name}: 3D joints at times without a decided left and right")
    return Clip(
        name,
        cameras,
        source,
        tuple(read_views(s / name, source, cameras)[0] for s in stores if s),
        players,
        ball,
        tuple(detected),
        versions.events[name.replace("-", "/", 1)],
        [p for p in versions.points if p["clip"].replace("/", "-") == name],
    )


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
    joints = np.full((len(frames), PLAYERS, 17, 2), np.nan)
    for p in range(PLAYERS):
        for j in range(17):
            use = data["joint_valid"][p, :, j]
            xyz, valid = between(data["joints"][p, :, j], time, use)
            joints[:, p, j] = projected(camera, xyz, valid)
    sampled = dict(xyz=ball["ball_3d"][v, frames], valid=ball["valid"][v, frames])
    teacher = ball_arrays(sampled, clip.points, time, False)
    return joints, projected(camera, teacher["ball_3d"], teacher["ball_weight"] > 0)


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
        found = clip.detected[v][frames]
        joints, ball = space(clip, v, frames)
        windows = tuple(
            follow(chosen.boxes[:, p], chosen.seen[:, p]) for p in range(PLAYERS)
        )
        result.append(
            View(
                CAMERAS[v],
                clip.source.videos[v].path,
                SIZE,
                frames,
                people,
                np.where(found[:, 3:] > 0, found[:, :2], np.nan).astype(float),
                joints,
                ball,
                windows,
            )
        )
    return result


def runs(flags: NDArray[np.bool_]) -> list[list[int]]:
    """[start, stop) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    stretches: list[list[int]] = edges.reshape(-1, 2).tolist()
    return stretches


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
        if release and release["frame"] is not None:
            marks.append((release["frame"], "release"))
        marks.append((point["end_frame"], "end"))
    marks.sort()
    nearest = nearest_frames(clip.shown, np.array([f for f, _ in marks], np.int64))
    return [dict(f=f, k=k) for f, (_, k) in zip(nearest.tolist(), marks, strict=True)]


def placed_joints(
    placed: Arrays, body: Callable[[Scene], Motion], shown: NDArray[np.int64]
) -> Row:
    """The same 17 joints of the placed bodies, from a file of ``placement``."""
    arrays = player_arrays(placed, shown.astype(float), 0, False)
    frames = len(shown)
    players = np.concatenate(
        [
            arrays["player_position"],
            arrays["root_6d"],
            arrays["body_6d"].reshape(frames, PLAYERS, -1),
        ],
        -1,
    )
    static = np.column_stack([arrays["smpl_betas"], arrays["scale"]])
    motion = body(
        Scene(
            torch.zeros(frames, 3), torch.from_numpy(players), torch.from_numpy(static)
        )
    )
    seen = np.repeat(arrays["player_smpl_valid"][..., None], 17, -1)
    every: NDArray[np.int64] = np.arange(frames)
    return {
        side: joints_of(motion.coco[:, p], seen[:, p], every)
        for p, side in enumerate(SIDES)
    }


def document(clip: Clip, body: Mapping[str, Any] | None = None) -> Row:
    """``body`` comes from ``placed_joints`` once a version of the bodies exists."""
    data, ball, shown = clip.players, clip.ball, clip.shown
    sides = list(enumerate(SIDES))
    return dict(
        frames=len(shown),
        court=COURT,
        joints={
            side: joints_of(data["joints"][p], data["joint_valid"][p], shown)
            for p, side in sides
        },
        body=body,
        apart={side: runs(apart(data, p)[shown]) for p, side in sides},
        undecided={side: runs(data["undecided"][p, shown]) for p, side in sides},
        swapped={
            side: [
                [v, *run]
                for v in range(len(CAMERAS))
                for run in runs(data["exchanged"][p, v, shown])
            ]
            for p, side in sides
        },
        ball=centimetres(ball["ball_3d"][0, shown], ball["valid"][0, shown]),
        play=runs(in_play(clip.points, shown)),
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
    return dict(
        cover=share(data["joint_valid"][p, shown].any(1)),
        px=[
            median(e[u]) for e, u in zip(data["reprojection_px"][p], used, strict=True)
        ],
        apart=share(apart(data, p)[shown]),
        swapped=share(data["exchanged"][p][:, shown].any(0)),
        dropped=share(data["undecided"][p, shown]),
    )


def ball_quality(clip: Clip, views: Sequence[View]) -> Row:
    """In play only. ``px``: the annotated 2D against the 3D, in the pictures of the
    lens. ``hit``: how often the detection drawn in the movie lies on the 3D ball."""
    ball = clip.ball
    known = ball["valid"][0]
    use = known & in_play(clip.points, np.arange(len(known), dtype=np.int64))
    limit = HIT_PX * SIZE[0] / IMAGE_SIZE[0]
    hit = []
    for view in views:
        uv = view.space_ball
        with np.errstate(invalid="ignore"):
            counted = ((uv >= 0) & (uv < SIZE)).all(1)
            near = np.linalg.norm(view.ball - uv, axis=1) <= limit
        hit.append(share(near[counted]))
    return dict(
        cover=share(known[clip.shown][in_play(clip.points, clip.shown)]),
        px=[
            median(e[u & use])
            for e, u in zip(ball["reprojection_px"][0], ball["used"][0], strict=True)
        ],
        hit=hit,
    )


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def notes(players: Mapping[str, Row], ball: Row) -> list[str]:
    result = []
    for side, q in players.items():
        who, lost = f"{NAMES[side]}の選手", 1 - q["cover"]
        if lost >= MISSING:
            why = f"左右が決まらず外した{percent(q['dropped'])}を含む"
            result.append(f"{who}の3Dが{percent(lost)}ない（{why}）")
        if q["apart"] >= APART:
            result.append(
                f"{who}の3Dが{percent(q['apart'])}の時刻で映像の骨格から外れる"
            )
        if q["swapped"] >= EXCHANGED:
            result.append(f"{who}の左右を{percent(q['swapped'])}の時刻で直した")
        off = [
            f"{camera} {x:.1f} px"
            for camera, x in zip(CAMERAS, q["px"], strict=True)
            if x is not None and x >= OFF_PX
        ]
        if off:
            result.append(f"{who}の2Dと3Dのずれが大きい（{'、'.join(off)}）")
    if ball["cover"] is None:
        return [*result, "ポイントの始まりが決まらず、球を正解に使っていない"]
    if 1 - ball["cover"] >= MISSING:
        result.append(f"球の3Dが{percent(1 - ball['cover'])}ない")
    missed = [
        f"{camera} {percent(1 - x)}"
        for camera, x in zip(CAMERAS, ball["hit"], strict=True)
        if x is not None and 1 - x >= MISSED_BALL
    ]
    if missed:
        result.append(f"球の2D検出の抜け・外れが多い（{'、'.join(missed)}）")
    return result


def badness(players: Mapping[str, Row], ball: Row) -> float:
    """Missing 3D and 3D apart from the views count fully, the worst view of the ball
    detections by half and repaired left and right by a quarter."""
    missing = sum(1 - q["cover"] + q["apart"] for q in players.values())
    missing += 1 - (ball["cover"] or 0)
    lost = max((1 - x for x in ball["hit"] if x is not None), default=1)
    repaired = sum(q["swapped"] for q in players.values())
    return round(float(missing + lost / 2 + repaired / 4), 3)


def summary(clip: Clip, views: Sequence[View]) -> Row:
    players = {side: player_quality(clip, p) for p, side in enumerate(SIDES)}
    ball = ball_quality(clip, views)
    recording, frames = clip.name.split("-")[0], len(clip.shown)
    return dict(
        id=clip.name,
        rec=recording,
        split="val" if recording in VALIDATION else "train",
        frames=frames,
        fps=FPS,
        sec=round(frames / FPS, 1),
        **players,
        ball=ball,
        notes=notes(players, ball),
        rank=badness(players, ball),
    )
