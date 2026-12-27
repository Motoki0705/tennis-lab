"""CPU stage: a box for the pose model wherever one camera alone gives none of a player.

The box is drawn around the body that the other views show at that time. The body of the
decided times around it holds what they do not show. Nothing of the view itself takes
part, so the skeleton read there stays a new observation. ``fill_poses`` reads the boxes
on the GPU, and ``filling`` decides which skeletons stay.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from . import handedness, pose_scores
from .handedness import OTHER, TORSO
from .inputs import MeijiInputs
from .people import Videos
from .players import PLAYERS, Views, read_views, single_views, whole_shifts
from .pose_scores import JointScores, joint_scores
from .skeletons import MeijiSkeletons
from .source import SIZE

VERSION = "meiji3-fill-boxes-v1"
KNOWN = 4  # stored detections per clip that the GPU stage has to reproduce
Floats: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class BoxRule:
    """How far the body may leave the one of the decided times, and the box around it."""

    prior_m: float = 0.05  # at a decided time ...
    prior_m_per_frame: float = 0.02  # ... and more with the distance to the closest one
    prior_most_m: float = 0.8
    reprojection: float = 0.06  # torso heights, one standard deviation of a 2D joint
    robust: float = 3.0  # standard deviations at which a 2D joint begins to lose weight
    steps: int = 4
    # Left, top, right, bottom, in heights of the 17 joints.
    margin: tuple[float, float, float, float] = (0.06, 0.12, 0.12, 0.12)


RULE = BoxRule()


def bodies(
    cameras: tuple[PinholeCamera, ...],
    keypoints: Floats,
    used: NDArray[np.bool_],
    low: float,
) -> Floats:
    """[view,time,17,3] -> [time,17,3] at the ``used`` times, nan below two views."""
    views, times, joints = keypoints.shape[:3]
    seen = (keypoints[..., 2] >= low) & used[:, None]
    points = handedness.triangulate(
        cameras,
        keypoints[..., :2].reshape(views, -1, 1, 2),
        seen.reshape(views, -1),
    ).reshape(times, joints, 3)
    return np.where((seen.sum(0) >= 2)[..., None], points, np.nan)


def between(body: Floats, used: NDArray[np.bool_]) -> Floats:
    """Every joint linear between the used times that have it, constant outside."""
    result, time = np.full_like(body, np.nan), np.arange(len(body))
    for joint in range(body.shape[1]):
        at = np.flatnonzero(used & np.isfinite(body[:, joint, 0]))
        if len(at):
            for axis in range(3):
                result[:, joint, axis] = np.interp(time, at, body[at, joint, axis])
    return result


def around(used: NDArray[np.bool_]) -> NDArray[np.int64]:
    """[time,2] the closest used time before and after every time, -1 without one."""
    time, at = np.arange(len(used)), np.flatnonzero(used)
    if not len(at):
        return np.full((len(used), 2), -1, np.int64)
    before = np.searchsorted(at, time, "right") - 1
    after = np.searchsorted(at, time, "left")
    last = np.where(before >= 0, at[before], -1)
    following = np.where(after < len(at), at[np.minimum(after, len(at) - 1)], -1)
    return np.stack([last, following], 1).astype(np.int64)


def projected(camera: PinholeCamera, points: Floats) -> Floats:
    """[...,3] -> [...,2]. A joint without a position stays nan."""
    uv, _ = camera.project(np.nan_to_num(points).reshape(-1, 3))
    lost = np.isnan(points[..., :1])
    result: Floats = np.where(lost, np.nan, uv.reshape(*points.shape[:-1], 2))
    return result


def torso_height(uv: Floats) -> Floats:
    middle = uv[..., TORSO, :]
    line = middle[..., :2, :].mean(-2) - middle[..., 2:, :].mean(-2)
    result: Floats = np.linalg.norm(line, axis=-1)
    return result


def named_like(camera: PinholeCamera, keypoints: Floats, body: Floats) -> Floats:
    """[time,17,3] with the sides that lie closer to the projected ``body``."""
    target = projected(camera, body)[:, TORSO]
    other = keypoints[:, OTHER]
    near, far = (
        np.linalg.norm(k[:, TORSO, :2] - target, axis=-1).mean(1)
        for k in (keypoints, other)
    )
    return np.where((far < near)[:, None, None], other, keypoints)


def fitted(
    cameras: Sequence[PinholeCamera],
    keypoints: Floats,
    seen: NDArray[np.bool_],
    prior: Floats,
    sigma: Floats,
    rule: BoxRule,
) -> Floats:
    """[time,17,3] closest to the 2D joints ``seen`` [view,time,17] and to ``prior``.

    ``sigma`` [time] metres is the standard deviation of the prior. Gauss-Newton with a
    robust weight for every 2D joint.
    """
    points = prior.copy()
    for _ in range(rule.steps):
        normal = np.eye(3) / sigma[:, None, None, None] ** 2 * np.ones((17, 1, 1))
        slope = (points - prior) / sigma[:, None, None] ** 2
        for camera, joints, use in zip(cameras, keypoints, seen, strict=True):
            matrix = camera.matrix
            image = points @ matrix[:, :3].T + matrix[:, 3]
            depth = np.maximum(image[..., 2:], 0.1)
            uv = image[..., :2] / depth
            off = uv - joints[..., :2]
            turn = (matrix[:2, :3] - uv[..., None] * matrix[2, :3]) / depth[..., None]
            pixel = np.maximum(rule.reprojection * torso_height(joints[..., :2]), 0.5)
            far = np.linalg.norm(off, axis=-1) / pixel[:, None] / rule.robust
            weight = use / pixel[:, None] ** 2 / np.sqrt(1 + far**2)
            normal = normal + np.einsum("tj,tjab,tjac->tjbc", weight, turn, turn)
            slope = slope + np.einsum("tj,tjab,tja->tjb", weight, turn, off)
        known = np.isfinite(slope).all(-1)
        normal = np.where(known[..., None, None], normal, np.eye(3))
        step = np.linalg.solve(normal, np.nan_to_num(slope)[..., None])[..., 0]
        points = np.where(known[..., None], points - step, points)
    return points


def box_around(uv: Floats, rule: BoxRule) -> Floats:
    """[time,17,2] -> xyxy [time,4], nan where no joint has a position."""
    lost = np.isnan(uv).any(-1).all(-1)
    uv = np.where(lost[:, None, None], 0, uv)
    low, high = np.nanmin(uv, 1), np.nanmax(uv, 1)
    grow = np.asarray(rule.margin) * (high - low)[:, 1:] * np.array([-1, -1, 1, 1])
    return np.where(lost[:, None], np.nan, np.concatenate([low, high], 1) + grow)


def draw(
    views: Views, chosen: NDArray[np.int64], shift: NDArray[np.int64], rule: BoxRule
) -> Arrays:
    """Boxes at every frame of a view in which its camera alone chose nobody.

    ``chosen`` [player,view,own frame]. The names in :class:`.filling.Drawn` are the
    ones here. A body whose torso lies outside the picture gets no box.
    """
    _, scores = joint_scores(p.model_identity for p in views.poses)
    names = handedness.Rule(scores.torso)
    sides = handedness.consistent(views, chosen, shift, names)
    rows = handedness.on_reference_frames(chosen, shift)
    frames = rows.shape[-1]
    parts: list[Arrays] = []
    for player, row in enumerate(rows):
        raw, _ = handedness.torsos(views, row, names)
        exchange = sides.exchange[player][..., None, None]
        used = ~sides.undecided[player]
        body = bodies(
            views.cameras,
            np.where(exchange, raw[:, :, OTHER], raw),
            used,
            scores.torso,
        )
        prior, closest = between(body, used), around(used)
        away = np.where(closest >= 0, np.abs(closest - np.arange(frames)[:, None]), 999)
        sigma = np.minimum(
            rule.prior_m + rule.prior_m_per_frame * away.min(1), rule.prior_most_m
        )
        joints = np.stack(
            [
                named_like(camera, k, prior)
                for camera, k in zip(views.cameras, raw, strict=True)
            ]
        )
        seen = (joints[..., 2] >= scores.torso) & (row >= 0)[..., None]
        for v, camera in enumerate(views.cameras):
            own = np.arange(frames) + shift[v]
            wanted = (own >= 0) & (own < frames) & (row[v] < 0)
            others = seen & (np.arange(len(seen)) != v)[:, None, None]
            uv = projected(
                camera, fitted(views.cameras, joints, others, prior, sigma, rule)
            )
            centre = uv[:, TORSO].mean(1)
            wanted &= ((centre >= 0) & (centre < SIZE)).all(1)
            boxes = box_around(uv, rule)
            wanted &= np.isfinite(boxes).all(1) & (boxes[:, 2:] > boxes[:, :2]).all(1)
            time = np.flatnonzero(wanted)
            parts.append(
                dict(
                    player=np.full(len(time), player, np.int64),
                    view=np.full(len(time), v, np.int64),
                    frame=own[time].astype(np.int64),
                    boxes=boxes[time].astype(np.float32),
                    reference_views=others.any(-1)[:, time].T,
                    reference_frames=closest[time],
                )
            )
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def known(views: Views, count: int) -> Arrays:
    """Stored detections, spread evenly over the clip, with their stored keypoints."""
    place = np.array(
        [
            (v, i)
            for v, detection in enumerate(views.detections)
            for i in range(len(detection.boxes_xyxy))
        ]
    )
    place = place[np.linspace(0, len(place) - 1, count).astype(np.int64)]
    frames: list[NDArray[np.int64]] = [
        np.repeat(np.arange(len(d.frame_offsets) - 1), np.diff(d.frame_offsets))
        for d in views.detections
    ]
    return dict(
        known_view=place[:, 0].astype(np.int64),
        known_frame=np.array([frames[v][i] for v, i in place], np.int64),
        known_boxes=np.stack([views.detections[v].boxes_xyxy[i] for v, i in place]),
        known_keypoints=np.stack([views.poses[v].keypoints[i] for v, i in place]),
    )


def build(
    videos: Videos,
    stores: Path,
    balls: Path,
    inputs: MeijiInputs,
    skeletons: MeijiSkeletons,
    names: Sequence[str],
    output: Path,
) -> None:
    rows: list[dict[str, Any]] = []
    used: dict[tuple[str, str], JointScores] = {}
    with publish(output) as pending:
        for name in names:
            views, digest = read_views(
                stores / name, videos.source(name), videos.cameras(name)
            )
            with np.load(balls / f"{name}.npz", allow_pickle=False) as ball:
                shift = whole_shifts(ball["view_frame"][0])
            model, scores = joint_scores(p.model_identity for p in views.poses)
            used |= {(model, p.preprocessing_identity): scores for p in views.poses}
            drawn = draw(views, single_views(inputs, skeletons, views), shift, RULE)
            path = pending / f"{name}.npz"
            np.savez(path, allow_pickle=False, **drawn, **known(views, KNOWN))
            count = [int((drawn["player"] == p).sum()) for p in range(PLAYERS)]
            rows.append(
                dict(
                    clip=name,
                    sha256=file_sha256(path),
                    observations_sha256=digest,
                    drawn=count,
                )
            )
            print(name, f"drawn={count}", flush=True)
        if len(used) != 1:
            raise ValueError("Expected one pose model and one crop for all the clips")
        (((model, crop), scores),) = used.items()
        save_json(
            dict(
                version=VERSION,
                videos_sha256=videos.sha256,
                balls_sha256=file_sha256(balls / "manifest.json"),
                skeletons_sha256=skeletons.sha256,
                model_identity=model,
                preprocessing_identity=crop,
                joint_scores=asdict(scores),
                left_right_rule=asdict(handedness.Rule(scores.torso)),
                box_rule=asdict(RULE),
                code_sha256=[
                    file_sha256(Path(str(f)))
                    for f in (__file__, handedness.__file__, pose_scores.__file__)
                ],
                clips=rows,
            ),
            pending / "manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("videos", "inputs", "stores", "skeletons", "balls", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--videos-sha256", required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    videos = Videos(args.videos, args.videos_sha256)
    source = MeijiInputs(args.inputs)
    digest = file_sha256(args.skeletons / "manifest.json")
    build(
        videos,
        args.stores,
        args.balls,
        source,
        MeijiSkeletons(source, args.skeletons, digest),
        videos.names(trial=args.trial),
        args.output,
    )


if __name__ == "__main__":
    main()
