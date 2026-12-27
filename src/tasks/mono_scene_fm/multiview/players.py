"""CPU stage: which detection is which player, and their 3D joints on cam0's clock.

The cameras are offset by fractions of a frame. The first pass pairs the
nearest whole frames and only decides the identities. The second pass interpolates
each player's own 2D joints to the instant of cam0 and triangulates again with the
same functions. A missing detection is never bridged.

Where one camera alone gives no skeleton of a player, ``filling`` adds one that the other
views support. A time without a decided left and right has no joints, but the middles of
the hips and shoulders stay.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import permutations
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig, pose_boxes
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.multiview_pose.inputs import PoseInputs
from src.tennis_scene.multiview_pose.reconstruct import DEFAULT_CONFIG, reconstruct
from src.tennis_scene.multiview_scene.inputs import (
    PlayerInputs,
    assemble_players,
    read_payload,
)
from src.tennis_scene.multiview_tracking.reassignment import ReprojectionViews
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.tracking import track
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodySelection,
    BodyViewSelectionInput,
    BodyViewSelectionModule,
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.types import BodyRecoveryRequest
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CameraGeometryResult,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.observation_types import (
    ObjectObservations,
    group_observations,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..generate_dataset.dataset import publish
from . import filling, handedness, middles, pose_scores, rejoin
from .inputs import MeijiInputs
from .people import ClipVideos, Videos
from .pose_scores import JointScores, joint_scores
from .rejoin import Join
from .skeletons import MeijiSkeletons, by_player
from .source import CAMERAS, FPS

VERSION = "meiji3-players-v5"
PER_SIDE = (1, 1)  # players of Meiji-3 on the -Y and on the +Y side, in this order
PLAYERS = sum(PER_SIDE)
CROPS = FeatureConfig(bbox_enlarge=1.2)
DISPUTED = 0.05  # share of a player's frames in which the two passes may disagree
# Sampled frames of a clip, 137 s. GVHMR reads a body in one piece, and this is the length
# of its table of positions. It keeps out a whole recording. It does not save memory. The
# engine of a match build ends earlier, where ``match_poses`` stops.
MAX_FRAMES = 4096
Rows: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True)
class Views:
    """Detector rows of one clip. Every view keeps its own frame axis."""

    source: ClipSource
    cameras: tuple[PinholeCamera, ...]
    detections: tuple[PersonDetectionOutput, ...]
    poses: tuple[PersonPoseFeaturesOutput, ...]


@dataclass(frozen=True)
class Tracked:
    """``people`` is on cam0's clock, ``rows`` [player,view,frame] on each view's own.

    ``order`` leads from a player of ``rows`` to its place in ``people``.
    ``sides`` holds the keypoints with consistent left and right. ``untold``
    [player,view,frame] is on the clock of ``rows``: the names of these keypoints are not
    certain, and the body model gets the picture without them.

    The rest is on cam0's clock. ``undecided`` [player,frame] has no joints, and
    ``folded`` are those of its times that had joints which no body can have. ``filled``
    [player,frame] reads a skeleton that ``added`` put in. ``disputed``, on the clock of
    ``rows``, are the detections that went to two players, so that nobody has them.
    """

    people: PlayerInputs
    order: list[int]
    rows: Rows
    sides: handedness.Consistent
    untold: NDArray[np.bool_]
    undecided: NDArray[np.bool_]
    folded: NDArray[np.bool_]
    middles: tuple[middles.Middles, ...]
    added: filling.Filled | None
    filled: NDArray[np.bool_]
    disputed: NDArray[np.bool_]
    pose_model: str
    scores: JointScores


def read_views(
    store: Path, source: ClipSource, cameras: tuple[PinholeCamera, ...]
) -> tuple[Views, str]:
    index = store / "scene.json"
    reader = StoreReader(index)
    recorded = {v["camera_id"]: v["sha256"] for v in reader.source["videos"]}
    if recorded != {v.camera_id: v.sha256 for v in source.videos}:
        raise ValueError(f"{source.clip_id}: observations of other videos")
    detections, poses = [], []
    for camera in source.camera_ids:
        detections.append(
            read_payload(
                reader,
                f"person_detection/{camera}",
                "person_detections",
                2,
                PersonDetectionOutput,
            )
        )
        poses.append(
            read_payload(
                reader,
                f"person_pose_features/{camera}",
                "person_pose_features",
                2,
                PersonPoseFeaturesOutput,
            )
        )
    return Views(source, cameras, tuple(detections), tuple(poses)), file_sha256(index)


def single_views(source: MeijiInputs, skeletons: MeijiSkeletons, views: Views) -> Rows:
    """The player that each camera alone chose, [player,view,own frame]."""
    rows = {r["camera"]: r for r in source.rows if r["clip"] == views.source.clip_id}
    result = np.full((PLAYERS, len(CAMERAS), views.source.num_frames), -1, np.int64)
    for v, camera in enumerate(CAMERAS):
        table = source.read(rows[camera])
        chosen = skeletons.arrays(rows[camera], table)["rows"]
        detection = views.detections[v]
        for player, found in enumerate(by_player(chosen, bool(table["half_turn"]))):
            result[player, v] = handedness.every_frame(
                found, table["frame"], detection.frame_offsets, detection.boxes_xyxy
            )
    return result


def whole_shifts(view_frame: NDArray[np.float64]) -> Rows:
    """[view,frame] whole frames from cam0's clock to each view's.

    ``view_frame`` [view,frame] is the position in each view at every frame of cam0. The
    shift is one number per view. Where a view repeats a picture, its position jumps by
    a frame, and another number begins.
    """
    shift: Rows = np.empty(view_frame.shape, np.int64)
    for own, result in zip(view_frame, shift, strict=True):
        delta = own - np.arange(len(own))
        starts = np.flatnonzero(np.diff(delta) > 0.5) + 1
        for part in np.split(np.arange(len(own)), starts):
            result[part] = np.rint(np.median(delta[part]))
            if np.abs(delta[part] - result[part]).max() > 0.75:
                raise ValueError("The views drift by more than one frame in the clip")
    return shift


def tracked(
    source: ClipSource,
    cameras: tuple[PinholeCamera, ...],
    detections: tuple[PersonDetectionOutput, ...],
    poses: tuple[PersonPoseFeaturesOutput, ...],
    per_side: tuple[int, int],
    join: Join | None = None,
) -> PlayerInputs:
    """The 3D candidates, tracking and selection of match_001.

    ``per_side`` are the players at y < 0 and y > 0, one or two each. ``join`` may
    continue the chosen players with tracks that were left out.
    """
    model, scores = joint_scores(p.model_identity for p in poses)
    candidates = reconstruct(
        PoseInputs(source, cameras, detections, poses),
        replace(
            DEFAULT_CONFIG,
            min_joint_score=scores.torso,
            strong_joint_score=scores.strong,
        ),
    )
    tracks = track(
        candidates,
        fps=FPS,
        config=TrackingConfig(players_per_side=per_side),
        views=ReprojectionViews(
            cameras,
            tuple(d.boxes_xyxy for d in detections),
            tuple(p.keypoints for p in poses),
            model,
        ),
    )
    if join is not None:
        tracks = join(tracks, detections)
    people = assemble_players(
        source,
        tracks,
        candidates,
        detections,
        poses,
        players_per_side=per_side,
        threshold=scores.joint,
        crops=CROPS,
    )
    if sorted(people.sides) != [-1] * per_side[0] + [1] * per_side[1]:
        raise ValueError(f"{source.clip_id}: expected {per_side} players per side")
    return people


def player_order(people: PlayerInputs) -> list[int]:
    """Those of the -Y side first. Within a side, as the tracking counts them."""
    return sorted(range(len(people.sides)), key=lambda i: people.sides[i])


def same_players(rows: Rows, like: Rows, per_side: tuple[int, int]) -> list[int]:
    """The place in ``rows`` of every player of ``like``, by the detections they share.

    Two matches of the views may count the players of one side in different orders.
    """
    side: Rows = np.repeat((-1, 1), per_side)
    shared = ((rows[:, None] == like) & (like >= 0)).sum((2, 3))
    orders = [
        list(order)
        for order in permutations(range(len(side)))
        if (side[list(order)] == side).all()
    ]
    count = [int(shared[order, np.arange(len(side))].sum()) for order in orders]
    if count.count(max(count)) > 1:
        raise ValueError("The players of one side cannot be told apart")
    return orders[count.index(max(count))]


def _table(
    template: PersonPoseFeaturesOutput,
    offsets: Rows,
    boxes: NDArray[np.float32],
    confidence: NDArray[np.float32],
    keypoints: NDArray[np.float32],
) -> tuple[PersonDetectionOutput, PersonPoseFeaturesOutput]:
    rows: Rows = np.arange(len(boxes), dtype=np.int64)
    camera = template.camera_id
    return (
        PersonDetectionOutput(camera, offsets, boxes, confidence, rows),
        PersonPoseFeaturesOutput(
            camera,
            offsets,
            rows,
            keypoints,
            template.model_identity,
            template.preprocessing_identity,
        ),
    )


def identify(
    views: Views,
    view_frame: NDArray[np.float64],
    per_side: tuple[int, int],
    join: Join | None = None,
    like: Rows | None = None,
    *,
    evidence: Rows | None = None,
) -> Rows:
    """First pass. Returns detector rows [player,view,own frame], -1 when absent.

    The players come in the order of ``like``, of an earlier match of the same views.
    ``evidence`` is the part of ``like`` that a match with a ``join`` gave. Tracks are
    joined as in it again.
    """
    frames = views.source.num_frames
    shift = whole_shifts(view_frame)
    tables, taken = [], []
    for s, detection, pose in zip(shift, views.detections, views.poses, strict=True):
        own = np.arange(frames) + s
        inside = (own >= 0) & (own < frames)
        first = np.where(inside, own, 0)
        ends = detection.frame_offsets[np.stack([first, first + inside], 1)]
        offsets = np.r_[0, np.cumsum(ends[:, 1] - ends[:, 0])].astype(np.int64)
        use = np.concatenate([np.arange(a, b) for a, b in ends]).astype(np.int64)
        taken.append(use)
        tables.append(
            _table(
                pose,
                offsets,
                detection.boxes_xyxy[use],
                detection.confidence[use],
                pose.keypoints[use],
            )
        )
    detections, poses = zip(*tables, strict=True)
    if evidence is not None:
        if like is None or join is not None:
            raise ValueError("Expected the match to follow, and no other join")
        owners, proof = (
            [
                owner[use]
                for owner, use in zip(owners_of(views, own), taken, strict=True)
            ]
            for own in (like, evidence)
        )
        join = rejoin.of_owners(owners, FPS, proof)
    people = tracked(views.source, views.cameras, detections, poses, per_side, join)
    result: Rows = np.full((sum(per_side), len(shift), frames), -1, np.int64)
    for player, index in enumerate(player_order(people)):
        for v, use in enumerate(taken):
            found = people.source_rows[index, v]
            t = np.flatnonzero(found >= 0)
            result[player, v, t + shift[v, t]] = use[found[t]]
    if like is None:
        return result
    ordered: Rows = result[same_players(result, like, per_side)]
    return ordered


def on_own_clocks(undecided: NDArray[np.bool_], shift: Rows) -> NDArray[np.bool_]:
    """[player, frame of cam0] -> [player,view,own frame], as :func:`whole_shifts`.

    An own frame that no frame of cam0 reads, where a view repeats a picture, is like
    the one after it.
    """
    frames = undecided.shape[1]
    result: NDArray[np.bool_] = np.zeros((len(undecided), *shift.shape), np.bool_)
    time: Rows = np.arange(frames, dtype=np.int64)
    for v, own in enumerate(time + shift):
        base: Rows = np.searchsorted(own, time)
        inside = (time >= shift[v, 0]) & (base < frames)
        result[:, v, inside] = undecided[:, base[inside]]
    return result


def at_instants(
    rows: Rows, values: NDArray[np.float32], time: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Linear between two neighbouring frames of one player. No other gap is crossed."""
    low = np.floor(time).astype(np.int64)
    high = np.ceil(time).astype(np.int64)
    valid = (low >= 0) & (high < len(rows))
    a, b = (rows[np.clip(i, 0, len(rows) - 1)] for i in (low, high))
    valid &= (a >= 0) & (b >= 0)
    weight = (time - low).reshape(-1, *[1] * (values.ndim - 1))
    result = (1 - weight) * values[a] + weight * values[b]
    return np.where(valid.reshape(weight.shape), result, 0), valid


def reading(
    marked: NDArray[np.bool_], view_frame: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """[player,view,own frame] -> [player,view,frame of cam0]: reads a marked detection."""
    low, high = (
        np.clip(f(view_frame).astype(np.int64), 0, marked.shape[-1] - 1)
        for f in (np.floor, np.ceil)
    )
    view = np.arange(len(view_frame))[:, None]
    result: NDArray[np.bool_] = marked[:, view, low] | marked[:, view, high]
    return result


def on_own_frames(
    marked: NDArray[np.bool_], view_frame: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """[player,view,frame of cam0] -> [player,view,own frame]: the detections read."""
    result: NDArray[np.bool_] = np.zeros_like(marked)
    player, view, frame = np.nonzero(marked)
    for f in (np.floor, np.ceil):
        own = f(view_frame[view, frame]).astype(np.int64)
        result[player, view, own] = True
    return result


def joints_at(
    rows: Rows, keypoints: NDArray[np.float32], time: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """[frame,17,3] at the instants, only as certain as the weaker observation."""
    points, valid = at_instants(rows, keypoints, time)
    low, high = (
        keypoints[rows[np.clip(f(time).astype(np.int64), 0, len(rows) - 1)], :, 2]
        for f in (np.floor, np.ceil)
    )
    points[..., 2] = np.where(valid[:, None], np.minimum(low, high), 0)
    return points, valid


def synchronize(
    views: Views,
    rows: Rows,
    view_frame: NDArray[np.float64],
    use: NDArray[np.bool_],
) -> tuple[
    tuple[PersonDetectionOutput, ...], tuple[PersonPoseFeaturesOutput, ...], list[Rows]
]:
    """Detections of the players only, at the instants of cam0's frames.

    ``use`` [player,view,frame] marks those to triangulate.
    """
    detections, poses, owners = [], [], []
    for v, (detection, pose) in enumerate(
        zip(views.detections, views.poses, strict=True)
    ):
        boxes, points = [], []
        for own in rows[:, v]:
            time = view_frame[v]
            boxes.append(at_instants(own, detection.boxes_xyxy, time)[0])
            points.append(joints_at(own, pose.keypoints, time)[0])
        mask = use[:, v].T  # frame, player
        frame, owner = np.nonzero(mask)
        offsets = np.r_[0, np.cumsum(mask.sum(1))].astype(np.int64)
        d, p = _table(
            pose,
            offsets,
            np.stack(boxes, 1)[frame, owner].astype(np.float32),
            np.ones(len(frame), np.float32),
            np.stack(points, 1)[frame, owner].astype(np.float32),
        )
        detections.append(d)
        poses.append(p)
        owners.append(owner.astype(np.int64))
    return tuple(detections), tuple(poses), owners


def owners_of(views: Views, rows: Rows) -> list[Rows]:
    """[view][detection] the player in ``rows`` [player,view,own frame], or -1."""
    owners: list[Rows] = []
    for v, detection in enumerate(views.detections):
        owner: Rows = np.full(len(detection.boxes_xyxy), -1, np.int64)
        for player, own in enumerate(rows[:, v]):
            owner[own[own >= 0]] = player
        owners.append(owner)
    return owners


def by_owner(
    people: PlayerInputs, owners: Sequence[Rows]
) -> tuple[list[int], NDArray[np.bool_]]:
    """The place in ``people`` of every player that ``owners`` [view][row] names, and
    the detections [player,view,frame] of ``owners`` that went to somebody else.

    That happens where two players cover each other in one picture. More of it means
    that two players were exchanged, and nothing here can tell who is who.
    """
    count = len(people.source_rows)
    taken: NDArray[np.bool_] = np.zeros(people.source_rows.shape, np.bool_)
    names = []
    for rows in people.source_rows:
        owner: Rows = np.full(rows.shape, -1, np.int64)
        for own, r, of in zip(owners, rows, owner, strict=True):
            of[r >= 0] = own[r[r >= 0]]
        seen = owner >= 0
        name = int(np.bincount(owner[seen], minlength=count).argmax())
        other = seen & (owner != name)
        if other.any(0).sum() > DISPUTED * seen.any(0).sum():
            raise ValueError("The two passes disagree")
        view, frame = np.nonzero(other)
        taken[owner[view, frame], view, frame] = True
        names.append(name)
    if sorted(names) != list(range(count)):
        raise ValueError("The two passes disagree")
    return [names.index(player) for player in range(count)], taken


def without(
    people: PlayerInputs, order: list[int], undecided: NDArray[np.bool_]
) -> PlayerInputs:
    """No joint and no view at the undecided [player,frame]."""
    lost = np.empty_like(undecided)
    lost[order] = undecided
    skeleton = replace(
        people.skeleton,
        valid=people.skeleton.valid & ~lost[:, :, None],
        inliers=people.skeleton.inliers & ~lost[:, None, :, None],
    )
    raw = replace(people.raw, observed=people.raw.observed & ~lost.T)
    return replace(people, raw=raw, skeleton=skeleton)


def locate(
    views: Views,
    chosen: Rows,
    view_frame: NDArray[np.float64],
    per_side: tuple[int, int],
    *,
    fills: filling.Drawn | None,
    continued: bool = False,
) -> Tracked:
    """``chosen`` only tells which detections to compare for left and right, and the
    order of the players of one side.

    ``fills`` are the skeletons that the pose model read in drawn boxes. Without them
    nothing is added, not even what the match of the views finds. ``continued`` is for
    ``chosen`` made with a ``join`` of :func:`identify`. Every match here follows it:
    the boxes that are added would hide the way on which a camera leads over. They are no
    evidence of a player themselves. One that was drawn may show somebody else.
    """
    shift = whole_shifts(view_frame)
    model, scores = joint_scores(p.model_identity for p in views.poses)
    rule = handedness.Rule(scores.torso)
    match = partial(identify, view_frame=view_frame, per_side=per_side)
    evidence = chosen if continued else None
    added = None
    if fills is not None:
        # One more match of the views, only to see what each camera alone left out.
        first = handedness.consistent(views, chosen, shift, rule)
        matched = match(first.views, like=chosen, evidence=evidence)
        added = filling.complete(
            views, chosen, matched, fills, shift, rule, filling.RULE
        )
        views, chosen = added.extended.views, added.rows
        if continued:
            evidence = np.where(added.source == filling.Source.DETECTED, chosen, -1)
    sides = handedness.consistent(views, chosen, shift, rule)
    views = sides.views
    rows = match(views, like=chosen, evidence=evidence)
    disputed = np.zeros_like(rows, np.bool_)
    while True:
        result = _second_pass(
            views, rows, sides, view_frame, scores, per_side, continued
        )
        order, taken = by_owner(result.people, result.owners)
        if not taken.any():
            break
        # The two passes give such a detection to different players. Nobody keeps it.
        disputed |= (rows >= 0) & on_own_frames(taken, view_frame)
        rows = np.where(disputed, -1, rows)
    skeleton = result.people.skeleton
    # No body stands like that, so the names of this time are wrong in some view.
    folded = ~result.undecided & handedness.folded(
        skeleton.positions[order], skeleton.valid[order]
    )
    undecided = result.undecided | folded
    filled = np.zeros_like(undecided)
    if added is not None:
        put = (added.source > 0) | (filling.origin(rows, added)[2] > 0)
        filled = np.any(reading(put, view_frame), axis=1)
    return Tracked(
        without(result.people, order, undecided),
        order,
        rows,
        sides,
        result.untold,
        undecided,
        folded,
        result.middles,
        added,
        filled,
        disputed,
        model,
        scores,
    )


@dataclass(frozen=True)
class _Second:
    people: PlayerInputs
    owners: list[Rows]
    middles: tuple[middles.Middles, ...]
    undecided: NDArray[np.bool_]
    untold: NDArray[np.bool_]


def _second_pass(
    views: Views,
    rows: Rows,
    sides: handedness.Consistent,
    view_frame: NDArray[np.float64],
    scores: JointScores,
    per_side: tuple[int, int],
    continued: bool,
) -> _Second:
    """The players of ``rows`` alone, at the instants of cam0's frames."""
    at = [
        [
            joints_at(own, pose.keypoints, time)
            for own, pose, time in zip(player, views.poses, view_frame, strict=True)
        ]
        for player in rows
    ]
    present = np.stack([[valid for _, valid in player] for player in at])
    centres = tuple(
        middles.middles(
            views.cameras,
            np.stack([points[..., :2] for points, _ in player]),
            np.stack([points[..., 2] for points, _ in player]),
            min_score=scores.torso,
        )
        for player in at
    )
    # One view lies off the others: the names were compared with that skeleton too.
    lost = np.stack([m.astray.any(0) for m in centres])
    undecided = sides.undecided | lost
    # The times around an undecided one read none of its detections. The time itself
    # keeps them, because a long gap would end the track of a player.
    untold = on_own_clocks(sides.undecided, whole_shifts(view_frame))
    read = present & (sides.undecided[:, None] | ~reading(untold, view_frame))
    detections, poses, owners = synchronize(views, rows, view_frame, read)
    again = rejoin.of_owners(owners, FPS) if continued else None
    people = tracked(views.source, views.cameras, detections, poses, per_side, again)
    return _Second(people, owners, centres, undecided, untold)


@dataclass(frozen=True)
class _Cameras:
    """The view selection reads no other field of the camera alignment."""

    cameras: tuple[PinholeCamera, ...]


def select_views(result: Tracked) -> BodyViewSelectionOutput:
    """The standard choice of one camera per body, on that camera's own frames.

    At an untold time the body model gets the picture without 2D joints. Without the
    picture too, most sequences of the far player would last a fraction of a second.
    """
    views, rows = result.sides.views, result.rows
    source = views.source
    players = len(rows)
    shape = (len(source.camera_ids), source.num_frames, players)
    uv: NDArray[np.float32] = np.zeros((*shape, 17, 2), np.float32)
    confidence: NDArray[np.float32] = np.zeros((*shape, 17), np.float32)
    boxes: NDArray[np.float32] = np.zeros((*shape, 3), np.float32)
    own = rows.transpose(1, 2, 0)
    for v, (detection, pose) in enumerate(
        zip(views.detections, views.poses, strict=True)
    ):
        frame, player = np.nonzero(own[v] >= 0)
        index = own[v, frame, player]
        uv[v, frame, player] = pose.keypoints[index, :, :2]
        confidence[v, frame, player] = pose.keypoints[index, :, 2].clip(0, 1)
        confidence[v, frame, player] *= ~result.untold[player, v, frame][:, None]
        boxes[v, frame, player] = pose_boxes(detection.boxes_xyxy[index], CROPS)
    ids: Rows = np.arange(players, dtype=np.int64)
    raw = ObjectObservations(
        source.camera_ids,
        source.size,
        source.fps,
        uv,
        confidence,
        own >= 0,
        np.broadcast_to(ids, (shape[0], players)).copy(),
        boxes,
    )
    grouped = group_observations(
        raw, np.where(own >= 0, ids, -1), threshold=result.scores.joint
    )
    geometry = cast(CameraGeometryResult, _Cameras(views.cameras))
    selected = BodyViewSelectionModule(
        source.camera_ids, max_frames=MAX_FRAMES
    ).process(
        BodyViewSelectionInput(source, CameraAlignmentOutput(geometry), raw, grouped)
    )
    if [s.person_id for s in selected.selections] != ids.tolist() or any(
        not s.requests for s in selected.selections
    ):
        raise ValueError(f"{source.clip_id}: no body crops for a player")
    return selected


def save_tracked(
    path: Path, result: Tracked, selection: BodyViewSelectionOutput
) -> None:
    people = result.people
    order = result.order
    skeleton, grouped = people.skeleton, people.grouped
    if people.raw.boxes_xys is None:
        raise ValueError("Tracked players require their boxes")
    arrays: dict[str, Any] = dict(
        rows=result.rows,
        joints=skeleton.positions[order],
        joint_valid=skeleton.valid[order],
        joint_reasons=skeleton.reasons[order],
        inliers=skeleton.inliers[order],
        reprojection_px=skeleton.reprojection_px[order],
        frame_ambiguous=people.frame_ambiguous[order],
        uv=people.raw.uv_px[:, :, order],
        confidence=people.raw.confidence[:, :, order],
        observed=people.raw.observed[:, :, order],
        boxes=people.raw.boxes_xys[:, :, order],
        body_camera=np.array(
            [people.raw.camera_ids.index(s.camera_id) for s in selection.selections],
            np.int8,
        ),
        exchanged=result.sides.exchange,
        undecided=result.undecided,
        folded=result.folded,
        pose_model=np.array(result.pose_model),
    )
    if result.added is not None:
        stored, place, source = filling.origin(result.rows, result.added)
        # ``rows`` stays an index into the observations. ``drawn`` is one into the fills.
        arrays |= dict(
            rows=stored, drawn=place, fill_source=source, filled=result.filled
        )
    centres = result.middles
    arrays |= dict(
        astray=np.stack([m.astray for m in centres]),
        hip=np.stack([m.hip for m in centres]).astype(np.float32),
        shoulder=np.stack([m.shoulder for m in centres]).astype(np.float32),
        middle_valid=np.stack([m.valid for m in centres]),
        middle_used=np.stack([m.used for m in centres]),
        middle_off=np.stack([m.off for m in centres]).astype(np.float32),
    )
    if not np.array_equal(grouped.identities, np.sort(grouped.identities)):
        raise ValueError("Expected sorted identities")
    for person in selection.selections:
        for i, request in enumerate(person.requests):
            key = f"view/{person.person_id}/{i}/"
            arrays[key + "frames"] = request.source_frames
            arrays[key + "keypoints"] = request.keypoints
            arrays[key + "boxes"] = request.boxes_xys
            arrays[key + "observed"] = np.array(person.observed_samples[i], np.int64)
    np.savez(path, **arrays)


def load_tracked(directory: Path, name: str) -> dict[str, np.ndarray]:
    manifest = directory / "manifest.json"
    files = {
        r["clip"]: r["sha256"]
        for r in FileRef(manifest, file_sha256(manifest)).read_json()["clips"]
    }
    path = FileRef(directory / f"{name}.npz", files[name]).verify()
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def read_selection(
    directory: Path, name: str, videos: ClipVideos
) -> BodyViewSelectionOutput:
    data = load_tracked(directory, name)
    source, cameras = videos.source(name), videos.cameras(name)
    selections = []
    for person, camera in enumerate(data["body_camera"].tolist()):
        requests: list[BodyRecoveryRequest] = []
        counts = []
        while (key := f"view/{person}/{len(requests)}/") + "frames" in data:
            requests.append(
                BodyRecoveryRequest(
                    source.videos[camera].path,
                    data[key + "frames"],
                    data[key + "keypoints"],
                    data[key + "boxes"],
                    source.size,
                    cameras[camera].intrinsic,
                )
            )
            counts.append(int(data[key + "observed"]))
        selections.append(
            BodySelection(
                person, source.camera_ids[camera], tuple(requests), tuple(counts)
            )
        )
    return BodyViewSelectionOutput(tuple(selections))


def build(
    videos: Videos,
    stores: Path,
    balls: Path,
    inputs: MeijiInputs,
    skeletons: MeijiSkeletons,
    names: Sequence[str],
    output: Path,
    *,
    fills: filling.DrawnFiles | None,
) -> None:
    rows: list[dict[str, Any]] = []
    failed = []
    used: dict[str, JointScores] = {}
    with publish(output) as pending:
        for name in names:
            views, digest = read_views(
                stores / name, videos.source(name), videos.cameras(name)
            )
            with np.load(balls / f"{name}.npz", allow_pickle=False) as ball:
                view_frame = ball["view_frame"][0]
            try:
                chosen = single_views(inputs, skeletons, views)
                drawn = None if fills is None else fills.read(name)
                result = locate(views, chosen, view_frame, PER_SIDE, fills=drawn)
                selection = select_views(result)
            except ValueError as error:
                # One run names every clip that needs a look. None is left out.
                failed.append(f"{name}: {error}")
                print("FAILED", failed[-1], flush=True)
                continue
            path = pending / f"{name}.npz"
            save_tracked(path, result, selection)
            used[result.pose_model] = result.scores
            valid = result.people.skeleton.valid[result.order]
            rows.append(
                dict(
                    clip=name,
                    sha256=file_sha256(path),
                    observations_sha256=digest,
                    frames=views.source.num_frames,
                    located=[int(v.any(-1).sum()) for v in valid],
                    undecided=result.undecided.sum(1).tolist(),
                    folded=result.folded.sum(1).tolist(),
                    disputed=result.disputed.sum((1, 2)).tolist(),
                    middles=[int(m.valid.sum()) for m in result.middles],
                    astray=[m.astray.sum(1).tolist() for m in result.middles],
                    exchanged=result.sides.exchange.sum(2).tolist(),
                    filled=result.filled.sum(1).tolist(),
                )
            )
            print(
                name,
                *(f"{k}={rows[-1][k]}" for k in ("frames", "located", "undecided")),
                flush=True,
            )
        if failed:
            raise ValueError("Players not located in " + "; ".join(failed))
        model, scores = joint_scores(used)
        save_json(
            dict(
                version=VERSION,
                videos_sha256=videos.sha256,
                balls_sha256=file_sha256(balls / "manifest.json"),
                skeletons_sha256=skeletons.sha256,
                pose_model=dict(model_identity=model, joint_scores=asdict(scores)),
                left_right_rule=asdict(handedness.Rule(scores.torso)),
                centre_rule=asdict(middles.CENTRE),
                fills=None
                if fills is None
                else dict(
                    sha256=fills.sha256, rule=asdict(filling.RULE), made=fills.made
                ),
                code_sha256=[
                    file_sha256(Path(str(f)))
                    for f in (
                        __file__,
                        filling.__file__,
                        handedness.__file__,
                        pose_scores.__file__,
                        middles.__file__,
                    )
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
    either = parser.add_mutually_exclusive_group(required=True)
    either.add_argument("--fills", type=Path)
    either.add_argument("--without-fills", action="store_true")
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    videos = Videos(args.videos, args.videos_sha256)
    names = videos.names(trial=args.trial)
    source = MeijiInputs(args.inputs)
    digest = file_sha256(args.skeletons / "manifest.json")
    skeletons = MeijiSkeletons(source, args.skeletons, digest)
    build(
        videos,
        args.stores,
        args.balls,
        source,
        skeletons,
        names,
        args.output,
        fills=None if args.without_fills else filling.DrawnFiles(args.fills),
    )


if __name__ == "__main__":
    main()
