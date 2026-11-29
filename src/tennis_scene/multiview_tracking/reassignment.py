"""Split overlapping non-core tracklets and enforce exclusive original observations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_tracking.association import Motion, Observations
from src.tennis_scene.multiview_tracking.fragments import (
    Fragment,
    FragmentGraph,
    _endpoint,
    _link,
)
from src.tennis_scene.multiview_tracking.schema import FragmentConfig
from src.tennis_scene.multiview_tracking.slot_assignment import FragmentLink

if TYPE_CHECKING:
    from src.utils.geometry.triangulation import PinholeCamera

_TORSO = [5, 6, 11, 12]
_MAX_CENTRE_METRES = 0.80
_MAX_POSE_METRES = 0.32
_MAX_TRAJECTORY_METRES = 0.72
_MAX_PROJECTION_FRACTION = 0.10
_MAX_SHARED_VIEW_FRACTION = 0.10
_MIN_JOINTS = 4
_MIN_SCORE = 0.15
TemporalStatus = Literal["duplicate", "uncertain"]


@dataclass(frozen=True)
class ReprojectionViews:
    cameras: tuple[PinholeCamera, ...]
    boxes: tuple[NDArray[np.float32], ...]  # original DINO row, xyxy
    poses: tuple[NDArray[np.float32], ...]  # original DINO row, joint, (x, y, score)
    identity: str

    def validate(self, candidates: FramePoseCandidates) -> None:
        if len(self.identity) != 64 or any(
            c not in "0123456789abcdef" for c in self.identity
        ):
            raise ValueError("Duplicate evidence requires a SHA-256 input identity")
        if tuple(camera.camera_id for camera in self.cameras) != candidates.camera_ids:
            raise ValueError("Duplicate evidence camera axis differs from candidates")
        for boxes, poses, offsets in zip(
            self.boxes, self.poses, candidates.detection_offsets, strict=True
        ):
            count = int(offsets[-1])
            if boxes.shape != (count, 4) or poses.shape != (count, 17, 3):
                raise ValueError(
                    "Duplicate evidence must have the candidates' original DINO axis"
                )


@dataclass(frozen=True)
class DuplicateHypothesis:
    frame: int
    candidates: tuple[int, int]
    status: TemporalStatus
    reason: str
    centre_distance_m: float
    shared_joints: int
    pose_residual_m: float
    trajectory_residual_m: float | None
    reprojection_fractions: tuple[float | None, float | None]
    shared_view_fraction: float | None


@dataclass(frozen=True)
class ReassignmentPlan:
    pieces: tuple[Fragment, ...]
    rows: tuple[NDArray[np.int64], ...]
    origins: tuple[int, ...]
    graph: FragmentGraph
    hypotheses: tuple[DuplicateHypothesis, ...]
    max_split_objective_difference: float
    reprojection_identity: str | None


def _normalized_pixel_error(
    left: NDArray[np.floating],
    right: NDArray[np.floating],
    mask: NDArray[np.bool_],
    height: float,
) -> float | None:
    if mask.sum() < _MIN_JOINTS or height <= 0:
        return None
    return float(np.median(np.linalg.norm(left[mask] - right[mask], axis=1)) / height)


def _projection_errors(
    a: int,
    b: int,
    candidates: FramePoseCandidates,
    views: ReprojectionViews,
) -> tuple[float | None, float | None, float | None]:
    to_a, to_b, shared = [], [], []
    for v, (camera, boxes, poses) in enumerate(
        zip(views.cameras, views.boxes, views.poses, strict=True)
    ):
        i, j = candidates.source_rows[[a, b], v]
        if i >= 0:
            projected, depth = camera.project(candidates.positions_m[b])
            mask = depth & candidates.joint_valid[b] & (poses[i, :, 2] >= _MIN_SCORE)
            err = _normalized_pixel_error(
                projected, poses[i, :, :2], mask, boxes[i, 3] - boxes[i, 1]
            )
            if err is not None:
                to_a.append(err)
        if j >= 0:
            projected, depth = camera.project(candidates.positions_m[a])
            mask = depth & candidates.joint_valid[a] & (poses[j, :, 2] >= _MIN_SCORE)
            err = _normalized_pixel_error(
                projected, poses[j, :, :2], mask, boxes[j, 3] - boxes[j, 1]
            )
            if err is not None:
                to_b.append(err)
        if i >= 0 and j >= 0:
            good = (poses[i, :, 2] >= _MIN_SCORE) & (poses[j, :, 2] >= _MIN_SCORE)
            height = min(boxes[i, 3] - boxes[i, 1], boxes[j, 3] - boxes[j, 1])
            err = _normalized_pixel_error(
                poses[i, :, :2], poses[j, :, :2], good, height
            )
            if err is not None:
                shared.append(err)
    # A close projection in one view cannot overrule a contradictory support row.
    return max(to_a, default=None), max(to_b, default=None), max(shared, default=None)


def _trajectory_error(
    a: int,
    b: int,
    observations: Observations,
    motion: Motion,
    fps: float,
    predecessor: NDArray[np.int64],
    successor: NDArray[np.int64],
) -> float | None:
    errors = []
    for row, target in ((a, b), (b, a)):
        for near in (predecessor[row], successor[row]):
            if near < 0:
                continue
            seconds = (observations.frames[row] - observations.frames[near]) / fps
            if abs(seconds) > 0.12:
                continue
            pos = observations.centres[near]
            if motion.valid[near]:
                pos = pos + seconds * motion.velocity[near]
            errors.append(float(np.linalg.norm(observations.centres[target] - pos)))
    return float(np.median(errors)) if len(errors) >= 2 else None


def _duplicates(
    candidates: FramePoseCandidates,
    observations: Observations,
    motion: Motion,
    fps: float,
    predecessor: NDArray[np.int64],
    considered: NDArray[np.bool_],
    views: ReprojectionViews | None,
) -> tuple[DuplicateHypothesis, ...]:
    if views is not None:
        views.validate(candidates)
    fits = []
    following: NDArray[np.int64] = np.flatnonzero(predecessor >= 0)
    successor: NDArray[np.int64] = np.full_like(predecessor, -1)
    successor[predecessor[following]] = following
    for frame, (start, stop) in enumerate(pairwise(candidates.frame_offsets)):
        rows = np.flatnonzero(considered[start:stop]) + start
        if len(rows) < 2:
            continue
        for first, second in combinations(rows.tolist(), 2):
            centre = float(
                np.linalg.norm(
                    observations.centres[first] - observations.centres[second]
                )
            )
            if centre > _MAX_CENTRE_METRES:
                continue
            common = candidates.joint_valid[first] & candidates.joint_valid[second]
            count = int(common.sum())
            if count < _MIN_JOINTS or int(common[_TORSO].sum()) < 2:
                continue
            shift = (
                candidates.positions_m[first, common]
                - candidates.positions_m[second, common]
            )
            shape = float(
                np.median(np.linalg.norm(shift - np.median(shift, axis=0), axis=1))
            )
            if shape > _MAX_POSE_METRES:
                continue
            temporal = _trajectory_error(
                first, second, observations, motion, fps, predecessor, successor
            )
            projected_a = projected_b = same_view = None
            status: TemporalStatus = "uncertain"
            if views is None:
                reason = "reprojection_unavailable"
            else:
                projected_a, projected_b, same_view = _projection_errors(
                    first, second, candidates, views
                )
                if same_view is not None and same_view > _MAX_SHARED_VIEW_FRACTION:
                    reason = "different_support_in_shared_view"
                elif (
                    projected_a is None
                    or projected_b is None
                    or max(projected_a, projected_b) > _MAX_PROJECTION_FRACTION
                ):
                    reason = "reprojection_disagreement"
                elif temporal is None or temporal > _MAX_TRAJECTORY_METRES:
                    reason = "insufficient_trajectory_agreement"
                else:
                    status = "duplicate"
                    reason = "joint_support_and_trajectory_agree"
            fits.append(
                DuplicateHypothesis(
                    frame,
                    (first, second),
                    status,
                    reason,
                    centre,
                    count,
                    shape,
                    temporal,
                    (projected_a, projected_b),
                    same_view,
                )
            )
    return tuple(fits)


def _overlap_cuts(
    fragments: tuple[Fragment, ...],
    included: set[int],
    cores: set[int],
) -> dict[int, set[int]]:
    cuts: dict[int, set[int]] = {}
    for a, b in combinations(sorted(included), 2):
        left, right = fragments[a], fragments[b]
        if left.side != right.side:
            continue
        first = max(left.start.frame, right.start.frame)
        last = min(left.end.frame, right.end.frame)
        if first > last:
            continue
        if a not in cores:
            cuts.setdefault(a, set()).update((first, last + 1))
        if b not in cores:
            cuts.setdefault(b, set()).update((first, last + 1))
    return cuts


def overlap_graph(
    candidates: FramePoseCandidates,
    observations: Observations,
    motion: Motion,
    predecessor: NDArray[np.int64],
    fragments: tuple[Fragment, ...],
    fragment_rows: tuple[NDArray[np.int64], ...],
    baseline_graphs: tuple[FragmentGraph, ...],
    fps: float,
    config: FragmentConfig,
    views: ReprojectionViews | None,
) -> ReassignmentPlan:
    """Build a geometry-only graph; appearance may change its costs later."""
    baseline_rewards = {
        node: reward
        for graph in baseline_graphs
        for node, reward in graph.rewards.items()
    }
    core_ids = tuple(core for graph in baseline_graphs for core in graph.cores)
    cores = set(core_ids)
    considered: NDArray[np.bool_] = np.zeros(len(observations.frames), dtype=bool)
    for original in baseline_rewards:
        considered[fragment_rows[original]] = True
    hypotheses = _duplicates(
        candidates, observations, motion, fps, predecessor, considered, views
    )
    cuts = _overlap_cuts(fragments, set(baseline_rewards), cores)
    original_ids: NDArray[np.int64] = np.empty(len(observations.frames), dtype=np.int64)
    for origin, rows in enumerate(fragment_rows):
        original_ids[rows] = origin
    # Close duplicate hypotheses can straddle the net. Their candidate rows
    # need separate pieces even when the two source tracklets have different sides.
    for hypothesis in hypotheses:
        if hypothesis.status == "duplicate":
            for candidate in hypothesis.candidates:
                origin = int(original_ids[candidate])
                if origin not in cores:
                    cuts.setdefault(origin, set()).update(
                        (hypothesis.frame, hypothesis.frame + 1)
                    )

    pieces: list[Fragment] = []
    rows_by_piece = []
    origins = []
    rewards = {}
    core_nodes = {}
    split_links = []
    max_difference = 0.0
    section_of: NDArray[np.int64] = np.empty(len(observations.frames), dtype=np.int64)
    span = round(config.endpoint_span_seconds * fps)
    for fragment, rows in zip(fragments, fragment_rows, strict=True):
        origin = fragment.index
        frames = observations.frames[rows]
        boundaries = np.unique(np.searchsorted(frames, sorted(cuts.get(origin, ()))))
        boundaries = boundaries[(boundaries > 0) & (boundaries < len(rows))]
        start = len(pieces)
        for section in np.split(rows, boundaries):
            first, last = int(section[0]), int(section[-1])
            index = len(pieces)
            first_frame, last_frame = (
                int(observations.frames[first]),
                int(observations.frames[last]),
            )
            frame_axis = observations.frames[section]
            start_endpoint = (
                fragment.start
                if first == fragment.first
                else _endpoint(
                    section[frame_axis <= first_frame + span],
                    first_frame,
                    observations,
                    motion,
                    fps,
                )
            )
            end_endpoint = (
                fragment.end
                if last == fragment.last
                else _endpoint(
                    section[frame_axis >= last_frame - span],
                    last_frame,
                    observations,
                    motion,
                    fps,
                )
            )
            pieces.append(
                replace(
                    fragment,
                    index=index,
                    first=first,
                    last=last,
                    start=start_endpoint,
                    end=end_endpoint,
                )
            )
            origins.append(origin)
            rows_by_piece.append(section)
            section_of[section] = index
            if origin in baseline_rewards:
                rewards[index] = baseline_rewards[origin] * len(section) / len(rows)
            if origin in cores:
                core_nodes[origin] = index
            if index > start:
                split_links.append(
                    FragmentLink(
                        index - 1,
                        index,
                        0.0,
                        0.0,
                        None,
                        0.0,
                        0,
                        split_continuation=True,
                    )
                )
        if origin in baseline_rewards:
            total = sum(rewards[i] for i in range(start, len(pieces)))
            max_difference = max(max_difference, abs(total - baseline_rewards[origin]))

    if max_difference > 1e-12:
        raise RuntimeError("An artificial split changed its original path reward")
    links = {(edge.before, edge.after): edge for edge in split_links}
    ordered = sorted(rewards, key=lambda i: (pieces[i].start.frame, i))
    for i, a in enumerate(ordered):
        left = pieces[a]
        for b in ordered[i + 1 :]:
            right = pieces[b]
            if right.start.frame - left.end.frame - 1 > config.max_gap_seconds * fps:
                break
            if left.side != right.side or (a, b) in links:
                continue
            edge = _link(left, right, fps, config)
            if edge is not None:
                links[(a, b)] = edge
    exclusive = {
        tuple(sorted(int(section_of[c]) for c in item.candidates))
        for item in hypotheses
        if item.status == "duplicate"
    }
    # The v1 producer prohibits shared rows already. Retain a solver constraint
    # for any mutually exclusive support entering a future candidate producer.
    for v in range(len(candidates.camera_ids)):
        by_row: dict[int, set[int]] = {}
        for candidate in np.flatnonzero(
            considered & (candidates.source_rows[:, v] >= 0)
        ):
            by_row.setdefault(int(candidates.source_rows[candidate, v]), set()).add(
                int(section_of[candidate])
            )
        exclusive.update(
            tuple(sorted(group)) for group in by_row.values() if len(group) > 1
        )
    graph = FragmentGraph(
        tuple(core_nodes[core] for core in core_ids),
        rewards,
        tuple(
            sorted(
                links.values(),
                key=lambda edge: (
                    pieces[edge.before].start.frame,
                    edge.before,
                    edge.after,
                ),
            )
        ),
        tuple(sorted(exclusive)),
    )
    return ReassignmentPlan(
        tuple(pieces),
        tuple(rows_by_piece),
        tuple(origins),
        graph,
        hypotheses,
        max_difference,
        views.identity if views is not None else None,
    )
