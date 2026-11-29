"""Track frame pose candidates, interpolate short gaps and select players."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_tracking.association import (
    Association,
    Motion,
    Observations,
    associate,
    trajectory_motion,
)
from src.tennis_scene.multiview_tracking.fragments import (
    Fragment,
    FragmentGraph,
    FragmentIntegration,
    FragmentJoin,
    PlayerSlot,
    describe_fragments,
    fragment_graphs,
)
from src.tennis_scene.multiview_tracking.reassignment import (
    ReassignmentPlan,
    ReprojectionViews,
    overlap_graph,
)
from src.tennis_scene.multiview_tracking.schema import (
    PlayerSelection,
    PoseTracks,
    SampleEvent,
    TrackEnd,
    TrackingConfig,
)
from src.tennis_scene.multiview_tracking.selection import select_players
from src.tennis_scene.multiview_tracking.slot_assignment import (
    SolveStatus,
    assign_slots,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.io import json_value

if TYPE_CHECKING:
    from src.tennis_scene.multiview_tracking.appearance import (
        Calibration,
        CandidateAppearance,
        PoolingConfig,
    )


def _identities(predecessor: NDArray[np.int64]) -> NDArray[np.int64]:
    ids: NDArray[np.int64] = np.empty(len(predecessor), np.int64)
    next_id = 0
    for index, previous in enumerate(predecessor):
        if previous >= 0:
            ids[index] = ids[previous]
        else:
            ids[index] = next_id
            next_id += 1
    return ids


@dataclass(frozen=True)
class TrackingStage:
    """The shared geometric association, original fragments and anchored graphs."""

    candidates: FramePoseCandidates
    fps: float
    config: TrackingConfig
    observations: Observations
    links: Association
    motion: Motion
    ids: NDArray[np.int64]
    selection: PlayerSelection
    fragment_rows: tuple[NDArray[np.int64], ...]
    fragments: tuple[Fragment, ...]
    graphs: tuple[FragmentGraph, ...]


def prepare_tracking(
    candidates: FramePoseCandidates,
    *,
    fps: float,
    config: TrackingConfig,
) -> TrackingStage:
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Tracking requires a finite positive source FPS")
    observations = Observations.from_candidates(candidates)
    links = associate(candidates, observations, fps, config)
    motion = trajectory_motion(observations, links, fps, config)
    ids = _identities(links.predecessor)
    selection = select_players(
        observations.frames,
        ids,
        observations.centres,
        num_frames=len(candidates.frame_offsets) - 1,
        fps=fps,
        players_per_side=config.players_per_side,
    )
    settings = config.fragment_integration
    fragments: tuple[Fragment, ...] = ()
    graphs: tuple[FragmentGraph, ...] = ()
    rows: tuple[NDArray[np.int64], ...] = ()
    if settings is not None:
        fragments = describe_fragments(
            candidates, observations, motion, ids, selection, fps, settings
        )
        graphs = fragment_graphs(fragments, selection, fps, settings)
        order: NDArray[np.int64] = np.argsort(ids, kind="stable")
        if len(order):
            cuts = np.flatnonzero(np.diff(ids[order])) + 1
            rows = tuple(np.split(order, cuts))
    return TrackingStage(
        candidates,
        fps,
        config,
        observations,
        links,
        motion,
        ids,
        selection,
        rows,
        fragments,
        graphs,
    )


def prepare_reassignment(
    stage: TrackingStage, views: ReprojectionViews | None
) -> ReassignmentPlan:
    settings = stage.config.fragment_integration
    if settings is None:
        raise ValueError("Observation reassignment requires fragment integration")
    return overlap_graph(
        stage.candidates,
        stage.observations,
        stage.motion,
        stage.links.predecessor,
        stage.fragments,
        stage.fragment_rows,
        stage.graphs,
        stage.fps,
        settings,
        views,
    )


def track(
    candidates: FramePoseCandidates,
    *,
    fps: float,
    config: TrackingConfig,
    views: ReprojectionViews | None = None,
    reassign_overlaps: bool = True,
) -> PoseTracks:
    return track_with_diagnostics(
        candidates,
        fps=fps,
        config=config,
        views=views,
        reassign_overlaps=reassign_overlaps,
    )[0]


def track_with_diagnostics(
    candidates: FramePoseCandidates,
    *,
    fps: float,
    config: TrackingConfig,
    views: ReprojectionViews | None = None,
    reassign_overlaps: bool = True,
) -> tuple[PoseTracks, FragmentIntegration | None]:
    enabled = reassign_overlaps and config.fragment_integration is not None
    if views is not None and not enabled:
        raise ValueError("Reprojection views require overlap reassignment")
    stage = prepare_tracking(candidates, fps=fps, config=config)
    plan = prepare_reassignment(stage, views) if enabled else None
    return solve_tracking(stage, reassignment=plan)


def _reassignment_document(
    plan: ReassignmentPlan,
    track_ids: NDArray[np.int64],
    active: set[int],
    selected_ids: set[int],
    status: SolveStatus,
) -> dict[str, Any]:
    excluded = {
        i
        for group in plan.graph.exclusive_groups
        if set(group) & active
        for i in group
        if i not in active
    }
    pieces = []
    for current, rows, origin in zip(plan.pieces, plan.rows, plan.origins, strict=True):
        i = current.index
        track_id = int(track_ids[current.first])
        if track_id in selected_ids:
            reason = "selected"
        elif i in active:
            reason = "selection_excluded"
        elif status not in ("optimal", "time_limit_feasible"):
            reason = status
        elif i not in plan.graph.rewards:
            reason = "ineligible_fragment"
        elif i in excluded:
            reason = "exclusive_observation"
        else:
            reason = "not_on_selected_path"
        pieces.append(
            {
                "section": i,
                "original_tracklet": origin,
                "track_id": track_id,
                "selected_slot_track_id": track_id
                if track_id in selected_ids
                else None,
                "first_frame": current.start.frame,
                "last_frame": current.end.frame,
                "candidate_indices": rows.tolist(),
                "reason": reason,
            }
        )
    return {
        "version": 1,
        "core_sections": plan.graph.cores,
        "sections": pieces,
        "hypotheses": json_value(plan.hypotheses),
        "exclusive_groups": plan.graph.exclusive_groups,
        "graph_sha256": document_digest(
            {
                "pieces": [a["candidate_indices"] for a in pieces],
                "hypotheses": json_value(plan.hypotheses),
                "cores": plan.graph.cores,
                "edges": json_value(plan.graph.links),
                "exclusive_groups": plan.graph.exclusive_groups,
                "rewards": sorted(plan.graph.rewards.items()),
            }
        ),
        "reprojection_identity": plan.reprojection_identity,
        "reprojection_evidence": (
            "unavailable" if plan.reprojection_identity is None else "provided"
        ),
        "max_split_objective_difference": plan.max_split_objective_difference,
        "edges": len(plan.graph.links),
    }


def solve_tracking(
    stage: TrackingStage,
    *,
    reassignment: ReassignmentPlan | None = None,
    appearance: CandidateAppearance | None = None,
    calibration: Calibration | None = None,
    pooling: PoolingConfig | None = None,
) -> tuple[PoseTracks, FragmentIntegration | None]:
    if (appearance is None) != (calibration is None) or (appearance is None) != (
        pooling is None
    ):
        raise ValueError(
            "Appearance calibration, pooling and source observations must be specified together"
        )
    candidates, fps, config = stage.candidates, stage.fps, stage.config
    observations, motion, links = stage.observations, stage.motion, stage.links
    frames = observations.frames
    num_frames = len(candidates.frame_offsets) - 1
    ids, selection = stage.ids, stage.selection
    predecessor = links.predecessor.copy()
    link_margin = links.margin.copy()
    link_ambiguous = (link_margin >= 0) & (link_margin <= config.ambiguity_margin)
    integration = None
    settings = config.fragment_integration
    if settings is None and (appearance is not None or reassignment is not None):
        raise ValueError("Stage-2 options require fragment integration")
    if settings is not None:
        fragments, rows, graphs = stage.fragments, stage.fragment_rows, stage.graphs
        if reassignment is not None:
            fragments, rows, graphs = (
                reassignment.pieces,
                reassignment.rows,
                (reassignment.graph,),
            )
        appearance_diagnostics = None
        if appearance is not None and calibration is not None and pooling is not None:
            from src.tennis_scene.multiview_tracking.appearance import pool, score_links

            nodes = {i for graph in graphs for i in graph.rewards}
            prototypes = {
                i: pool(rows[i], candidates, appearance, frames, fps, pooling)
                for i in nodes
            }
            scored = [
                score_links(graph.links, prototypes, calibration) for graph in graphs
            ]
            links_for_solve = [edges for edges, _ in scored]
            appearance_diagnostics = {
                **appearance.diagnostics(candidates),
                "pooling": json_value(pooling),
                "calibration": json_value(calibration),
                "links": [counts for _, counts in scored],
            }
        else:
            links_for_solve = [list(graph.links) for graph in graphs]
        solutions = tuple(
            assign_slots(
                graph.cores,
                graph.rewards,
                edges,
                exclusive_groups=graph.exclusive_groups,
                time_limit_seconds=settings.slot_time_limit_seconds,
            )
            for graph, edges in zip(graphs, links_for_solve, strict=True)
        )
        assignments = tuple(
            slot for solution in solutions for slot in solution.assignments
        )
        active = {i for slot in assignments for i in slot.fragments}
        if reassignment is not None:
            for index, (_, current) in enumerate(pairwise(fragments)):
                i, j = index, index + 1
                if reassignment.origins[i] != reassignment.origins[j] or (
                    i not in active and j not in active
                ):
                    continue
                predecessor[current.first] = -1
                link_margin[current.first] = -1
                link_ambiguous[current.first] = False
        joined = []
        for slot in assignments:
            joins = []
            for link, margin in slot.links:
                before, after = fragments[link.before], fragments[link.after]
                gap = after.start.frame - before.end.frame - 1
                predecessor[after.first] = before.last
                if link.split_continuation:
                    temporal_margin = links.margin[after.first]
                    ambiguous = 0 <= temporal_margin <= config.ambiguity_margin
                else:
                    temporal_margin = -1 if margin is None else margin
                    ambiguous = margin is None or margin <= settings.ambiguity_margin
                link_margin[after.first] = temporal_margin
                link_ambiguous[after.first] = ambiguous
                joins.append(
                    FragmentJoin(
                        before.index,
                        after.index,
                        before.end.frame,
                        after.start.frame,
                        gap,
                        gap / fps > config.max_occlusion_seconds,
                        1.0 - link.cost,
                        margin,
                        ambiguous,
                        link.position_residual_m,
                        link.velocity_difference_mps,
                        link.log_bone_difference,
                        link.shared_bones,
                        link.cost,
                        link.appearance_cost,
                        split_continuation=link.split_continuation,
                    )
                )
            joined.append((slot, tuple(joins)))
        ids = _identities(predecessor)
        slots = tuple(
            PlayerSlot(
                fragments[slot.core].side,
                slot.core,
                int(ids[fragments[slot.core].first]),
                slot.fragments,
                joins,
            )
            for slot, joins in joined
        )
        selection = select_players(
            frames,
            ids,
            observations.centres,
            num_frames=num_frames,
            fps=fps,
            players_per_side=config.players_per_side,
            player_candidates={slot.track_id for slot in slots},
        )
        integration = FragmentIntegration(
            len(stage.fragments),
            slots,
            tuple(solution.diagnostics for solution in solutions),
            tuple(solution.timing for solution in solutions),
            appearance_diagnostics,
            None
            if reassignment is None
            else _reassignment_document(
                reassignment,
                ids,
                active,
                set(selection.selected_track_ids),
                solutions[0].diagnostics.status,
            ),
        )
    count = len(ids)
    track_count = len(selection.decisions)
    ends: NDArray[np.int64] = np.zeros(track_count, np.int64)
    np.maximum.at(ends, ids, frames + 1)
    end_reasons = np.where(
        num_frames - ends >= links.max_link_delta,
        TrackEnd.DISAPPEARED,
        TrackEnd.CLIP_BOUNDARY,
    ).astype(np.uint8)

    reappeared = np.flatnonzero((predecessor >= 0) & (frames - frames[predecessor] > 1))
    previous = predecessor[reappeared]
    gap_size = frames[reappeared] - frames[previous] - 1
    gap_steps = (
        np.arange(gap_size.sum())
        - np.repeat(np.cumsum(gap_size) - gap_size, gap_size)
        + 1
    )
    gap_start: NDArray[np.int64] = np.repeat(previous, gap_size)
    gap_end: NDArray[np.int64] = np.repeat(reappeared, gap_size)
    gap_frames = frames[gap_start] + gap_steps
    span = frames[gap_end] - frames[gap_start]
    weight = gap_steps / span
    predicted = candidates.joint_valid[gap_start] & candidates.joint_valid[gap_end]
    position_prediction = (
        candidates.positions_m[gap_start] * (1 - weight[:, None, None])
        + candidates.positions_m[gap_end] * weight[:, None, None]
    )
    position_prediction[~predicted] = 0
    centre_prediction = (
        observations.centres[gap_start] * (1 - weight[:, None])
        + observations.centres[gap_end] * weight[:, None]
    )
    velocity_prediction = (
        observations.centres[gap_end] - observations.centres[gap_start]
    ) * (fps / span[:, None])
    prediction_motion_valid = (
        np.linalg.norm(velocity_prediction, axis=1) <= config.max_speed_mps
    )
    velocity_prediction[~prediction_motion_valid] = 0

    event = np.where(predecessor < 0, SampleEvent.BORN, SampleEvent.OBSERVED)
    event[reappeared] = SampleEvent.REAPPEARED
    all_frames = np.concatenate((frames, gap_frames))
    all_ids = np.concatenate((ids, ids[gap_start]))
    order = np.lexsort((all_ids, all_frames))
    gap_count = len(gap_frames)
    margins = np.concatenate((link_margin, link_margin[gap_end])).astype(np.float32)
    ambiguous_samples = np.concatenate((link_ambiguous, link_ambiguous[gap_end]))

    poses = PoseTracks(
        camera_ids=candidates.camera_ids,
        frame_offsets=np.r_[
            0, np.cumsum(np.bincount(all_frames, minlength=num_frames))
        ],
        track_ids=all_ids[order],
        candidate_indices=np.r_[np.arange(count), np.full(gap_count, -1, np.int64)][
            order
        ],
        source_rows=np.concatenate(
            (
                candidates.source_rows,
                np.full((gap_count, len(candidates.camera_ids)), -1, np.int64),
            )
        )[order],
        positions_m=np.concatenate(
            (candidates.positions_m, position_prediction.astype(np.float32))
        )[order],
        measured_joints=np.concatenate(
            (candidates.joint_valid, np.zeros_like(predicted))
        )[order],
        predicted_joints=np.concatenate(
            (np.zeros_like(candidates.joint_valid), predicted)
        )[order],
        torso_m=np.concatenate((observations.centres, centre_prediction))[order].astype(
            np.float32
        ),
        velocity_mps=np.concatenate((motion.velocity, velocity_prediction))[
            order
        ].astype(np.float32),
        velocity_valid=np.r_[motion.valid, prediction_motion_valid][order],
        event=np.r_[event, np.full(gap_count, SampleEvent.OCCLUDED)][order].astype(
            np.uint8
        ),
        frame_competing=np.r_[
            candidates.competing_assignment, np.zeros(gap_count, bool)
        ][order],
        frame_gap=np.r_[candidates.relative_score_gap, np.zeros(gap_count, np.float32)][
            order
        ],
        frame_ambiguous=np.r_[candidates.ambiguous, np.zeros(gap_count, bool)][order],
        temporal_margin=margins[order],
        id_ambiguous=ambiguous_samples[order],
        end_frames=ends,
        end_reasons=end_reasons,
        selection=selection,
    )
    return poses, integration
