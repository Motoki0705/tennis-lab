"""Temporal detection diagnostics on a fixed, partially labelled image cohort."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import combinations, groupby
from typing import Any, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.player_pose.scoring import (
    DEFAULT_SCORING_POLICY,
    IOU_CUTOFFS,
    FrameKey,
    Predictions,
    ReferenceFrame,
    _candidate_order,
    _match_candidates,
    describe,
)
from src.utils.geometry.bbox import pairwise_iou

Indices: TypeAlias = NDArray[np.intp]
Floats: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]
_MISSING = -1


class ReferenceState(StrEnum):
    PARTIAL_OCCLUSION = "partial_occlusion"
    INSUFFICIENT_IN_IMAGE = "insufficient_in_image"
    OUT_OF_VIEW = "out_of_view"
    OCCLUDED = "occluded"


@dataclass(frozen=True)
class FrameContext:
    time_sec: float
    size_wh: tuple[int, int]
    states: Mapping[int, ReferenceState] = field(default_factory=dict)


@dataclass(frozen=True)
class TemporalPolicy:
    max_sample_step: int
    motion_cutoffs: tuple[float, float]
    edge_distance_px: float
    overlap_iou: float
    crossing_center_height_fraction: float
    duplicate_iou: float
    merged_coverage: float
    merged_envelope_iou: float

    def __post_init__(self) -> None:
        if (
            self.max_sample_step < 1
            or not 0 < self.motion_cutoffs[0] < self.motion_cutoffs[1] < np.inf
            or not 0 <= self.edge_distance_px < np.inf
            or not 0 < self.crossing_center_height_fraction < np.inf
            or not all(
                0 < value <= 1
                for value in (
                    self.overlap_iou,
                    self.duplicate_iou,
                    self.merged_coverage,
                    self.merged_envelope_iou,
                )
            )
        ):
            raise ValueError("Invalid temporal diagnostic policy")


class Cluster(NamedTuple):
    clip_id: str
    camera_id: str
    player_id: int


@dataclass(frozen=True)
class TemporalReference:
    policy: TemporalPolicy
    frames: Mapping[FrameKey, ReferenceFrame]
    rows_by_frame: Mapping[FrameKey, slice]
    boxes: Floats
    times: Floats
    cluster_rows: Mapping[Cluster, Indices]
    spans: Sequence[Indices]
    predecessor: Indices
    successor: Indices
    recoveries: Mapping[ReferenceState, Indices]
    crossing_pairs: Indices
    crossing_episodes: int
    groups: Mapping[str, Mask]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _height(boxes: Floats) -> Floats:
    return boxes[:, 3] - boxes[:, 1]


def _center(boxes: Floats) -> Floats:
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def prepare_reference(
    frames: Mapping[FrameKey, ReferenceFrame],
    context: Mapping[FrameKey, FrameContext],
    policy: TemporalPolicy,
) -> TemporalReference:
    """Fix all opportunities, strata and reference transitions before inference."""
    if not frames or frames.keys() != context.keys():
        raise ValueError("Every planned scoring image needs exactly one frame context")
    count = sum(len(frame.player_ids) for frame in frames.values())
    boxes: Floats = np.empty((count, 4), dtype=np.float64)
    times: Floats = np.empty(count, dtype=np.float64)
    predecessor: Indices = np.full(count, _MISSING, dtype=np.intp)
    successor: Indices = np.full_like(predecessor, _MISSING)
    edge: Mask = np.zeros(count, dtype=bool)
    occluded: Mask = np.zeros(count, dtype=bool)
    overlap: Mask = np.zeros(count, dtype=bool)
    crossing: Mask = np.zeros(count, dtype=bool)
    cluster_rows: dict[Cluster, list[int]] = defaultdict(list)
    recovery_rows: dict[ReferenceState, list[int]] = defaultdict(list)
    pair_rows: dict[tuple[str, str, int, int], list[tuple[int, int]]] = defaultdict(
        list
    )
    rows_by_frame = {}
    offset = 0
    for series, keys in groupby(
        sorted(frames), key=lambda key: (key.clip_id, key.camera_id)
    ):
        previous_rows: dict[int, int] = {}
        previous_states: Mapping[int, ReferenceState] = {}
        previous_frame = -1
        previous_time = -np.inf
        for key in keys:
            frame = frames[key]
            meta = context[key]
            if (
                key.source_frame < 0
                or not np.isfinite(meta.time_sec)
                or meta.time_sec <= previous_time
                or min(meta.size_wh) <= 0
            ):
                raise ValueError(f"Invalid image dimensions or time at {key}")
            adjacent = 0 < key.source_frame - previous_frame <= policy.max_sample_step
            rows = slice(offset, offset + len(frame.player_ids))
            rows_by_frame[key] = rows
            boxes[rows] = frame.boxes_xyxy
            times[rows] = meta.time_sec
            margins = np.column_stack(
                (frame.boxes_xyxy[:, :2], meta.size_wh - frame.boxes_xyxy[:, 2:])
            )
            edge[rows] = (margins <= policy.edge_distance_px).any(axis=1)
            current = {
                int(player): offset + i for i, player in enumerate(frame.player_ids)
            }
            for player, row in current.items():
                cluster_rows[Cluster(*series, player)].append(row)
                state = meta.states.get(player)
                if state not in (None, ReferenceState.PARTIAL_OCCLUSION):
                    raise ValueError(
                        f"Excluded state for eligible player {player} at {key}"
                    )
                occluded[row] = state == ReferenceState.PARTIAL_OCCLUSION
                if not adjacent:
                    continue
                if player in previous_rows:
                    before = previous_rows[player]
                    predecessor[row] = before
                    successor[before] = row
                previous_state = previous_states.get(player)
                if previous_state is not None and state is None:
                    recovery_rows[previous_state].append(row)

            iou = pairwise_iou(frame.boxes_xyxy, frame.boxes_xyxy)
            for first, second in combinations(sorted(current), 2):
                a, b = current[first], current[second]
                if iou[a - offset, b - offset] > policy.overlap_iou:
                    overlap[[a, b]] = True
                    pair_rows[(*series, first, second)].append((a, b))

            previous_rows, previous_states = current, meta.states
            previous_frame, previous_time = key.source_frame, meta.time_sec
            offset = rows.stop

    heights = _height(boxes)
    centers = _center(boxes)
    crossings = _crossing_episodes(pair_rows, predecessor, centers, heights, policy)
    pairs = np.concatenate(crossings) if crossings else np.empty((0, 2), dtype=np.intp)
    crossing[pairs.ravel()] = True
    after = np.flatnonzero(predecessor != _MISSING)
    before = predecessor[after]
    motion: Floats = np.full(count, np.nan, dtype=np.float64)
    motion[after] = np.linalg.norm(centers[after] - centers[before], axis=1) / (
        ((heights[after] + heights[before]) / 2) * (times[after] - times[before])
    )
    small, large = DEFAULT_SCORING_POLICY.height_cutoffs_px
    slow, fast = policy.motion_cutoffs
    groups = {
        "overall": np.ones(count, dtype=bool),
        "small": heights < small,
        "medium": (heights >= small) & (heights < large),
        "large": heights >= large,
        "overlap": overlap,
        "likely_occlusion": occluded,
        "image_edge": edge,
        "motion_slow": motion < slow,
        "motion_medium": (motion >= slow) & (motion < fast),
        "motion_fast": motion >= fast,
        "motion_unknown": ~np.isfinite(motion),
        "crossing": crossing,
    }
    clusters = {
        key: np.asarray(rows, dtype=np.intp) for key, rows in cluster_rows.items()
    }
    spans = [
        span
        for rows in clusters.values()
        for span in np.split(
            rows, np.flatnonzero(predecessor[rows[1:]] != rows[:-1]) + 1
        )
    ]
    return TemporalReference(
        policy,
        frames,
        rows_by_frame,
        boxes,
        times,
        clusters,
        spans,
        predecessor,
        successor,
        {key: np.asarray(rows, dtype=np.intp) for key, rows in recovery_rows.items()},
        pairs,
        len(crossings),
        groups,
    )


def _crossing_episodes(
    pair_rows: Mapping[tuple[str, str, int, int], list[tuple[int, int]]],
    predecessor: Indices,
    centers: Floats,
    heights: Floats,
    policy: TemporalPolicy,
) -> list[Indices]:
    episodes = []
    for rows in pair_rows.values():
        pairs = np.asarray(rows, dtype=np.intp)
        cuts = np.flatnonzero(np.any(predecessor[pairs[1:]] != pairs[:-1], axis=1)) + 1
        for episode in np.split(pairs, cuts):
            a, b = episode.T
            dx = centers[a, 0] - centers[b, 0]
            deadband = (heights[a] + heights[b]) * (
                policy.crossing_center_height_fraction / 2
            )
            if (dx > deadband).any() and (dx < -deadband).any():
                episodes.append(episode)
    return episodes


@dataclass(frozen=True)
class DetectionEvaluation:
    hits: Mask
    matched_boxes: Floats
    report: dict[str, Any]


def evaluate_detections(
    cohort: TemporalReference,
    predictions: Mapping[FrameKey, Predictions],
    *,
    min_score: float | None = None,
    track_ids: Mapping[FrameKey, NDArray[np.int64]] | None = None,
) -> DetectionEvaluation:
    """Match whole images before applying any strata. Use observed rows for ID scoring."""
    if predictions.keys() != cohort.frames.keys() or (
        track_ids is not None and track_ids.keys() != predictions.keys()
    ):
        raise ValueError("Temporal scoring requires the exact fixed image cohort")
    if min_score is not None and not np.isfinite(min_score):
        raise ValueError("A score floor must be finite")
    count = len(cohort.times)
    hits: Mask = np.zeros((count, len(IOU_CUTOFFS)), dtype=bool)
    matched_iou: Floats = np.full(count, np.nan, dtype=np.float64)
    matched_boxes: Floats = np.full_like(cohort.boxes, np.nan)
    matched_ids: NDArray[np.int64] = np.full(count, _MISSING, dtype=np.int64)
    duplicates: Indices = np.zeros(count, dtype=np.intp)
    crossing: dict[FrameKey, list[tuple[int, int]]] = defaultdict(list)
    frame_keys = tuple(cohort.rows_by_frame)
    keys_by_row = [key for key in frame_keys for _ in cohort.frames[key].player_ids]
    for first, second in cohort.crossing_pairs:
        crossing[keys_by_row[first]].append((first, second))
    independent_pairs = merged_pairs = merged_candidates = 0
    for key, rows in cohort.rows_by_frame.items():
        pred = predictions[key]
        ids = track_ids[key] if track_ids is not None else None
        if ids is not None and (
            ids.shape != pred.scores.shape
            or ids.dtype != np.int64
            or (ids < _MISSING).any()
        ):
            raise ValueError(
                f"Camera-local IDs must align with candidate rows at {key}"
            )
        order = _candidate_order(pred)
        if min_score is not None:
            order = order[pred.scores[order] >= min_score]
        candidate = np.asarray(pred.boxes_xyxy[order], dtype=np.float64)
        iou = pairwise_iou(cohort.boxes[rows], candidate)
        for level, cutoff in enumerate(IOU_CUTOFFS):
            refs, columns = _match_candidates(iou, cutoff)
            global_rows = rows.start + refs
            hits[global_rows, level] = True
            if level:
                continue
            matched_iou[global_rows] = iou[refs, columns]
            matched_boxes[global_rows] = candidate[columns]
            if ids is not None:
                matched_ids[global_rows] = ids[order[columns]]
            duplicates[rows] = _duplicate_counts(iou, refs, columns, cohort.policy)

        for a, b in crossing.get(key, ()):
            if hits[[a, b], 0].all():
                independent_pairs += 1
                continue
            merged = _merged_count(cohort.boxes[[a, b]], candidate, cohort.policy)
            merged_pairs += int(merged > 0)
            merged_candidates += merged

    missed_runs = _miss_runs(cohort, hits[:, 0])
    recoveries = _recoveries(cohort, hits[:, 0])
    groups = {**cohort.groups, **_identity_groups(cohort)}
    strata = {
        name: _detection_summary(hits[group], matched_iou[group])
        for name, group in groups.items()
    }
    temporal = {
        name: _temporal_summary(cohort, matched_boxes, missed_runs, recoveries, group)
        for name, group in cohort.groups.items()
    }
    matched = int(hits[:, 0].sum())
    return DetectionEvaluation(
        hits,
        matched_boxes,
        {
            "min_score": min_score,
            "strata": strata,
            "temporal_by_start_or_end_stratum": temporal,
            "crossing": {
                "episodes": cohort.crossing_episodes,
                "pair_samples": len(cohort.crossing_pairs),
                "independent_box_pair_samples": independent_pairs,
                "independent_box_rate": _ratio(
                    independent_pairs, len(cohort.crossing_pairs)
                ),
                "merged_pair_samples": merged_pairs,
                "merged_candidates_within_pair_samples": merged_candidates,
            },
            "duplicates": {
                "candidates": int(duplicates.sum()),
                "matched_players_with_duplicate_candidates": int(
                    np.count_nonzero(duplicates)
                ),
                "matched_players": matched,
                "matched_player_rate": _ratio(
                    int(np.count_nonzero(duplicates)), matched
                ),
            },
            "identity": None
            if track_ids is None
            else _identity(cohort, hits[:, 0], matched_ids),
        },
    )


def _identity_groups(cohort: TemporalReference) -> dict[str, Mask]:
    groups: dict[str, Mask] = {}
    for (clip, camera, player), rows in cohort.cluster_rows.items():
        for key in (f"clip/{clip}", f"camera/{camera}", f"player/{clip}/{player}"):
            if key not in groups:
                groups[key] = np.zeros(len(cohort.times), dtype=bool)
            groups[key][rows] = True
    return groups


def _detection_summary(hits: Mask, iou: Floats) -> dict[str, Any]:
    counts = hits.sum(axis=0).tolist()
    return {
        "references": len(hits),
        "matches": dict(
            zip((f"{value:.2f}" for value in IOU_CUTOFFS), counts, strict=True)
        ),
        "recall": {
            f"{value:.2f}": _ratio(n, len(hits))
            for value, n in zip(IOU_CUTOFFS, counts, strict=True)
        },
        "miss_rate_at_0.50": _ratio(len(hits) - counts[0], len(hits)),
        "matched_iou_at_0.50": describe(iou),
    }


def _duplicate_counts(
    iou: Floats, refs: Indices, columns: Indices, policy: TemporalPolicy
) -> Indices:
    qualifying = iou >= policy.duplicate_iou
    single = qualifying.sum(axis=0) == 1
    single[columns] = False
    duplicates: Indices = np.zeros(len(iou), dtype=np.intp)
    duplicates[refs] = qualifying[refs][:, single].sum(axis=1)
    return duplicates


def _merged_count(ref: Floats, candidates: Floats, policy: TemporalPolicy) -> int:
    intersection = np.clip(
        np.minimum(ref[:, None, 2:], candidates[None, :, 2:])
        - np.maximum(ref[:, None, :2], candidates[None, :, :2]),
        0,
        None,
    ).prod(axis=-1)
    coverage = intersection / (ref[:, 2:] - ref[:, :2]).prod(axis=1)[:, None]
    envelope = np.concatenate((ref[:, :2].min(axis=0), ref[:, 2:].max(axis=0)))[None, :]
    return int(
        np.count_nonzero(
            (coverage >= policy.merged_coverage).all(axis=0)
            & (pairwise_iou(envelope, candidates)[0] >= policy.merged_envelope_iou)
        )
    )


class _MissRun(NamedTuple):
    start_row: int
    samples: int
    to_hit_sec: float | None
    left_censored: bool


def _miss_runs(cohort: TemporalReference, hit: Mask) -> list[_MissRun]:
    runs = []
    for span in cohort.spans:
        misses = np.r_[False, ~hit[span], False]
        bounds = np.flatnonzero(misses[1:] != misses[:-1]).reshape(-1, 2)
        for start, end in bounds:
            row = span[start]
            elapsed = (
                float(cohort.times[span[end]] - cohort.times[row])
                if end < len(span)
                else None
            )
            runs.append(_MissRun(row, int(end - start), elapsed, start == 0))
    return runs


def _recoveries(
    cohort: TemporalReference, hit: Mask
) -> dict[ReferenceState, list[tuple[int, float | None]]]:
    reports: dict[ReferenceState, list[tuple[int, float | None]]] = {}
    for state, starts in cohort.recoveries.items():
        results = []
        for start in starts:
            row = start
            while row != _MISSING and not hit[row]:
                row = cohort.successor[row]
            delay = (
                None
                if row == _MISSING
                else float(cohort.times[row] - cohort.times[start])
            )
            results.append((start, delay))
        reports[state] = results
    return reports


def _distribution(values: Sequence[float] | Floats) -> dict[str, int | float | None]:
    array = np.asarray(values, dtype=np.float64)
    return {**describe(array), "max": float(array.max()) if array.size else None}


def summarize_residuals(
    cohort: TemporalReference,
    matched_boxes: Floats,
    *,
    end_mask: Mask | None = None,
    common_hits: Mask | None = None,
) -> dict[str, Any]:
    """Subtract reference motion before normalizing, over adjacent matched samples."""
    planned = cohort.predecessor != _MISSING
    if end_mask is not None:
        planned &= end_mask
    after = np.flatnonzero(planned)
    before = cohort.predecessor[after]
    matched = np.isfinite(matched_boxes).all(axis=1)
    if common_hits is not None:
        matched &= common_hits
    keep = matched[before] & matched[after]
    before, after = before[keep], after[keep]
    r0, r1 = cohort.boxes[before], cohort.boxes[after]
    p0, p1 = matched_boxes[before], matched_boxes[after]
    center = (_center(p1) - _center(p0)) - (_center(r1) - _center(r0))
    center_norm = np.linalg.norm(center, axis=1) / ((_height(r1) + _height(r0)) / 2)
    scale0 = np.log((p0[:, 2:] - p0[:, :2]) / (r0[:, 2:] - r0[:, :2]))
    scale1 = np.log((p1[:, 2:] - p1[:, :2]) / (r1[:, 2:] - r1[:, :2]))
    width, height = np.abs(scale1 - scale0).T
    return {
        "eligible_pairs": int(planned.sum()),
        "matched_pairs": int(keep.sum()),
        "center_displacement_error_in_heights": _distribution(center_norm),
        "absolute_delta_log_width_ratio": _distribution(width),
        "absolute_delta_log_height_ratio": _distribution(height),
    }


def _temporal_summary(
    cohort: TemporalReference,
    matched_boxes: Floats,
    runs: list[_MissRun],
    recoveries: Mapping[ReferenceState, list[tuple[int, float | None]]],
    group: Mask,
) -> dict[str, Any]:
    selected = [run for run in runs if group[run.start_row]]
    complete = [
        run for run in selected if not run.left_censored and run.to_hit_sec is not None
    ]
    durations = [run.to_hit_sec for run in complete if run.to_hit_sec is not None]
    recovery_summaries = {}
    for state in ReferenceState:
        events = [seconds for row, seconds in recoveries.get(state, ()) if group[row]]
        delays = [seconds for seconds in events if seconds is not None]
        recovery_summaries[state.value] = {
            "opportunities": len(events),
            "right_censored": len(events) - len(delays),
            "seconds_to_hit": _distribution(delays),
        }
    return {
        "miss_runs": {
            "all_runs": len(selected),
            "completed": len(complete),
            "left_censored": sum(run.left_censored for run in selected),
            "right_censored": sum(run.to_hit_sec is None for run in selected),
            "observed_scoring_samples_all_runs": _distribution(
                [run.samples for run in selected]
            ),
            "missed_scoring_samples": _distribution([run.samples for run in complete]),
            "seconds_first_miss_to_next_hit": _distribution(durations),
        },
        "reference_state_recovery": recovery_summaries,
        "residuals": summarize_residuals(cohort, matched_boxes, end_mask=group),
    }


def _identity(
    cohort: TemporalReference, hit: Mask, ids: NDArray[np.int64]
) -> dict[str, Any]:
    switches = adjacent = fragments = recapture_switches = between_hits = 0
    for span in cohort.spans:
        locations = np.flatnonzero(hit[span])
        matched_ids = ids[span[locations]]
        comparable = (matched_ids[1:] >= 0) & (matched_ids[:-1] >= 0)
        changed = matched_ids[1:] != matched_ids[:-1]
        has_gap = np.diff(locations) > 1
        adjacent += int((comparable & ~has_gap).sum())
        switches += int((comparable & ~has_gap & changed).sum())
        between_hits += int(comparable.sum())
        fragments += int((comparable & has_gap).sum())
        recapture_switches += int((comparable & has_gap & changed).sum())

    consistency = []
    for key, rows in sorted(cohort.cluster_rows.items()):
        matches = ids[rows]
        counts = Counter(matches[matches >= 0].tolist())
        total = counts.total()
        dominant = max(counts.values(), default=0)
        consistency.append(
            {
                **key._asdict(),
                "matched_observations_with_id": total,
                "dominant_id_observations": dominant,
                "consistency": _ratio(dominant, total),
            }
        )
    total = sum(row["matched_observations_with_id"] for row in consistency)
    dominant = sum(row["dominant_id_observations"] for row in consistency)
    return {
        "switches": switches,
        "adjacent_matched_transitions_with_id": adjacent,
        "switch_rate": _ratio(switches, adjacent),
        "fragmentations": fragments,
        "between_match_intervals_with_id": between_hits,
        "fragmentation_rate": _ratio(fragments, between_hits),
        "recapture_id_changes": recapture_switches,
        "matched_observations_with_id": total,
        "id_consistency": _ratio(dominant, total),
        "by_clip_camera_player": consistency,
    }
