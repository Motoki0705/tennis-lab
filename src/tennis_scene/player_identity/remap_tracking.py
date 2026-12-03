"""Transfer independent clip GT across tracking revisions using detector rows."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import groupby
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_identity_schema import (
    PlayerIdentityInterval,
    PlayerIdentityRow,
    validate_player_identity_rows,
)
from src.utils.io import json_value

if TYPE_CHECKING:
    from src.tennis_scene.multiview_tracking.schema import PoseTracks


@dataclass(frozen=True)
class SelectedTrackRows:
    camera_ids: tuple[str, ...]
    track_ids: NDArray[np.int32]
    source_rows: NDArray[np.int64]  # P,V,T
    present: NDArray[np.bool_]  # P,T, includes interpolated samples

    @classmethod
    def from_tracks(cls, tracks: PoseTracks) -> SelectedTrackRows:
        """Use the same sorted selected IDs as the multiview scene input adapter."""
        ids = np.asarray(tracks.selection.selected_track_ids, dtype=np.int32)
        frames = len(tracks.frame_offsets) - 1
        sample_frames: NDArray[np.int64] = np.repeat(
            np.arange(frames, dtype=np.int64), np.diff(tracks.frame_offsets)
        )
        selected = np.isin(tracks.track_ids, ids)
        rows: NDArray[np.int64] = np.full(
            (len(ids), len(tracks.camera_ids), frames), -1, dtype=np.int64
        )
        present: NDArray[np.bool_] = np.zeros((len(ids), frames), dtype=bool)
        p = np.searchsorted(ids, tracks.track_ids[selected])
        t = sample_frames[selected]
        rows[p, :, t] = tracks.source_rows[selected]
        present[p, t] = True
        return cls(tracks.camera_ids, ids, rows, present)


@dataclass(frozen=True)
class VisualReview:
    player_track_id: int
    start_frame: int
    end_frame: int
    global_player_id: str | None
    evidence: str


@dataclass(frozen=True)
class _FrameEvidence:
    kind: str
    reason: str
    global_player_id: str | None = None
    candidate_global_player_ids: tuple[str, ...] = ()
    old_track_cameras: tuple[tuple[int, tuple[str, ...]], ...] = ()
    review_evidence: str | None = None
    overlap_reason: str | None = None


@dataclass(frozen=True)
class ClipRemap:
    per_player: list[PlayerIdentityRow]
    audit_by_track: list[dict[str, Any]]
    duplicate_gt_ids: dict[str, list[int]]


def _frame_labels(truth: list[PlayerIdentityRow], frames: int) -> NDArray[np.object_]:
    labels: NDArray[np.object_] = np.full((len(truth), frames), None, dtype=object)
    for p, row in enumerate(truth):
        labels[p, :] = row["global_player_id"]
        for interval in row["frame_intervals"]:
            labels[p, interval["start_frame"] : interval["end_frame"]] = interval[
                "global_player_id"
            ]
    return labels


def _frame_overlap(
    old: SelectedTrackRows,
    old_labels: NDArray[np.object_],
    shared: NDArray[np.bool_],
    supported_views: NDArray[np.bool_],
    frame: int,
) -> _FrameEvidence:
    matched = np.flatnonzero(shared.any(axis=1))
    if not matched.size:
        return _FrameEvidence("unverified", "no_v5_overlap")
    labels = old_labels[matched, frame].tolist()
    identities = tuple(sorted({label for label in labels if label is not None}))
    support = tuple(
        (
            int(old.track_ids[p]),
            tuple(old.camera_ids[v] for v in np.flatnonzero(shared[p])),
        )
        for p in matched
    )
    if len(identities) > 1:
        reason = "conflicting_v5_gt_ids"
    elif None in labels:
        reason = "v5_frame_unassigned"
    elif not np.array_equal(shared.any(axis=0), supported_views):
        reason = "partial_v5_overlap"
    else:
        return _FrameEvidence(
            "v5_overlap", "matching_source_rows", identities[0], identities, support
        )
    return _FrameEvidence(
        "unverified",
        reason,
        candidate_global_player_ids=identities,
        old_track_cameras=support,
    )


def _apply_visual_review(
    evidence: list[list[_FrameEvidence]],
    new: SelectedTrackRows,
    observed: NDArray[np.bool_],
    registry_ids: list[str],
    reviews: tuple[VisualReview, ...],
) -> None:
    p_for_id = {int(track_id): p for p, track_id in enumerate(new.track_ids)}
    reviewed = np.zeros_like(observed)
    for item in reviews:
        p = p_for_id.get(item.player_track_id)
        start, stop = item.start_frame, item.end_frame
        if (
            type(item.player_track_id) is not int
            or p is None
            or type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= observed.shape[1]
            or not observed[p, start:stop].all()
            or reviewed[p, start:stop].any()
            or (
                item.global_player_id is not None
                and item.global_player_id not in registry_ids
            )
            or not isinstance(item.evidence, str)
            or not item.evidence.strip()
        ):
            raise ValueError(
                f"Invalid or overlapping visual review for track {item.player_track_id}"
            )
        reviewed[p, start:stop] = True
        for f in range(start, stop):
            evidence[p][f] = replace(
                evidence[p][f],
                kind="visual_review",
                reason=(
                    "visual_review_inconclusive"
                    if item.global_player_id is None
                    else "independent_4view_review"
                ),
                global_player_id=item.global_player_id,
                review_evidence=item.evidence,
                overlap_reason=evidence[p][f].reason,
            )


def _duplicates(
    evidence: list[list[_FrameEvidence]], ids: NDArray[np.int32]
) -> dict[str, list[int]]:
    clip_claims: dict[str, set[int]] = defaultdict(set)
    for frame, claims in enumerate(zip(*evidence, strict=True)):
        frame_claims: dict[str, list[int]] = defaultdict(list)
        for p, claim in enumerate(claims):
            if claim.global_player_id is not None:
                frame_claims[claim.global_player_id].append(p)
                clip_claims[claim.global_player_id].add(int(ids[p]))
        for players in frame_claims.values():
            if len(players) > 1:
                for p in players:
                    evidence[p][frame] = replace(
                        evidence[p][frame],
                        kind="unverified",
                        reason="duplicate_gt_id_in_frame",
                        global_player_id=None,
                    )
    return {
        gid: sorted(tracks)
        for gid, tracks in sorted(clip_claims.items())
        if len(tracks) > 1
    }


def _intervals(evidence: list[_FrameEvidence]) -> list[PlayerIdentityInterval]:
    intervals: list[PlayerIdentityInterval] = []
    start = 0
    for gid, group in groupby(evidence, key=lambda item: item.global_player_id):
        stop = start + sum(1 for _ in group)
        if gid is not None:
            intervals.append(
                {"start_frame": start, "end_frame": stop, "global_player_id": gid}
            )
        start = stop
    return intervals


def _track_result(
    p: int,
    track_id: int,
    evidence: list[_FrameEvidence],
    observed: NDArray[np.bool_],
    duplicates: list[str],
) -> tuple[PlayerIdentityRow, dict[str, Any]]:
    intervals = _intervals(evidence)
    identities = {interval["global_player_id"] for interval in intervals}
    unknown_frames = sum(
        is_observed and item.global_player_id is None
        for is_observed, item in zip(observed.tolist(), evidence, strict=True)
    )
    global_id = None
    if len(identities) > 1:
        status, purity, reason = "mixed_track", "mixed", "multiple_gt_ids"
    elif duplicates:
        status, purity, reason = "unresolved", "unknown", "duplicate_gt_id_in_clip"
    elif len(identities) == 1 and not unknown_frames:
        status, purity, reason = "accepted", "pure", "all_observed_frames_supported"
        global_id = identities.pop()
    else:
        status, purity, reason = (
            "unresolved",
            "unknown",
            (
                "unverified_observed_frames"
                if observed.any()
                else "no_selected_observations"
            ),
        )
    row: PlayerIdentityRow = {
        "local_player_index": p,
        "player_track_id": track_id,
        "status": status,
        "global_player_id": global_id,
        "purity": purity,
        "frame_intervals": intervals if status == "mixed_track" else [],
        "reason": reason,
    }
    spans = []
    start = 0
    for item, group in groupby(evidence):
        stop = start + sum(1 for _ in group)
        spans.append({"start_frame": start, "end_frame": stop, **json_value(item)})
        start = stop
    review_reasons = Counter(
        item.reason
        for is_observed, item in zip(observed.tolist(), evidence, strict=True)
        if is_observed and item.global_player_id is None
    )
    review_mask = observed & np.asarray(
        [item.global_player_id is None for item in evidence]
    )
    review_intervals = np.flatnonzero(
        np.diff(np.r_[False, review_mask, False])
    ).reshape(-1, 2)
    audit = {
        "local_player_index": p,
        "player_track_id": track_id,
        "observed_frames": int(observed.sum()),
        "unknown_observed_frames": unknown_frames,
        "duplicate_gt_ids": duplicates,
        "unknown_observed_frames_by_reason": dict(review_reasons),
        "unknown_observed_intervals": review_intervals.tolist(),
        "frame_evidence": spans,
    }
    return row, audit


def remap_clip(
    new: SelectedTrackRows,
    old: SelectedTrackRows,
    old_gt: list[PlayerIdentityRow],
    registry_ids: list[str],
    *,
    visual_reviews: tuple[VisualReview, ...] = (),
) -> ClipRemap:
    """Use exact same-camera, same-frame detector rows as identity evidence."""
    frames = new.source_rows.shape[2]
    if (
        new.camera_ids != old.camera_ids
        or new.source_rows.shape[1:] != old.source_rows.shape[1:]
        or old.track_ids.tolist() != [row["player_track_id"] for row in old_gt]
    ):
        raise ValueError("Tracking camera, frame or old GT P axes disagree")
    validate_player_identity_rows(
        old_gt, registry_ids, location="old GT", frames=frames
    )
    observed_views = new.source_rows >= 0
    observed = observed_views.any(axis=1)
    old_labels = _frame_labels(old_gt, frames)
    shared = observed_views[:, None, :, :] & (
        new.source_rows[:, None] == old.source_rows[None]
    )
    evidence = [
        [
            _frame_overlap(
                old, old_labels, shared[p, :, :, f], observed_views[p, :, f], f
            )
            if observed[p, f]
            else _FrameEvidence(
                "unverified", "tracking_gap" if new.present[p, f] else "outside_track"
            )
            for f in range(frames)
        ]
        for p in range(len(new.track_ids))
    ]
    _apply_visual_review(evidence, new, observed, registry_ids, visual_reviews)
    duplicates = _duplicates(evidence, new.track_ids)
    per_player = []
    audit = []
    for p, track_id in enumerate(new.track_ids.tolist()):
        row, record = _track_result(
            p,
            track_id,
            evidence[p],
            observed[p],
            [gid for gid, ids in duplicates.items() if track_id in ids],
        )
        per_player.append(row)
        audit.append(record)
    validate_player_identity_rows(
        per_player, registry_ids, location="remapped GT", frames=frames
    )
    return ClipRemap(per_player, audit, duplicates)
