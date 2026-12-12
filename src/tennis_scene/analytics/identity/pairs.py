"""Frame-limited global identities, court partnerships and scoring anchors."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from math import ceil
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.tennis_scene.player_identity_schema import (
    PlayerIdentityRow,
    validate_player_identity_rows,
)
from src.tennis_scene.schema import SceneResult

MAPPING_VERSION = "s3_identity.v1"
ASSIGNMENT_VERSION = "s3_court_pairs.v2"
PREVIOUS_ASSIGNMENT_VERSION = "s3_court_pairs.v1"
ASSIGNMENT_VERSIONS = (PREVIOUS_ASSIGNMENT_VERSION, ASSIGNMENT_VERSION)
NET_DEADBAND_M = 0.35
MIN_STABLE_SECONDS = 0.25
MAX_BRIDGED_GAP_SECONDS = 0.25
# The player-root triangulation in the reconstruction pipeline uses this speed limit.
MAX_PLAYER_SPEED_MPS = 12.0

Members = tuple[str, ...]
Partition = tuple[Members, Members]


def strict_identity_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Serve positions are supplemental observations, independent of the identity decision."""
    return {key: value for key, value in evidence.items() if key != "serve_root_xy_m"}


def active_pair_assignments(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use the complete v2 assignment for each clip that has been upgraded."""
    upgraded = {row["clip_id"] for row in rows if row["assignment_version"] == ASSIGNMENT_VERSION}
    return [
        row for row in rows
        if row["assignment_version"] != PREVIOUS_ASSIGNMENT_VERSION or row["clip_id"] not in upgraded
    ]


@dataclass(frozen=True)
class IdentitySpan:
    local_index: int
    track_id: int
    start: int
    end: int
    global_id: str | None
    evidence: dict[str, Any]


def _intervals(
    row: PlayerIdentityRow, frames: int
) -> Iterator[tuple[int, int, int | None]]:
    cursor = 0
    for index, interval in sorted(
        enumerate(row["frame_intervals"]), key=lambda item: item[1]["start_frame"]
    ):
        start, end = interval["start_frame"], interval["end_frame"]
        if cursor < start:
            yield cursor, start, None
        yield start, end, index
        cursor = end
    if cursor < frames:
        yield cursor, frames, None


def _matches_observed_tracks(rows: list[PlayerIdentityRow], track_ids: list[int]) -> bool:
    return track_ids == [row["player_track_id"] for row in rows]


def _sidecar_spans(
    clip_id: str,
    frames: int,
    rows: list[PlayerIdentityRow],
    *,
    include_frame_intervals: bool,
) -> list[IdentitySpan]:
    spans = []
    for row in rows:
        p, track = row["local_player_index"], row["player_track_id"]
        intervals = (
            _intervals(row, frames) if include_frame_intervals else ((0, frames, None),)
        )
        for start, end, index in intervals:
            gid = (
                row["global_player_id"] if index is None
                else row["frame_intervals"][index]["global_player_id"]
            )
            evidence: dict[str, Any] = {
                "local_player_index": p,
                "sidecar_row": {"clip_id": clip_id, "local_player_index": p},
                "identity_status": row["status"],
                "purity": row["purity"],
                "reason": (
                    "mixed_track_gap" if index is None and row["status"] == "mixed_track"
                    else row["reason"]
                ),
            }
            if include_frame_intervals:
                evidence["sidecar_frame_interval_index"] = index
            spans.append(IdentitySpan(p, track, start, end, gid, evidence))
    return spans


def auto_link_spans(
    clip_id: str,
    scene: SceneResult,
    sidecars: PlayerIdentitySidecars,
) -> list[IdentitySpan]:
    """Read automatic identities that cover the entire observed track."""
    rows = sidecars.per_clip[clip_id]
    ids = scene.player_track_ids
    if (
        sidecars.links["source"] != "auto_link"
        or ids is None
        or not _matches_observed_tracks(rows, ids.tolist())
        or any(
            row["status"] not in ("accepted", "unresolved") or row["frame_intervals"]
            for row in rows
        )
    ):
        raise ValueError(f"{clip_id}: auto_link identities differ from the observed P axis")
    return _sidecar_spans(clip_id, scene.num_frames, rows, include_frame_intervals=False)


def sidecar_identity_spans(
    clip_id: str,
    frames: int,
    track_ids: list[int],
    sidecars: PlayerIdentitySidecars,
) -> list[IdentitySpan]:
    """Read frame-limited identities directly against the observed P axis."""
    return reference_identity_spans(clip_id, frames, track_ids, sidecars.per_clip[clip_id], sidecars.registry["registry_ids"])


def reference_identity_spans(
    clip_id: str, frames: int, track_ids: list[int], references: object, registry: list[str],
) -> list[IdentitySpan]:
    rows = validate_player_identity_rows(
        references,
        registry,
        location=clip_id,
        frames=frames,
    )
    if not _matches_observed_tracks(rows, track_ids):
        raise ValueError(f"{clip_id}: identity sidecar differs from observed track IDs")
    return _sidecar_spans(clip_id, frames, rows, include_frame_intervals=True)


def identity_spans(scene: SceneResult) -> list[IdentitySpan]:
    """Compress checked frame IDs, preserving mixed-track intervals and gaps."""
    identities = scene.metadata["player_identities"]
    per_player = identities["per_player"]
    registry = identities["registry_ids"]
    track_slots = scene.player_global_id_index
    frame_slots = scene.player_frame_global_id_index
    scores, margins = scene.player_identity_score, scene.player_identity_margin
    assert track_slots is not None and frame_slots is not None
    assert scores is not None and margins is not None
    spans = []
    for p, row in enumerate(per_player):
        for start, end, interval_index in _intervals(row, scene.num_frames):
            slot = int(frame_slots[p, start])
            spans.append(
                IdentitySpan(
                    p,
                    row["player_track_id"],
                    start,
                    end,
                    registry[slot] if slot >= 0 else None,
                    {
                        "local_player_index": p,
                        "sidecar_row": {
                            "clip_id": scene.metadata["dataset_clip_id"],
                            "local_player_index": p,
                        },
                        "sidecar_frame_interval_index": interval_index,
                        "identity_status": row["status"],
                        "purity": row["purity"],
                        "reason": "mixed_track_gap"
                        if slot < 0 and row["status"] == "mixed_track"
                        else row["reason"],
                        "player_global_id_index": int(track_slots[p]),
                        "player_frame_global_id_index": slot,
                        "score": float(scores[p]),
                        "margin": float(margins[p]),
                    },
                )
            )
    return spans


@dataclass(frozen=True)
class CourtSpan:
    start: int
    end: int
    negative_slots: tuple[int, ...] = ()
    positive_slots: tuple[int, ...] = ()
    reason: str | None = None
    bridged_gaps: tuple[tuple[int, int], ...] = ()

    def members(self, identities: list[IdentitySpan]) -> Partition:
        return _members(identities, self.negative_slots), _members(
            identities, self.positive_slots
        )

    def partition(self, identities: list[IdentitySpan]) -> Partition:
        left, right = self.members(identities)
        return (left, right) if left < right else (right, left)


def _members(identities: list[IdentitySpan], slots: tuple[int, ...]) -> Members:
    members = [identities[i].global_id for i in slots]
    return tuple(sorted(gid for gid in members if gid is not None))


def stable_court_spans(
    scene: SceneResult,
    identities: list[IdentitySpan],
    *,
    net_deadband_m: float = NET_DEADBAND_M,
    min_stable_seconds: float = MIN_STABLE_SECONDS,
    bridge_short_gaps: bool = False,
) -> list[CourtSpan]:
    """Find observed rosters and optionally bridge short gaps in doubles."""
    size = scene.metadata.get("players_per_side")
    if type(size) is not int or size not in (1, 2):
        raise ValueError("Identity benchmark requires players_per_side of 1 or 2")
    valid = scene.player_valid
    assert valid is not None
    return stable_roster_spans(
        scene.player_position, valid, identities, fps=scene.fps, size=size,
        net_deadband_m=net_deadband_m, min_stable_seconds=min_stable_seconds,
        bridge_short_gaps=bridge_short_gaps,
    )


def stable_roster_spans(
    roots: NDArray[np.float32],
    valid: NDArray[np.bool_],
    identities: list[IdentitySpan],
    *,
    fps: float,
    size: int,
    net_deadband_m: float = NET_DEADBAND_M,
    min_stable_seconds: float = MIN_STABLE_SECONDS,
    bridge_short_gaps: bool = False,
) -> list[CourtSpan]:
    """Apply the S3 roster rule to court-space root arrays."""
    y = roots[:, :, 1]
    side = np.where(valid & (np.abs(y) >= net_deadband_m), np.sign(y), 0)
    slots = np.empty_like(y, dtype=np.int32)
    for i, identity in enumerate(identities):
        slots[identity.local_index, identity.start : identity.end] = i

    def frame_state(frame: int) -> tuple[tuple[int, ...], tuple[int, ...], str | None]:
        negative = tuple(int(i) for i in slots[side[:, frame] == -1, frame])
        positive = tuple(int(i) for i in slots[side[:, frame] == 1, frame])
        members = [identities[i].global_id for i in (*negative, *positive)]
        if None in members:
            return (), (), "global_identity_unresolved"
        if len(members) != len(set(members)):
            return (), (), "duplicate_global_identity"
        if len(negative) != size or len(positive) != size:
            return (), (), "court_roster_incomplete"
        return negative, positive, None

    minimum = max(2, ceil(fps * min_stable_seconds))
    result: list[CourtSpan] = []
    start = 0
    for (negative, positive, reason), frames in groupby(
        (frame_state(frame) for frame in range(roots.shape[1])),
    ):
        end = start + sum(1 for _ in frames)
        if reason:
            result.append(CourtSpan(start, end, reason=reason))
        elif end - start < minimum:
            result.append(CourtSpan(start, end, reason="court_roster_not_stable"))
        else:
            result.append(CourtSpan(start, end, negative, positive))
        start = end
    if bridge_short_gaps and size == 2:
        return _bridge_roster_gaps(result, identities, y, side, fps)
    return result


def _can_bridge_gap(
    before: CourtSpan,
    after: CourtSpan,
    identities: list[IdentitySpan],
    y: NDArray[np.float32],
    side: NDArray[np.float32],
    fps: float,
) -> bool:
    start, end = before.end, after.start
    if (end - start) / fps > MAX_BRIDGED_GAP_SECONDS:
        return False
    # The same identity maps must cover the entire span cited by the pair rows.
    if (before.negative_slots, before.positive_slots) != (
        after.negative_slots, after.positive_slots
    ):
        return False
    negative = [identities[i].local_index for i in before.negative_slots]
    positive = [identities[i].local_index for i in before.positive_slots]
    players = negative + positive
    # A player on the same side at both boundaries has to reach the net and
    # return. Include the frame step from the last observed frame to the gap.
    distance_to_cross_and_return = np.abs(y[players, start - 1]) + np.abs(y[players, end])
    elapsed = (end - start + 1) / fps
    if distance_to_cross_and_return.min() <= elapsed * MAX_PLAYER_SPEED_MPS:
        return False

    expected = np.zeros((y.shape[0], 1), dtype=np.int8)
    expected[negative] = -1
    expected[positive] = 1
    observed = side[:, start:end]
    return not np.any((observed != 0) & (observed != expected))


def _bridge_roster_gaps(
    spans: list[CourtSpan],
    identities: list[IdentitySpan],
    y: NDArray[np.float32],
    side: NDArray[np.float32],
    fps: float,
) -> list[CourtSpan]:
    result: list[CourtSpan] = []
    gap: list[CourtSpan] = []
    for span in spans:
        if span.reason is not None:
            gap.append(span)
            continue
        if (
            gap and result
            and all(item.reason in ("court_roster_incomplete", "court_roster_not_stable") for item in gap)
            and _can_bridge_gap(result[-1], span, identities, y, side, fps)
        ):
            before = result[-1]
            result[-1] = replace(
                before, end=span.end,
                bridged_gaps=(*before.bridged_gaps, (before.end, span.start)),
            )
        else:
            result.extend(gap)
            result.append(span)
        gap.clear()
    result.extend(gap)
    return result


def pair_key(members: Members) -> str:
    if len(members) == 1:
        return members[0]
    return json.dumps(members, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class TeamAnchor:
    members: Members
    opponent: Members
    server_team: str
    evidence: dict[str, Any]
    conflict: str | None = None


@dataclass(frozen=True)
class TeamResolution:
    teams: dict[Members, str]
    anchors: tuple[TeamAnchor, ...]
    reason: str | None

    def evidence_for(self, members: Members) -> dict[str, Any]:
        related = [a for a in self.anchors if members in (a.members, a.opponent)]
        evidence = [a.evidence for a in related if a.conflict]
        if not evidence and related:
            if self.reason == "conflicting_scoring_anchors":
                # Retain a witness from each opposing vote.
                by_vote = {
                    a.server_team
                    if a.members == members
                    else _opponent(a.server_team): a.evidence
                    for a in reversed(related)
                }
                evidence = list(by_vote.values())
            else:
                evidence = [related[0].evidence]
        return {"anchor_count": len(related), "anchors": evidence}


def _opponent(team: str) -> str:
    return "B" if team == "A" else "A"


def resolve_teams(
    partitions: set[Partition], anchors: tuple[TeamAnchor, ...]
) -> TeamResolution:
    """Use unanimous match anchors and keep court sides independent of A/B."""
    if len(partitions) > 1:
        return TeamResolution({}, anchors, "conflicting_match_rosters")
    if not anchors:
        return TeamResolution({}, anchors, "no_confirmed_scoring_anchor")
    votes: dict[Members, set[str]] = defaultdict(set)
    for anchor in anchors:
        votes[anchor.members].add(anchor.server_team)
        votes[anchor.opponent].add(_opponent(anchor.server_team))
    if any(a.conflict for a in anchors) or any(
        len(labels) != 1 for labels in votes.values()
    ):
        return TeamResolution({}, anchors, "conflicting_scoring_anchors")
    return TeamResolution(
        {members: next(iter(labels)) for members, labels in votes.items()},
        anchors,
        None,
    )
