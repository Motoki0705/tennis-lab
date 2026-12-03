"""Frame-limited global identities, court partnerships and scoring anchors."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import ceil
from typing import Any

import numpy as np

from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.tennis_scene.schema import SceneResult

MAPPING_VERSION = "s3_identity.v1"
ASSIGNMENT_VERSION = "s3_court_pairs.v1"
NET_DEADBAND_M = 0.35
MIN_STABLE_SECONDS = 0.25

Members = tuple[str, ...]
Partition = tuple[Members, Members]


@dataclass(frozen=True)
class IdentitySpan:
    local_index: int
    track_id: int
    start: int
    end: int
    global_id: str | None
    evidence: dict[str, Any]


def auto_link_spans(
    clip_id: str, scene: SceneResult, sidecars: PlayerIdentitySidecars,
) -> list[IdentitySpan]:
    links = sidecars.per_clip[clip_id]
    ids = scene.player_track_ids
    if (
        sidecars.links["source"] != "auto_link" or ids is None
        or ids.tolist() != [link["player_track_id"] for link in links]
        or any(link["status"] not in ("accepted", "unresolved") or link["frame_intervals"] for link in links)
    ):
        raise ValueError(f"{clip_id}: auto_link identities differ from the observed P axis")
    return [
        IdentitySpan(
            link["local_player_index"], link["player_track_id"],
            0, scene.num_frames, link["global_player_id"],
            {
                "local_player_index": link["local_player_index"],
                "sidecar_row": {"clip_id": clip_id, "local_player_index": link["local_player_index"]},
                "identity_status": link["status"],
                "purity": link["purity"],
                "reason": link["reason"],
            },
        )
        for link in links
    ]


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
        cursor = 0
        intervals: list[tuple[int, int, int | None]] = []
        for index, interval in sorted(
            enumerate(row["frame_intervals"]),
            key=lambda item: item[1]["start_frame"],
        ):
            start, end = interval["start_frame"], interval["end_frame"]
            if cursor < start:
                intervals.append((cursor, start, None))
            intervals.append((start, end, index))
            cursor = end
        if cursor < scene.num_frames:
            intervals.append((cursor, scene.num_frames, None))
        for start, end, interval_index in intervals:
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
) -> list[CourtSpan]:
    """Require a contiguous, fully observed roster with a fixed grouping."""
    size = scene.metadata.get("players_per_side")
    if type(size) is not int or size not in (1, 2):
        raise ValueError("Identity benchmark requires players_per_side of 1 or 2")
    valid = scene.player_valid
    assert valid is not None
    y = scene.player_position[:, :, 1]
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

    minimum = max(2, ceil(scene.fps * min_stable_seconds))
    result: list[CourtSpan] = []
    start = 0
    for (negative, positive, reason), frames in groupby(
        (frame_state(frame) for frame in range(scene.num_frames)),
    ):
        end = start + sum(1 for _ in frames)
        if reason:
            result.append(CourtSpan(start, end, reason=reason))
        elif end - start < minimum:
            result.append(CourtSpan(start, end, reason="court_roster_not_stable"))
        else:
            result.append(CourtSpan(start, end, negative, positive))
        start = end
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
