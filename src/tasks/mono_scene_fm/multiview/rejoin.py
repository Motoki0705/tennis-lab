"""Continue a chosen player with a track that the selection of the clip left out.

The selection asks for a quarter of the clip, and tracks are not linked over more than
1.5 s. A player who leaves the pictures for longer comes back with a new ID, and the
shorter of the two tracks is lost. It is taken back only where one camera follows the
same box from one track to the other.

Every other track that could fill a gap of a player stays out, with the reason. The
lengths of the bones cannot decide: on the 55 Meiji-3 clips two parts of one player often
differ as much as two persons do.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_tracking.schema import (
    PlayerDecision,
    PoseTracks,
    SampleEvent,
    SelectionReason,
    TrackEnd,
)
from src.tennis_scene.multiview_tracking.selection import (
    COURT_HALF_X_M,
    COURT_HALF_Y_M,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.utils.schema.court import HALF_SINGLES_WIDTH

from ..features.inputs import Row

Join: TypeAlias = Callable[[PoseTracks, tuple[PersonDetectionOutput, ...]], PoseTracks]


@dataclass(frozen=True)
class RejoinRule:
    min_seconds: float = 0.25  # observed, of a track that is looked at
    on_side: float = 0.9  # part of its frames on its side of the net
    # From one frame to the next, the box that a camera follows.
    overlap: float = 0.5  # intersection over union
    next_best: float = 0.2  # any other box overlaps this much less
    missing: int = 6  # frames without a box in between


RULE = RejoinRule()


def frames_of(tracks: PoseTracks) -> NDArray[np.int64]:
    count = np.diff(tracks.frame_offsets)
    result: NDArray[np.int64] = np.repeat(np.arange(len(count)), count)
    return result


def overlaps(
    box: NDArray[np.float32], others: NDArray[np.float32]
) -> NDArray[np.float64]:
    low, high = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=1)
    area = np.prod(box[2:] - box[:2]) + np.prod(others[:, 2:] - others[:, :2], axis=1)
    result: NDArray[np.float64] = shared / np.maximum(area - shared, 1e-9)
    return result


def follows(
    detection: PersonDetectionOutput,
    start: tuple[int, int],
    end: tuple[int, int],
    rule: RejoinRule,
) -> bool:
    """One box after the other leads from the detection ``start`` to ``end``.

    Both are (frame, row). The way ends where two boxes compete for the next step.
    """
    (frame, row), (last, goal) = start, end
    lost = 0
    for now in range(frame + 1, last + 1):
        rows = np.arange(*detection.frame_offsets[now : now + 2])
        share = overlaps(detection.boxes_xyxy[row], detection.boxes_xyxy[rows])
        order = np.argsort(-share)
        if not len(rows) or share[order[0]] < rule.overlap:
            lost += 1
            if lost > rule.missing:
                return False
            continue
        if len(rows) > 1 and share[order[1]] > share[order[0]] - rule.next_best:
            return False
        row, lost = int(rows[order[0]]), 0
    return row == goal and lost == 0


def bridges(
    tracks: PoseTracks,
    detections: Sequence[PersonDetectionOutput],
    before: NDArray[np.int64],
    after: NDArray[np.int64],
    rule: RejoinRule,
) -> list[str]:
    """Cameras that follow the person from the samples ``before`` to ``after``."""
    frames = frames_of(tracks)
    found = []
    for v, detection in enumerate(detections):
        a = before[tracks.source_rows[before, v] >= 0]
        b = after[tracks.source_rows[after, v] >= 0]
        if (
            len(a)
            and len(b)
            and follows(
                detection,
                (int(frames[a[-1]]), int(tracks.source_rows[a[-1], v])),
                (int(frames[b[0]]), int(tracks.source_rows[b[0], v])),
                rule,
            )
        ):
            found.append(detection.camera_id)
    return found


def counted(torso: NDArray[np.float32], reason: SelectionReason) -> PlayerDecision:
    """The samples ``torso`` of a track, counted as the selection counts them."""
    x, y = torso[:, :2].T
    court = (np.abs(x) <= COURT_HALF_X_M) & (np.abs(y) <= COURT_HALF_Y_M)
    near, far = (int((court & side).sum()) for side in (y < 0, y > 0))
    return PlayerDecision(
        observed_frames=len(torso),
        court_frames=int(court.sum()),
        side_frames=(near, far),
        alley_frames=int((court & (np.abs(x) > HALF_SINGLES_WIDTH)).sum()),
        side=int(np.sign(far - near)),
        motion_m=0.0,
        motion_pairs=0,
        rank_score=0.0,
        reason=reason,
    )


def summed(parts: Sequence[tuple[int, PlayerDecision]], of: int) -> PlayerDecision:
    """``parts`` are (1 or -1, evidence). The rest is that of the part ``of``."""

    def total(name: str) -> int:
        return sum(sign * int(getattr(part, name)) for sign, part in parts)

    near, far = (sum(sign * d.side_frames[i] for sign, d in parts) for i in (0, 1))
    observed = total("observed_frames")
    return replace(
        parts[of][1],
        observed_frames=observed,
        court_frames=total("court_frames"),
        side_frames=(near, far),
        alley_frames=total("alley_frames"),
        motion_pairs=min(total("motion_pairs"), observed),
    )


def joined(
    tracks: PoseTracks,
    lost: int,
    player: int,
    strange: NDArray[np.bool_] | None = None,
) -> PoseTracks:
    """``tracks`` whose player ``player`` has the samples of ``lost`` too.

    Nothing is interpolated: the frames between the two hold no joints. The observed
    samples ``strange`` of both tracks are not the player's. They are what is left of
    ``lost``, because every 3D candidate belongs to a track. The other track has to be
    observed in each of their frames.
    """
    frames, old = frames_of(tracks), tracks.track_ids
    if strange is None:
        strange = np.zeros(len(old), bool)
    names = old.copy()
    observed = np.isin(old, (lost, player)) & tracks.observed & ~strange
    names[observed], names[strange] = player, lost
    taken: NDArray[np.bool_] = np.zeros(len(tracks.frame_offsets) - 1, bool)
    taken[frames[observed]] = True
    # Joints interpolated over a gap that the lost track fills go away.
    keep = ~((old == lost) & ~tracks.observed)
    keep &= ~((old == player) & ~tracks.observed & taken[frames])
    rebuilt = (player, lost) if strange.any() else (player,)
    spans, holes = [], []
    for track in rebuilt:
        own: NDArray[np.bool_] = np.zeros(len(taken), bool)
        own[frames[keep & (names == track)]] = True
        first, last = np.flatnonzero(own)[[0, -1]]
        spans.append(int(last) + 1)
        holes.append(np.arange(first, last + 1)[~own[first : last + 1]])
    empty = np.concatenate(holes)
    frame = np.r_[frames[keep], empty]
    name = np.r_[names[keep], np.repeat(rebuilt, [len(h) for h in holes])]
    order = np.lexsort((name, frame))

    def rows(values: NDArray, fill: float) -> NDArray:
        blank = np.full((len(empty), *values.shape[1:]), fill, values.dtype)
        return np.concatenate((values[keep], blank))[order]

    name, frame = name[order], frame[order]
    event = rows(tracks.event, SampleEvent.OCCLUDED)
    # Which person this is was not decided by the links of the tracking.
    ambiguous = rows(tracks.id_ambiguous, True)
    margin = rows(tracks.temporal_margin, -1)
    seen = rows(tracks.candidate_indices, -1) >= 0
    for track in rebuilt:
        mine = np.flatnonzero(name == track)
        there = seen[mine]
        event[mine] = np.where(there, SampleEvent.OBSERVED, SampleEvent.OCCLUDED)
        event[mine[1:][there[1:] & ~there[:-1]]] = SampleEvent.REAPPEARED
        event[mine[0]] = SampleEvent.BORN
    ambiguous &= (event != SampleEvent.BORN) | (margin != -1)
    decisions = list(tracks.selection.decisions)
    left = counted(tracks.torso_m[strange], decisions[lost].reason)
    parts = ((1, decisions[player]), (1, decisions[lost]), (-1, left))
    decisions[player], decisions[lost] = summed(parts, of=0), left
    ends, reasons = tracks.end_frames.copy(), tracks.end_reasons.copy()
    if ends[lost] > ends[player]:
        reasons[player] = reasons[lost]
    ends[list(rebuilt)] = spans
    if len(rebuilt) == 1:
        name = name - (name > lost)
        ends, reasons = np.delete(ends, lost), np.delete(reasons, lost)
        del decisions[lost]
    elif spans[1] < len(taken):
        reasons[lost] = TrackEnd.DISAPPEARED
    return PoseTracks(
        tracks.camera_ids,
        np.searchsorted(frame, np.arange(len(tracks.frame_offsets))).astype(np.int64),
        name.astype(np.int64),
        rows(tracks.candidate_indices, -1),
        rows(tracks.source_rows, -1),
        rows(tracks.positions_m, 0),
        rows(tracks.measured_joints, False),
        rows(tracks.predicted_joints, False),
        rows(tracks.torso_m, 0),
        rows(tracks.velocity_mps, 0),
        rows(tracks.velocity_valid, False),
        event,
        rows(tracks.frame_competing, False),
        rows(tracks.frame_gap, 0),
        rows(tracks.frame_ambiguous, False),
        margin,
        ambiguous,
        ends,
        reasons,
        replace(tracks.selection, decisions=tuple(decisions)),
    )


@dataclass(frozen=True)
class Verdict:
    """``player`` is the track to continue, or None with the ``reason``."""

    lost: int
    player: int | None
    reason: str
    cameras: tuple[str, ...] = ()


def side_of(tracks: PoseTracks, track: int, rule: RejoinRule) -> int:
    """-1 or 1 for the side of the net on which it stays, 0 if it changes sides.

    A player far behind the baseline is still on that side. The selection counts only
    the frames on the court.
    """
    y = tracks.torso_m[tracks.observed & (tracks.track_ids == track), 1]
    beyond = float((y > 0).mean())
    return 1 if beyond >= rule.on_side else -1 if 1 - beyond >= rule.on_side else 0


def judge(
    tracks: PoseTracks,
    detections: Sequence[PersonDetectionOutput],
    lost: int,
    fps: float,
    rule: RejoinRule,
) -> Verdict | None:
    """None: the track is too short, or fills no gap."""
    decisions = tracks.selection.decisions
    frames, observed = frames_of(tracks), tracks.observed
    if decisions[lost].observed_frames < max(1.0, rule.min_seconds * fps):
        return None
    side = side_of(tracks, lost, rule)
    own = np.flatnonzero(observed & (tracks.track_ids == lost))
    first, last = frames[own[[0, -1]]]
    chosen = [
        i for i in tracks.selection.selected_track_ids if side in (0, decisions[i].side)
    ]
    theirs = {i: np.flatnonzero(observed & (tracks.track_ids == i)) for i in chosen}
    there = np.stack([np.isin(frames[own], frames[theirs[i]]) for i in chosen])
    if (~there.all(0)).sum() < rule.min_seconds * fps:
        return None  # every player of this side is somebody else
    if side == 0:
        return Verdict(lost, None, "on both sides of the net")
    free = [i for i, t in zip(chosen, there, strict=True) if not t.any()]
    if not free:
        return Verdict(lost, None, "at the same time as the player")
    met = {}
    for i in free:
        at = frames[theirs[i]]
        if ((at > first) & (at < last)).any():
            return Verdict(lost, None, "in turns with the player")
        before, after = theirs[i][at < first], theirs[i][at > last]
        met[i] = bridges(tracks, detections, before, own, rule) + bridges(
            tracks, detections, own, after, rule
        )
    led = [i for i in free if met[i]]
    if not led:
        return Verdict(lost, None, "no camera leads over")
    if len(led) > 1:
        return Verdict(lost, None, "leads over to both players")
    (player,) = led
    return Verdict(lost, player, "bridged", tuple(sorted(set(met[player]))))


def continued(
    tracks: PoseTracks,
    detections: Sequence[PersonDetectionOutput],
    fps: float,
    rule: RejoinRule = RULE,
) -> tuple[PoseTracks, list[Row]]:
    """The tracks after every sure continuation, and what was found, joined or not."""
    record: list[Row] = []

    def entry(v: Verdict) -> Row:
        at = frames_of(tracks)[tracks.observed & (tracks.track_ids == v.lost)]
        return dict(
            side=side_of(tracks, v.lost, rule),
            frames=[int(at[0]), int(at[-1])],
            observed=len(at),
            joined=v.player is not None,
            reason=v.reason,
            cameras=list(v.cameras),
        )

    while True:
        found = [
            v
            for i, d in enumerate(tracks.selection.decisions)
            if d.reason != "selected"
            and (v := judge(tracks, detections, i, fps, rule)) is not None
        ]
        sure = [v for v in found if v.player is not None]
        if not sure:
            return tracks, record + [entry(v) for v in found]
        best = sure[0]
        assert best.player is not None
        record.append(entry(best))
        tracks = joined(tracks, best.lost, best.player)


def joining(record: list[Row], fps: float) -> Join:
    """By the evidence. ``record`` holds what the last call found."""

    def join(
        tracks: PoseTracks, detections: tuple[PersonDetectionOutput, ...]
    ) -> PoseTracks:
        result, record[:] = continued(tracks, detections, fps)
        return result

    return join


def of_owners(
    owners: Sequence[NDArray[np.int64]],
    fps: float,
    proof: Sequence[NDArray[np.int64]] | None = None,
    rule: RejoinRule = RULE,
) -> Join:
    """By the player [view][row] of the detections, where that was decided before.

    -1 is a detection that belongs to nobody. ``proof`` are those of the ``owners`` that
    the evidence of :func:`continued` led to. A track is joined only with a sample where
    two views have one, because one view alone does not place a person. By default every
    owner is a proof.
    """

    def owner(
        tracks: PoseTracks, owners: Sequence[NDArray[np.int64]]
    ) -> NDArray[np.int64]:
        """[sample,view]"""
        found = [
            np.append(own, -1)[rows]
            for own, rows in zip(owners, tracks.source_rows.T, strict=True)
        ]
        return np.stack(found, axis=1)

    def pair(tracks: PoseTracks) -> tuple[int, int, NDArray[np.bool_]] | None:
        frames, decisions = frames_of(tracks), tracks.selection.decisions
        who = owner(tracks, owners)
        known: NDArray[np.bool_] = (who >= 0).any(1)
        proven = known if proof is None else (owner(tracks, proof) >= 0).sum(1) >= 2
        for player in tracks.selection.selected_track_ids:
            mine = tracks.observed & (tracks.track_ids == player)
            for lost, decision in enumerate(decisions):
                own = tracks.observed & (tracks.track_ids == lost)
                names = np.unique(who[own])
                if (
                    decision.reason == "selected"
                    or decision.observed_frames < rule.min_seconds * fps
                    or side_of(tracks, lost, rule) != decisions[player].side
                    or (names >= 0).sum() != 1
                    or not np.isin(np.unique(who[mine]), (-1, names[-1])).all()
                    or not known[mine].any()
                    or not proven[own].any()
                ):
                    continue
                # Boxes of nobody may lengthen a track into the time of the other.
                # Only two samples of the player at one time are two persons.
                strange = own & ~known & np.isin(frames, frames[mine])
                strange |= mine & ~known & np.isin(frames, frames[own & known])
                if not np.isin(frames[own & ~strange], frames[mine & ~strange]).any():
                    return lost, player, strange
        return None

    def join(
        tracks: PoseTracks, detections: tuple[PersonDetectionOutput, ...]
    ) -> PoseTracks:
        while (found := pair(tracks)) is not None:
            tracks = joined(tracks, *found)
        return tracks

    return join
