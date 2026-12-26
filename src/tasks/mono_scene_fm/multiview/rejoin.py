"""Continue a chosen player with a track that the selection of the clip left out.

The selection asks for a quarter of the clip, and tracks are not linked over more than
1.5 s. A player who leaves the pictures for longer comes back with a new ID, and the
shorter of the two tracks is lost. It is taken back only where it can be nobody else:

``bridged``  one camera follows the same box from one track to the other.
``alone``    no box leads over, but nobody else was on that side in the whole clip (or,
             in doubles, the partner was there all the time), and the length of the
             track, the bones and the speed fit. The track keeps to the court, where
             officials and spectators do not stand.

Every other track that could fill a gap of a player stays out, with the reason.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_tracking.schema import PoseTracks, SampleEvent
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)

from ..features.inputs import Row

Join: TypeAlias = Callable[[PoseTracks, tuple[PersonDetectionOutput, ...]], PoseTracks]
BONES = np.array(
    [(5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16)]
    + [(5, 7), (6, 8), (7, 9), (8, 10)]
)


@dataclass(frozen=True)
class RejoinRule:
    min_seconds: float = 0.25  # observed, of a track that is looked at
    on_side: float = 0.9  # part of its frames on its side of the net
    # From one frame to the next, the box that a camera follows.
    overlap: float = 0.5  # intersection over union
    next_best: float = 0.2  # any other box overlaps this much less
    missing: int = 6  # frames without a box in between
    # Without such a camera.
    on_court: float = 0.9  # part of its frames on the court of its side
    alone_seconds: float = 1.0
    shared_bones: int = 6
    bone_ratio: float = 0.10  # median of |log| over the bones
    speed_mps: float = 8.0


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


def bone_ratio(
    tracks: PoseTracks, a: NDArray[np.int64], b: NDArray[np.int64], rule: RejoinRule
) -> float | None:
    """Median of |log| of the ratio of the bones that both tracks show."""
    lengths = []
    for samples in (a, b):
        points = tracks.positions_m[samples].astype(np.float64)
        size = np.linalg.norm(points[:, BONES[:, 0]] - points[:, BONES[:, 1]], axis=-1)
        seen = tracks.measured_joints[samples][:, BONES].all(-1) & (size > 0)
        lengths.append(
            [
                np.median(s[k]) if k.sum() >= 3 else np.nan
                for s, k in zip(size.T, seen.T, strict=True)
            ]
        )
    ratio = np.abs(np.log(np.array(lengths[0]) / np.array(lengths[1])))
    shared = np.isfinite(ratio)
    return (
        float(np.median(ratio[shared])) if shared.sum() >= rule.shared_bones else None
    )


def joined(tracks: PoseTracks, lost: int, player: int) -> PoseTracks:
    """``tracks`` whose player ``player`` has the samples of ``lost`` too.

    Nothing is interpolated: the frames between the two hold no joints.
    """
    frames = frames_of(tracks)
    names = tracks.track_ids.copy()
    observed = np.isin(names, (lost, player)) & tracks.observed
    taken: NDArray[np.bool_] = np.zeros(len(tracks.frame_offsets) - 1, bool)
    taken[frames[observed & (names == lost)]] = True
    # Joints interpolated over a gap that the lost track fills go away.
    keep = ~((names == lost) & ~tracks.observed)
    keep &= ~((names == player) & ~tracks.observed & taken[frames])
    names[names == lost] = player
    own: NDArray[np.bool_] = np.zeros(len(taken), bool)
    own[frames[keep & (names == player)]] = True
    span = np.flatnonzero(own)
    empty = np.arange(span[0], span[-1] + 1)
    empty = empty[~own[empty]]
    names = names - (names > lost)
    kept = player - (player > lost)
    frame = np.r_[frames[keep], empty]
    name = np.r_[names[keep], np.full(len(empty), kept)]
    order = np.lexsort((name, frame))

    def rows(values: NDArray, fill: float) -> NDArray:
        blank = np.full((len(empty), *values.shape[1:]), fill, values.dtype)
        return np.concatenate((values[keep], blank))[order]

    name, frame = name[order], frame[order]
    event = rows(tracks.event, SampleEvent.OCCLUDED)
    mine = np.flatnonzero(name == kept)
    there = rows(tracks.candidate_indices, -1)[mine] >= 0
    event[mine] = np.where(there, SampleEvent.OBSERVED, SampleEvent.OCCLUDED)
    event[mine[1:][there[1:] & ~there[:-1]]] = SampleEvent.REAPPEARED
    event[mine[0]] = SampleEvent.BORN
    # Which person this is was not decided by the links of the tracking.
    ambiguous = rows(tracks.id_ambiguous, True)
    old, new = tracks.selection.decisions[player], tracks.selection.decisions[lost]
    sides = (
        old.side_frames[0] + new.side_frames[0],
        old.side_frames[1] + new.side_frames[1],
    )
    total = replace(
        old,
        observed_frames=old.observed_frames + new.observed_frames,
        court_frames=old.court_frames + new.court_frames,
        side_frames=sides,
        alley_frames=old.alley_frames + new.alley_frames,
        motion_pairs=old.motion_pairs + new.motion_pairs,
    )
    decisions = list(tracks.selection.decisions)
    decisions[player] = total
    del decisions[lost]
    ends, reasons = tracks.end_frames.copy(), tracks.end_reasons.copy()
    if ends[lost] > ends[player]:
        ends[player], reasons[player] = ends[lost], reasons[lost]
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
        rows(tracks.temporal_margin, -1),
        ambiguous,
        np.delete(ends, lost),
        np.delete(reasons, lost),
        replace(tracks.selection, decisions=tuple(decisions)),
    )


@dataclass(frozen=True)
class Verdict:
    """``player`` is the track to continue, or None with the ``reason``."""

    lost: int
    player: int | None
    reason: str
    cameras: tuple[str, ...] = ()
    bones: float | None = None


def side_of(tracks: PoseTracks, track: int, rule: RejoinRule) -> int:
    """-1 or 1 for the side of the net on which it stays, 0 if it changes sides.

    A player far behind the baseline is still on that side. The selection counts only
    the frames on the court.
    """
    y = tracks.torso_m[tracks.observed & (tracks.track_ids == track), 1]
    beyond = float((y > 0).mean())
    return 1 if beyond >= rule.on_side else -1 if 1 - beyond >= rule.on_side else 0


def on_court(tracks: PoseTracks, track: int, fps: float, rule: RejoinRule) -> bool:
    """Long enough, and nearly always on the court of one side."""
    d = tracks.selection.decisions[track]
    enough = max(1.0, rule.min_seconds * fps, rule.on_court * d.observed_frames)
    return bool(d.side != 0 and max(d.side_frames) >= enough)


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
    met, around = {}, {}
    for i in free:
        at = frames[theirs[i]]
        if ((at > first) & (at < last)).any():
            return Verdict(lost, None, "in turns with the player")
        before, after = around[i] = theirs[i][at < first], theirs[i][at > last]
        met[i] = bridges(tracks, detections, before, own, rule) + bridges(
            tracks, detections, own, after, rule
        )
    led = [i for i in free if met[i]]
    if len(led) == 1:
        return Verdict(lost, led[0], "bridged", tuple(sorted(set(met[led[0]]))))
    if len(free) > 1:
        return Verdict(lost, None, "could be either player")
    (player,) = free
    others = [
        i
        for i, d in enumerate(decisions)
        if i != lost
        and d.reason != "selected"
        and d.side == side
        and on_court(tracks, i, fps, rule)
    ]
    if not on_court(tracks, lost, fps, rule):
        return Verdict(lost, None, "off the court, and no camera leads over")
    if others:
        return Verdict(lost, None, "somebody else was on this side")
    if len(own) < rule.alone_seconds * fps:
        return Verdict(lost, None, "short, and no camera leads over")
    if (~np.delete(there, chosen.index(player), 0)).any():
        return Verdict(lost, None, "the partner was not there all the time")
    bones = bone_ratio(tracks, theirs[player], own, rule)
    if bones is None or bones > rule.bone_ratio:
        return Verdict(lost, None, "another length of the bones", bones=bones)
    before, after = around[player]
    for a, b in ((before, own), (own, after)):
        if len(a) and len(b):
            seconds = (frames[b[0]] - frames[a[-1]]) / fps
            way = np.linalg.norm(tracks.torso_m[b[0], :2] - tracks.torso_m[a[-1], :2])
            if way > rule.speed_mps * seconds:
                return Verdict(lost, None, "too far for the time", bones=bones)
    return Verdict(lost, player, "alone", bones=bones)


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
            bones=v.bones,
        )

    while True:
        found = [
            v
            for i, d in enumerate(tracks.selection.decisions)
            if d.reason != "selected"
            and (v := judge(tracks, detections, i, fps, rule)) is not None
        ]
        # A camera that leads over is the better evidence, so those go first.
        sure = sorted(
            (v for v in found if v.player is not None),
            key=lambda v: v.reason != "bridged",
        )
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
    owners: Sequence[NDArray[np.int64]], fps: float, rule: RejoinRule = RULE
) -> Join:
    """By the player [view][row] of the detections, where that was decided before."""

    def owner(tracks: PoseTracks, track: int) -> set[int]:
        rows = tracks.source_rows[tracks.observed & (tracks.track_ids == track)]
        return {
            int(p)
            for own, r in zip(owners, rows.T, strict=True)
            for p in own[r[r >= 0]]
        }

    def pair(tracks: PoseTracks) -> tuple[int, int] | None:
        frames, decisions = frames_of(tracks), tracks.selection.decisions
        for player in tracks.selection.selected_track_ids:
            mine = tracks.observed & (tracks.track_ids == player)
            for lost, decision in enumerate(decisions):
                own = tracks.observed & (tracks.track_ids == lost)
                if (
                    decision.reason != "selected"
                    and decision.observed_frames >= rule.min_seconds * fps
                    and side_of(tracks, lost, rule) == decisions[player].side
                    and len(who := owner(tracks, lost)) == 1
                    and who == owner(tracks, player)
                    and not np.isin(frames[own], frames[mine]).any()
                ):
                    return lost, player
        return None

    def join(
        tracks: PoseTracks, detections: tuple[PersonDetectionOutput, ...]
    ) -> PoseTracks:
        while (found := pair(tracks)) is not None:
            tracks = joined(tracks, *found)
        return tracks

    return join
