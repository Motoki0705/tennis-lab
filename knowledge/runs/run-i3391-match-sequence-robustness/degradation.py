"""Select and edit sequence observations using no evaluation references."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import pairwise
from math import ceil, floor
from typing import Any, cast

import numpy as np

from src.tennis_scene.analytics.geometry import (
    SERVE_SUBTYPES,
    BallTrajectory,
    GeometryEvent,
)
from src.tennis_scene.analytics.point_outcome.auto_point import (
    PointSegment,
    segment_points,
)
from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
    infer_local_point,
    opening_roster,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import SourceWindow
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
    OutcomeObservationEdit,
    OutcomeObservationKind,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerAttempt,
    PlayerEvidence,
)

OUTCOME_AXES = {
    "winner_missing",
    "cause_missing",
    "terminal_time_missing",
    "winner_flipped",
}
PAIR_FIELDS = {"server_pair", "pair_end_-1", "pair_end_1"}


@dataclass(frozen=True, slots=True)
class Condition:
    axis: str
    level: int = 0
    seed: int = 0

    @property
    def name(self) -> str:
        if self.axis == "clean":
            return self.axis
        return f"{self.axis}-{self.level + 1}-{self.seed}"


@dataclass(frozen=True, slots=True)
class Edit:
    clip: int
    start: int
    stop: int
    event_id: str | None = None
    players: tuple[str, ...] = ()
    before: int | str | None = None


@dataclass(frozen=True, slots=True)
class DegradedInput:
    match: MatchInput
    players: PlayerEvidence
    eligible: int
    edits: tuple[Edit, ...]
    source_windows: tuple[SourceWindow, ...] | None = None


def conditions(plan: dict[str, Any]) -> tuple[Condition, ...]:
    axes = (*plan["axes"], "merge_gap_control")
    grid = (
        Condition("clean"),
        *(
            Condition(axis, level, seed)
            for axis in axes
            for level in range(2)
            for seed in plan["seeds"]
        ),
    )
    if len(grid) != plan["conditions_per_batch"]:
        raise ValueError("Condition inventory differs from the preregistration")
    return grid


def _shots(clip: ClipObservation) -> tuple[GeometryEvent, ...]:
    return tuple(e for e in clip.events if e.in_point and e.kind == "shot")


def _window(clip: ClipObservation, event: GeometryEvent) -> tuple[int, int]:
    return max(0, ceil(event.lower)), min(len(clip.track.valid), floor(event.upper) + 1)


def _portion(eligible: int, size: dict[str, list[int]], level: int) -> int:
    if "counts" in size:
        return min(eligible, size["counts"][level])
    return (eligible * size["percent"][level] + 50) // 100


def _eligible(
    axis: str,
    observed: MatchInput,
    evidence: PlayerEvidence,
    rng: np.random.Generator,
) -> list[Edit]:
    opening = opening_roster(observed)
    shots = tuple(_shots(clip) for clip in observed.clips)
    serves = tuple(
        tuple(event for event in row if event.subtype in SERVE_SUBTYPES)
        for row in shots
    )
    if axis == "merged_boundary":
        return [
            Edit(i, 0, len(observed.clips[i].track.valid))
            for i, (left, right) in enumerate(pairwise(serves))
            if len(left) == len(right) == 1
        ]
    pool = []
    for i, (clip, hits, services) in enumerate(
        zip(observed.clips, shots, serves, strict=True)
    ):
        frames = len(clip.track.valid)
        if axis.startswith("clip_missing_"):
            pool.append(Edit(i, 0, frames))
        elif axis in {"serve_missing", "serve_end_flipped"}:
            pool.extend(
                Edit(i, *_window(clip, e), e.source_event_id, before=e.court_side)
                for e in services
                if axis == "serve_missing" or e.court_side in (-1, 1)
            )
        elif axis == "partial_point_missing":
            spans = segment_points(
                frames,
                [e.frame for e in hits],
                [(e.frame, e.court_side) for e in services],
                clip.track.fps,
            )
            if len(spans) > 1:
                pool.append(Edit(i, spans[-1].start, spans[-1].end))
        elif axis == "extra_boundary":
            service_frames = {e.frame for e in services}
            candidates = sorted(
                {
                    e.frame
                    for e in hits
                    if e.frame > hits[0].frame and e.frame not in service_frames
                }
            )
            if candidates:
                frame = candidates[int(rng.integers(len(candidates)))]
                pool.append(Edit(i, frame, frame + 1))
        elif axis in OUTCOME_AXES:
            point = infer_local_point(
                clip, observed, PointSegment(0, frames, "clip_start"), opening
            ).outcome
            value: str | int | None
            if axis == "cause_missing":
                value = (
                    None if point.terminal_cause == "unknown" else point.terminal_cause
                )
            elif axis == "terminal_time_missing":
                value = point.terminal_frame
            else:
                value = point.winner_side
            if value is not None and point.terminal_event_id is not None:
                assert point.terminal_frame is not None
                pool.append(
                    Edit(
                        i,
                        point.terminal_frame,
                        point.terminal_frame + 1,
                        point.terminal_event_id,
                        before=value,
                    )
                )
        elif axis == "pair_flipped" and i > 0 and opening is not None:
            for span in clip.rosters:
                if span.members not in (opening.members, opening.members[::-1]):
                    continue
                if any(
                    span.start <= event.frame < span.end
                    and (
                        attempt := evidence.attempts.get(
                            (clip.clip_id, event.source_event_id)
                        )
                    )
                    and {"pair_end_-1", "pair_end_1"} <= attempt.fields.keys()
                    for event in services
                ):
                    pool.append(Edit(i, span.start, span.end))
        elif axis == "id_relinked" and i > 0:
            for event in services:
                attempt = evidence.attempts.get((clip.clip_id, event.source_event_id))
                server = (
                    None if attempt is None else attempt.fields.get("server_player")
                )
                slot = None if server is None else evidence.slots.get(str(server.value))
                if slot is None:
                    continue
                partners = tuple(
                    sorted(
                        p for p, (pair, _) in evidence.slots.items() if pair == slot[0]
                    )
                )
                if len(partners) == 2:
                    pool.append(Edit(i, 0, frames, event.source_event_id, partners))
                    break
    return sorted(pool, key=lambda e: (e.clip, e.start, e.event_id or ""))


def select_edits(
    condition: Condition,
    plan: dict[str, Any],
    observed: MatchInput,
    evidence: PlayerEvidence,
) -> tuple[int, tuple[Edit, ...]]:
    if condition.axis == "clean":
        return 0, ()
    axis = (
        "merged_boundary" if condition.axis == "merge_gap_control" else condition.axis
    )
    axes = plan["axes"]
    rng = np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence([condition.seed, list(axes).index(axis) + 1])
        )
    )
    pool = _eligible(axis, observed, evidence, rng)
    limit = _portion(len(pool), axes[axis], condition.level)
    if axis == "clip_missing_block":
        width = _portion(len(pool), axes[axis], 1)
        first = int(rng.integers(len(pool) - width + 1))
        selected = pool[first : first + limit]
    else:
        ordered = [pool[i] for i in rng.permutation(len(pool))]
        if axis == "merged_boundary":
            selected = []
            occupied: set[int] = set()
            for edit in ordered:
                if len(selected) == limit:
                    break
                pair = {edit.clip, edit.clip + 1}
                if not pair & occupied:
                    selected.append(edit)
                    occupied.update(pair)
        else:
            selected = ordered[:limit]
    return len(pool), tuple(
        sorted(selected, key=lambda e: (e.clip, e.start, e.event_id or ""))
    )


def _coverage(track: BallTrajectory) -> np.ndarray:
    return track.valid if track.event_coverage is None else track.event_coverage


def _swap_attempt_pairs(attempt: PlayerAttempt) -> PlayerAttempt:
    fields = {}
    for name, field in attempt.fields.items():
        if name == "server_pair":
            field = replace(field, value=-int(field.value))
        elif name.startswith("pair_end_"):
            name = f"pair_end_{-int(name.removeprefix('pair_end_'))}"
        fields[name] = field
    return replace(attempt, fields=fields)


def _edit_clip(
    axis: str,
    clip: ClipObservation,
    edits: list[Edit],
    attempts: dict[str, PlayerAttempt],
    flags: tuple[str, ...],
) -> tuple[ClipObservation, dict[str, PlayerAttempt], tuple[str, ...]]:
    first = edits[0]
    if axis == "extra_boundary":
        return replace(clip, added_point_boundary=first.start), attempts, flags
    if axis in OUTCOME_AXES:
        assert first.event_id is not None
        kind = cast(OutcomeObservationKind, axis)
        return (
            replace(clip, outcome_edit=OutcomeObservationEdit(first.event_id, kind)),
            attempts,
            flags,
        )
    if axis == "serve_end_flipped":
        changed = {item.event_id for item in edits}
        events = tuple(
            replace(row, court_side=-row.court_side)
            if row.source_event_id in changed
            else row
            for row in clip.events
        )
        return replace(clip, events=events), attempts, flags
    if axis == "pair_flipped":
        changed_spans = {(e.start, e.stop) for e in edits}
        rosters = tuple(
            replace(span, members=(span.members[1], span.members[0]))
            if (span.start, span.end) in changed_spans
            else span
            for span in clip.rosters
        )
        changed = {
            event.source_event_id
            for event in clip.events
            if any(e.start <= event.frame < e.stop for e in edits)
        }
        return (
            replace(clip, rosters=rosters),
            {
                key: _swap_attempt_pairs(attempt) if key in changed else attempt
                for key, attempt in attempts.items()
            },
            flags,
        )
    if axis == "id_relinked":
        a, b = first.players
        swap = {a: b, b: a}
        return (
            clip,
            {
                key: replace(
                    attempt,
                    fields={
                        name: replace(item, value=swap[str(item.value)])
                        if name in {"server_player", "receiver"} and item.value in swap
                        else item
                        for name, item in attempt.fields.items()
                    },
                )
                for key, attempt in attempts.items()
            },
            flags,
        )

    track, rosters = clip.track, clip.rosters
    coverage = _coverage(track).copy()
    for edit in edits:
        coverage[edit.start : edit.stop] = False
    coverage.flags.writeable = False
    track = replace(track, event_coverage=coverage)
    if axis.startswith("clip_missing_"):
        valid = np.zeros_like(track.valid)
        valid.flags.writeable = False
        estimated = None if track.estimated is None else valid
        track = replace(track, valid=valid, estimated=estimated)
        return replace(clip, track=track, events=(), rosters=()), {}, ()
    if axis == "partial_point_missing":
        rosters = tuple(
            replace(span, end=min(span.end, first.start))
            for span in rosters
            if span.start < first.start
        )
        events = tuple(event for event in clip.events if event.frame < first.start)
    elif axis == "serve_missing":
        gone = {item.event_id for item in edits}
        events = tuple(
            event for event in clip.events if event.source_event_id not in gone
        )
    else:
        raise ValueError(f"Unknown degradation axis: {axis}")
    kept = {event.source_event_id for event in events}
    remaining = {}
    for key, attempt in attempts.items():
        if key not in kept:
            continue
        fields = attempt.fields.copy()
        return_event = attempt.return_event
        if return_event is not None and return_event not in kept:
            fields.pop("receiver", None)
            return_event = None
        if axis == "partial_point_missing":
            for name, field in fields.items():
                if field.roster_span is not None:
                    clip_id, start, stop = field.roster_span
                    fields[name] = replace(
                        field, roster_span=(clip_id, start, min(stop, first.start))
                    )
        remaining[key] = replace(attempt, fields=fields, return_event=return_event)
    return replace(clip, track=track, events=events, rosters=rosters), remaining, ()


def _gap_track(
    left: BallTrajectory, right_start: int, right: BallTrajectory | None
) -> BallTrajectory:
    gap = right_start - len(left.valid)
    if gap < 0 or (right is not None and left.fps != right.fps):
        raise ValueError(
            "A merged window requires disjoint clips at the same frame rate"
        )
    blank = np.zeros(gap, dtype=np.bool_)
    positions = [left.positions, np.full((gap, 3), np.nan, dtype=left.positions.dtype)]
    valid = [left.valid, blank]
    coverage = [_coverage(left), blank]
    estimated = [
        left.estimated if left.estimated is not None else np.zeros_like(left.valid),
        blank,
    ]
    if right is not None:
        positions.append(right.positions)
        valid.append(right.valid)
        coverage.append(_coverage(right))
        estimated.append(
            right.estimated
            if right.estimated is not None
            else np.zeros_like(right.valid)
        )
    arrays = tuple(
        np.concatenate(parts) for parts in (positions, valid, coverage, estimated)
    )
    for array in arrays:
        array.flags.writeable = False
    return BallTrajectory(arrays[0], arrays[1], left.fps, arrays[2], arrays[3])


def _shift_event(event: GeometryEvent, prefix: str, offset: int) -> GeometryEvent:
    return replace(
        event,
        source_event_id=prefix + event.source_event_id,
        frame=event.frame + offset,
        fractional_frame=None
        if event.fractional_frame is None
        else event.fractional_frame + offset,
        point_end_frame=None
        if event.point_end_frame is None
        else event.point_end_frame + offset,
    )


def _shift_roster(span: CourtRoster, offset: int) -> CourtRoster:
    return replace(span, start=span.start + offset, end=span.end + offset)


def _copy_contacts(
    target: dict[tuple[str, str], PlayerAttempt],
    attempts: dict[str, PlayerAttempt],
    new_clip: str,
    prefix: str,
    offset: int,
) -> None:
    for key, attempt in attempts.items():
        fields = {}
        for name, field in attempt.fields.items():
            span = field.roster_span
            fields[name] = (
                replace(
                    field, roster_span=(new_clip, span[1] + offset, span[2] + offset)
                )
                if span is not None
                else field
            )
        target[new_clip, prefix + key] = replace(
            attempt,
            fields=fields,
            return_event=None
            if attempt.return_event is None
            else prefix + attempt.return_event,
        )


def _repack(
    merge: bool,
    observed: MatchInput,
    evidence: PlayerEvidence,
    by_clip: dict[str, dict[str, PlayerAttempt]],
    edits: tuple[Edit, ...],
) -> tuple[MatchInput, PlayerEvidence, tuple[SourceWindow, ...]]:
    left_indices = {e.clip for e in edits}
    right_indices = {i + 1 for i in left_indices}
    clips: list[ClipObservation] = []
    windows: list[SourceWindow] = []
    contacts: dict[tuple[str, str], PlayerAttempt] = {}
    flags = {}
    for i, left in enumerate(observed.clips):
        if i in right_indices:
            continue
        n = len(left.track.valid)
        index = len(clips)
        windows.append(SourceWindow(left.clip_id, index, 0, n))
        if i not in left_indices:
            clips.append(left)
            _copy_contacts(contacts, by_clip[left.clip_id], left.clip_id, "", 0)
            flags[left.clip_id] = evidence.point_flags.get(left.clip_id, ())
            continue

        right = observed.clips[i + 1]
        left_prefix, right_prefix = f"{left.clip_id}:", f"{right.clip_id}:"
        offset = round((right.source_start_s - left.source_start_s) * left.track.fps)
        right_index, right_offset = (index, offset) if merge else (index + 1, 0)
        windows.append(
            SourceWindow(
                right.clip_id,
                right_index,
                right_offset,
                right_offset + len(right.track.valid),
            )
        )
        left_events = tuple(_shift_event(e, left_prefix, 0) for e in left.events)
        right_events = tuple(
            _shift_event(e, right_prefix, right_offset) for e in right.events
        )
        left_id = f"{left.clip_id}+{right.clip_id}" if merge else left.clip_id
        right_id = left_id if merge else right.clip_id
        clips.append(
            replace(
                left,
                clip_id=left_id,
                source_end_s=right.source_end_s if merge else right.source_start_s,
                track=_gap_track(left.track, offset, right.track if merge else None),
                events=left_events + (right_events if merge else ()),
                rosters=left.rosters
                + (
                    tuple(_shift_roster(s, offset) for s in right.rosters)
                    if merge
                    else ()
                ),
            )
        )
        if not merge:
            clips.append(replace(right, events=right_events))
        _copy_contacts(contacts, by_clip[left.clip_id], left_id, left_prefix, 0)
        _copy_contacts(
            contacts, by_clip[right.clip_id], right_id, right_prefix, right_offset
        )
        flags[left_id] = evidence.point_flags.get(left.clip_id, ())
        flags[right_id] = tuple(
            sorted(
                set(flags.get(right_id, ()))
                | set(evidence.point_flags.get(right.clip_id, ()))
            )
        )
    return (
        replace(observed, clips=tuple(clips)),
        replace(evidence, attempts=contacts, point_flags=flags),
        tuple(windows),
    )


def degrade(
    condition: Condition,
    plan: dict[str, Any],
    observed: MatchInput,
    evidence: PlayerEvidence,
) -> DegradedInput:
    eligible, edits = select_edits(condition, plan, observed, evidence)
    if not edits:
        return DegradedInput(observed, evidence, eligible, edits)
    by_clip: dict[str, dict[str, PlayerAttempt]] = defaultdict(dict)
    for (clip_id, event_id), candidate in evidence.attempts.items():
        by_clip[clip_id][event_id] = candidate
    if condition.axis in {"merged_boundary", "merge_gap_control"}:
        match, players, windows = _repack(
            condition.axis == "merged_boundary", observed, evidence, by_clip, edits
        )
        return DegradedInput(match, players, eligible, edits, windows)

    by_index = defaultdict(list)
    for edit in edits:
        by_index[edit.clip].append(edit)
    clips = []
    contacts = {}
    flags = {}
    for i, clip in enumerate(observed.clips):
        attempts, point_flags = (
            by_clip[clip.clip_id],
            evidence.point_flags.get(clip.clip_id, ()),
        )
        if i in by_index:
            clip, attempts, point_flags = _edit_clip(
                condition.axis, clip, by_index[i], attempts, point_flags
            )
        clips.append(clip)
        contacts.update({(clip.clip_id, key): value for key, value in attempts.items()})
        flags[clip.clip_id] = point_flags

    opening = next(iter(_shots(observed.clips[0])), None)
    slots = evidence.slots
    if opening is not None and not any(
        e.source_event_id == opening.source_event_id for e in clips[0].events
    ):
        slots = {}
        contacts = {
            key: replace(
                attempt,
                fields={
                    name: field
                    for name, field in attempt.fields.items()
                    if name not in PAIR_FIELDS
                },
            )
            for key, attempt in contacts.items()
        }
    return DegradedInput(
        replace(observed, clips=tuple(clips)),
        PlayerEvidence(slots, contacts, flags),
        eligible,
        edits,
    )


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def input_digest(inputs: DegradedInput) -> str:
    match, players = inputs.match, inputs.players
    digest = sha256()
    digest.update(
        canonical_bytes(
            (
                asdict(match.setup),
                asdict(match.profile),
                match.boundaries,
                match.condition,
            )
        )
    )
    for clip in match.clips:
        track = clip.track
        digest.update(
            canonical_bytes(
                (
                    clip.clip_id,
                    clip.source_start_s,
                    clip.source_end_s,
                    track.fps,
                    [asdict(e) for e in clip.events],
                    [asdict(s) for s in clip.rosters],
                    clip.added_point_boundary,
                    None if clip.outcome_edit is None else asdict(clip.outcome_edit),
                )
            )
        )
        for samples in (
            track.positions,
            track.valid,
            track.event_coverage,
            track.estimated,
        ):
            if samples is None:
                digest.update(b"null")
            else:
                digest.update(canonical_bytes((samples.dtype.str, samples.shape)))
                digest.update(np.ascontiguousarray(samples))
    digest.update(
        canonical_bytes(
            (
                players.slots,
                [(key, asdict(row)) for key, row in sorted(players.attempts.items())],
                players.point_flags,
            )
        )
    )
    return digest.hexdigest()
