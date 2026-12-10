"""Project contact and roster evidence into point and attempt candidates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from itertools import chain, pairwise
from typing import Any

import numpy as np

from src.tennis_scene.analytics.geometry import analysis_xyz
from src.tennis_scene.analytics.hitter import (
    DEFAULT_THRESHOLDS,
    HitterCandidate,
    estimate_hitter,
)
from src.tennis_scene.analytics.identity.pairs import (
    MIN_STABLE_SECONDS,
    NET_DEADBAND_M,
    CourtSpan,
    IdentitySpan,
    stable_roster_spans,
)
from src.tennis_scene.analytics.identity.serves import ServeEvent, observe_serve
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES, AnnotatedMatch
from src.tennis_scene.analytics.ingest.score_adapter import POINT_KEY
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    FrozenWindow,
    IdentityInput,
)
from src.tennis_scene.ball_events.observations import PLAYER_LANDMARKS
from src.utils.tennis_scoring import CourtEnd, Side

SCHEMA = "tennis_scene.player_observations"
CONTACT_FIELDS = ("server_player", "server_team", "serve_end", "service_court")
TEAM_FIELDS = {"A": "team_a_end", "B": "team_b_end"}
FIELDS = (*CONTACT_FIELDS, "receiver", *TEAM_FIELDS.values())
IDENTITY_CONTACT_FIELDS = {"server_player", "server_team", "receiver"}
SCORE_COMPETITION = {"same_side_competing_players", "competing_players"}

# An occlusion with a close neighbour can hide a track change. Keep it as a
# suspicion in a score-free auto-link condition, with the measured gap and root.
RELINK_GAP_S = 0.5
RELINK_NEIGHBOUR_M = 0.75
RELINK_REASON = "possible_track_relink"
UNSAFE_CONTACT = {
    "high_time_uncertainty",
    "net_area_ambiguous",
    "root_only_low_confidence",
    "same_side_competitor_wrists_missing",
    "sparse_ball_observations",
}
Record = dict[str, Any]


@dataclass(frozen=True, slots=True)
class WeightedValue:
    value: str | int
    weight: float
    evidence: str


def _observation(
    options: Iterable[WeightedValue], reasons: Iterable[str], *, held: bool = False
) -> Record:
    values: dict[str | int, list[WeightedValue]] = defaultdict(list)
    for option in options:
        values[option.value].append(option)
    return {
        "status": "missing"
        if not values
        else "resolved"
        if len(values) == 1 and not held
        else "ambiguous",
        "reasons": sorted(set(reasons)),
        "candidates": [
            {
                "value": value,
                "confidence": max(item.weight for item in group),
                "evidence": sorted({item.evidence for item in group}),
            }
            for value, group in sorted(values.items())
        ],
    }


def _attempt_window(
    event: ServeEvent, uncertainty: int, frames: int
) -> tuple[int, int]:
    return max(event.frame - uncertainty, 0), min(event.frame + uncertainty + 1, frames)


def _serve_events(window: FrozenWindow) -> tuple[list[ServeEvent], dict[int, int]]:
    events, uncertainties = [], {}
    for i, row in enumerate(window.timeline.events):
        if row.adopted:
            if row.frame_uncertainty is None:
                raise ValueError(
                    f"{window.timeline.clip_id}: missing adopted event uncertainty"
                )
            # Initial court_side stays empty. The visual side hint is reserved for audit.
            events.append(
                ServeEvent(
                    i,
                    row.source_event_id,
                    row.frame,
                    row.kind,
                    row.subtype,
                    row.status,
                    None,
                    dead_ball=not row.in_point,
                )
            )
            uncertainties[i] = row.frame_uncertainty
    return events, uncertainties


def _relink_risks(window: FrozenWindow) -> list[Record]:
    roots = window.scene.players.positions[:, :, 0, :2]
    valid = window.scene.players.valid[:, :, 0]
    risks = []
    for p, mask in enumerate(valid):
        for before, after in pairwise(np.flatnonzero(mask)):
            if not 2 < after - before <= RELINK_GAP_S * window.scene.fps + 1:
                continue
            frames = [before, after]
            distances = np.linalg.norm(roots[:, frames] - roots[p, frames], axis=-1)
            near = valid[:, frames] & (distances <= RELINK_NEIGHBOUR_M)
            near[p] = False
            for other, sample in np.argwhere(near):
                frame = int(frames[sample])
                risks.append(
                    {
                        "reason": RELINK_REASON,
                        "local_player_indices": [p, int(other)],
                        "gap_frames": [int(before + 1), int(after)],
                        "sample_frame": frame,
                        "root_distance_m": float(distances[other, sample]),
                    }
                )
    return risks


def _suspect_players(risks: list[Record], stop: int) -> set[int]:
    """Return tracks affected by a gap starting in or before the evidence window."""
    return {
        p
        for risk in risks
        if risk["gap_frames"][0] < stop
        for p in risk["local_player_indices"]
    }


def _root(
    window: FrozenWindow, p: int, frame: int
) -> tuple[float, float, float] | None:
    players = window.scene.players
    if not players.valid[p, frame, 0]:
        return None
    x, y, z = players.positions[p, frame, 0]
    return float(x), float(y), float(z)


def _identity_at(
    window: FrozenWindow,
    contact: HitterCandidate,
    start: int,
    stop: int,
    frame: int,
) -> tuple[IdentitySpan, str | None]:
    [row] = [
        row
        for row in window.identities
        if row.local_index == contact.local_player_index
        and row.start <= frame < row.end
    ]
    if row.global_id is None:
        return row, str(row.evidence["reason"])
    if row.start > start or row.end < stop:
        return row, "contact_crosses_identity_interval"
    if any(
        other.local_index != row.local_index
        and other.global_id == row.global_id
        and other.start < stop
        and start < other.end
        for other in window.identities
    ):
        return row, "duplicate_global_identity"
    return row, None


def _contact_options(
    window: FrozenWindow,
    event: ServeEvent,
    uncertainty: int,
    risks: list[Record],
    teams: dict[str, Side],
    key: str,
    fields: tuple[str, ...],
    evidence: dict[str, Record],
    *,
    anchor_reason: str | None = None,
) -> tuple[dict[str, Record], set[CourtEnd]]:
    hitter = estimate_hitter(
        window.scene, frame=event.frame, frame_uncertainty=uncertainty, court_side=0
    )
    # S2 can hold the hitter on the score margin even if the runner-up's
    # distance slightly exceeds reach. That runner-up still informs geometry
    # shared by all plausible hitters, such as the service half.
    best_score = hitter.best_score
    score_competition = hitter.rejection_reason in SCORE_COMPETITION
    samples = [
        candidate
        for candidate in hitter.candidates
        if candidate.contact is not None
        and (
            candidate.contact.relative_distance <= 1
            or (
                score_competition
                and best_score is not None
                and candidate.score is not None
                and best_score - candidate.score < DEFAULT_THRESHOLDS.min_margin
            )
        )
    ]
    if hitter.resolution_status == "resolved":
        samples = [
            candidate
            for candidate in samples
            if candidate.local_player_index == hitter.local_player_index
        ]
    options: dict[str, list[WeightedValue]] = defaultdict(list)
    reasons: dict[str, set[str]] = defaultdict(set)
    blocked: set[str] = set()
    ends: set[CourtEnd] = set()
    if hitter.resolution_status != "resolved":
        blocked.add(fields[0])
    if event.status != "certain":
        blocked.update(fields)
        for field in fields:
            reasons[field].add("event_not_certain")
    if hitter.rejection_reason is not None:
        for field in fields:
            reasons[field].add(hitter.rejection_reason)
        if hitter.rejection_reason in UNSAFE_CONTACT:
            blocked.update(fields)

    start, stop = _attempt_window(event, uncertainty, len(window.scene.ball))
    evidence[key] = {
        "source_event_id": event.source_event_id,
        "frame": event.frame,
        "reason": hitter.rejection_reason,
        **hitter.evidence_json,
    }
    for sample in samples:
        contact = sample.contact
        assert contact is not None and sample.score is not None
        p, frame = sample.local_player_index, contact.frame
        root = _root(window, p, frame)
        support_stop = max(stop, frame + 1)
        identity, issue = _identity_at(
            window, sample, min(start, frame), support_stop, frame
        )
        gid = identity.global_id if issue is None else None
        end: CourtEnd | None = None
        if root is not None and abs(root[1]) >= NET_DEADBAND_M:
            end = 1 if root[1] > 0 else -1
            ends.add(end)
        normalized = (
            analysis_xyz(root, end) if root is not None and end is not None else None
        )
        court = None
        if normalized is not None and abs(normalized[0]) >= NET_DEADBAND_M:
            court = "right" if normalized[0] > 0 else "left"

        flags = []
        if issue:
            flags.append(issue)
        if identity.evidence["identity_status"] == "mixed_track":
            flags.append("mixed_identity_track")
        if root is None:
            flags.append("root_at_contact_unavailable")
            blocked.update(fields)
        if contact.relative_distance > 1:
            flags.append("score_competitor_beyond_reach")
        if end is not None and contact.ball_y_m * end < -NET_DEADBAND_M:
            flags.append("ball_player_end_conflict")
            blocked.update(fields)
        relink = p in _suspect_players(risks, support_stop)
        if relink:
            flags.append(RELINK_REASON)
            blocked.update(IDENTITY_CONTACT_FIELDS.intersection(fields))
        ref = f"{key}:{p}"
        evidence[ref] = {
            "source_event_id": event.source_event_id,
            "local_player_index": p,
            "player_track_id": sample.local_player_id,
            "root_xyz_m": root,
            "identity_interval": [identity.start, identity.end],
            "global_player_id": gid,
            "identity": identity.evidence,
            "flags": flags,
            "contact": asdict(contact),
            "landmark_xyz_m": window.scene.players.positions[
                p, frame, PLAYER_LANDMARKS.index(contact.landmark)
            ].tolist(),
            "ball_xyz_m": window.scene.ball[frame].tolist(),
            "contact_score": sample.score,
            "margin_to_second": hitter.margin_to_second,
        }

        team = teams.get(gid) if gid is not None else None
        projected = (gid, team, end, court)
        missing = (
            issue or "global_identity_unresolved",
            issue or anchor_reason or "team_anchor_unavailable",
            "root_end_unavailable",
            "root_service_half_unavailable",
        )
        for field, value, reason in zip(
            fields, projected[: len(fields)], missing[: len(fields)], strict=True
        ):
            reasons[field].update(flags)
            if value is None:
                blocked.add(field)
                reasons[field].add(reason)
            else:
                options[field].append(
                    WeightedValue(value, min(max(sample.score, 0.0), 1.0), ref)
                )
    return (
        {
            field: _observation(
                (
                    replace(option, weight=option.weight * 0.5)
                    for option in options[field]
                )
                if field in blocked
                else options[field],
                reasons[field],
                held=field in blocked,
            )
            for field in fields
        },
        ends,
    )


def _roster_at(spans: list[CourtSpan], start: int, stop: int) -> CourtSpan | None:
    return next(
        (span for span in spans if span.start <= start and stop <= span.end), None
    )


def _roster_evidence(
    window: FrozenWindow, span: CourtSpan, frame: int, end: int
) -> Record:
    return {
        "method": "s3_stable_roster",
        "frame": frame,
        "span": [span.start, span.end],
        "court_end": end,
        "players": [
            {
                "local_player_index": row.local_index,
                "player_track_id": row.track_id,
                "root_xyz_m": _root(window, row.local_index, frame),
                "global_player_id": row.global_id,
                "identity": row.evidence,
                "identity_interval": [row.start, row.end],
            }
            for index in (span.positive_slots if end == 1 else span.negative_slots)
            for row in (window.identities[index],)
        ],
    }


def _rosters(window: FrozenWindow) -> list[CourtSpan]:
    players = window.scene.players
    spans: list[CourtSpan] = stable_roster_spans(
        players.positions[:, :, 0],
        players.valid[:, :, 0],
        window.identities,
        fps=window.scene.fps,
        size=len(players.positions) // 2,
    )
    return spans


def _suspect_roster(
    window: FrozenWindow, span: CourtSpan, suspects: set[int]
) -> list[int]:
    return sorted(
        window.identities[i].local_index
        for i in (*span.negative_slots, *span.positive_slots)
        if window.identities[i].local_index in suspects
    )


def _opening_anchor(
    opening: FrozenWindow, end: CourtEnd, *, automatic: bool
) -> tuple[dict[str, Side], Record]:
    events, uncertainties = _serve_events(opening)
    first = next(
        (row for row in events if not row.dead_ball and row.subtype in SERVE_SUBTYPES),
        None,
    )
    clip_id = opening.timeline.clip_id
    if first is None or first.status != "certain":
        return {}, {"reason": "opening_serve_unavailable", "clip_id": clip_id}
    start, stop = _attempt_window(
        first, uncertainties[first.id], len(opening.scene.ball)
    )
    span = _roster_at(_rosters(opening), start, stop)
    if span is None or span.reason:
        return {}, {
            "reason": "opening_roster_unavailable",
            "clip_id": clip_id,
            "frame": first.frame,
        }
    roster = {
        team: _roster_evidence(opening, span, first.frame, side)
        for team, side in (("A", end), ("B", -end))
    }
    anchor = {
        "source": "operator_opening_team_a_end",
        "team_a_end": end,
        "clip_id": clip_id,
        "source_event_id": first.source_event_id,
        "roster": roster,
    }
    suspects = _suspect_players(_relink_risks(opening), stop) if automatic else set()
    suspect_roster = _suspect_roster(opening, span, suspects)
    if suspect_roster:
        return {}, {
            **anchor,
            "reason": RELINK_REASON,
            "suspected_player_indices": suspect_roster,
        }
    teams: dict[str, Side] = {}
    for team in ("A", "B"):
        for player in roster[team]["players"]:
            teams[player["global_player_id"]] = team
    return teams, anchor


def _team_ends(
    window: FrozenWindow,
    span: CourtSpan | None,
    serve: ServeEvent,
    teams: dict[str, Side],
    evidence: dict[str, Record],
    *,
    suspects: set[int],
    anchor_reason: str | None,
) -> dict[str, Record]:
    if span is None or span.reason or not teams:
        reason = (
            "roster_changes_within_event_window"
            if span is None
            else span.reason or anchor_reason or "team_anchor_unavailable"
        )
        evidence[f"{serve.source_event_id}:roster"] = {
            "method": "s3_stable_roster",
            "frame": serve.frame,
            "span": [span.start, span.end] if span is not None else None,
            "reason": reason,
        }
        return {field: _observation([], [reason]) for field in TEAM_FIELDS.values()}
    # Each end is supported by the two matching pairs as a partition.
    suspect_roster = _suspect_roster(window, span, suspects)
    reasons = [RELINK_REASON] if suspect_roster else []
    for end in (-1, 1):
        roster = _roster_evidence(window, span, serve.frame, end)
        if suspect_roster:
            roster["suspected_player_indices"] = suspect_roster
        evidence[f"{serve.source_event_id}:roster:{end}"] = roster
    negative, positive = span.members(window.identities)
    end_members = ((-1, negative), (1, positive))
    votes = [(end, {teams.get(gid) for gid in members}) for end, members in end_members]
    if {frozenset(labels) for _, labels in votes} != {
        frozenset({"A"}),
        frozenset({"B"}),
    }:
        return {
            field: _observation([], ["pair_membership_conflict", *reasons])
            for field in TEAM_FIELDS.values()
        }

    result = {}
    for end, labels in votes:
        [label] = labels
        assert label is not None
        ref = f"{serve.source_event_id}:roster:{end}"
        result[TEAM_FIELDS[label]] = _observation(
            [WeightedValue(end, 0.5 if suspect_roster else 1.0, ref)],
            reasons,
            held=bool(suspect_roster),
        )
    return result


def _merge_attempts(
    attempts: list[Record], field: str, point_flags: set[str]
) -> Record:
    rows = [attempt["observations"][field] for attempt in attempts]
    options = [
        WeightedValue(candidate["value"], candidate["confidence"], ref)
        for row in rows
        for candidate in row["candidates"]
        for ref in candidate["evidence"]
    ]
    values = {option.value for option in options}
    reasons = point_flags | {reason for row in rows for reason in row["reasons"]}
    if not rows:
        reasons.add("no_annotated_serve")
    if len(values) > 1:
        reasons.add(
            "observed_end_reversal_between_attempts"
            if field in ("serve_end", *TEAM_FIELDS.values())
            else "inconsistent_attempt_observations"
        )
    return _observation(
        options,
        reasons,
        held=bool(point_flags) or any(row["status"] == "ambiguous" for row in rows),
    )


def point_candidates(
    window: FrozenWindow,
    teams: dict[str, Side],
    *,
    automatic: bool,
    anchor_reason: str | None = None,
    roster_only: bool = False,
) -> Record:
    events, uncertainties = _serve_events(window)
    rosters = _rosters(window)
    risks = _relink_risks(window) if automatic else []
    attempts = []
    point_flags: set[str] = set()
    indexes = [
        i
        for i, event in enumerate(events)
        if not event.dead_ball and event.subtype in SERVE_SUBTYPES
    ]
    if indexes and any(
        event.kind == "shot" and not event.dead_ball for event in events[: indexes[0]]
    ):
        point_flags.add("shot_before_first_serve")
    for i, (start, stop) in enumerate(pairwise([*indexes, len(events)])):
        serve = events[start]
        evidence: dict[str, Record] = {}
        if roster_only:
            observations = {
                field: _observation([], ["root_only_low_confidence"])
                for field in CONTACT_FIELDS
            }
        else:
            observations, _ = _contact_options(
                window,
                serve,
                uncertainties[serve.id],
                risks,
                teams,
                f"{serve.source_event_id}:server",
                CONTACT_FIELDS,
                evidence,
                anchor_reason=anchor_reason,
            )
        roster_start, roster_stop = _attempt_window(
            serve, uncertainties[serve.id], len(window.scene.ball)
        )
        observations.update(
            _team_ends(
                window,
                _roster_at(rosters, roster_start, roster_stop),
                serve,
                teams,
                evidence,
                suspects=_suspect_players(risks, roster_stop),
                anchor_reason=anchor_reason,
            )
        )

        # Find the first post-serve shot under the same bounce, mask and opposing
        # end checks used by S3. Position-derived sides replace the visual labels.
        end_options = observations["serve_end"]["candidates"]
        end = (
            end_options[0]["value"]
            if observations["serve_end"]["status"] == "resolved"
            else None
        )
        following = [] if roster_only else events[start + 1 : stop]
        receiver = next(
            (
                event
                for event in following
                if event.kind == "shot" and not event.dead_ball
            ),
            None,
        )
        receiver_options: dict[str, Record] = {}
        if receiver is not None:
            receiver_options, receiver_ends = _contact_options(
                window,
                receiver,
                uncertainties[receiver.id],
                risks,
                teams,
                f"{serve.source_event_id}:return",
                ("receiver",),
                evidence,
            )
            if len(receiver_ends) == 1:
                [receiver_end] = receiver_ends
                following = [
                    replace(event, court_side=receiver_end)
                    if event.id == receiver.id
                    else event
                    for event in following
                ]
        linked = observe_serve(
            replace(serve, court_side=end),
            following,
            window.timeline.coverage,
        )
        has_return = linked.result == "in" and receiver is not None
        if has_return:
            observations.update(receiver_options)
            if stop < len(events):
                point_flags.add("serve_after_observed_return")
        else:
            observations["receiver"] = _observation([], [linked.result_reason])
        attempts.append(
            {
                "observed_attempt_index": i,
                "source_event_id": serve.source_event_id,
                "frame": serve.frame,
                "frame_uncertainty": uncertainties[serve.id],
                "event_status": serve.status,
                "event_subtype": serve.subtype,
                "return_event_id": receiver.source_event_id
                if receiver is not None and has_return
                else None,
                "linked_event_id": linked.outcome.source_event_id
                if linked.outcome
                else None,
                "bounce_event_id": linked.bounce.source_event_id
                if linked.bounce
                else None,
                "link_reason": linked.result_reason,
                "observations": observations,
                "evidence": evidence,
            }
        )

    timeline = window.timeline
    return {
        "clip_id": timeline.clip_id,
        "point_key": POINT_KEY,
        "split": timeline.split,
        "fps": window.scene.fps,
        "num_frames": len(window.scene.ball),
        "source_start_sec": timeline.global_start_sec,
        "source_end_sec": timeline.global_end_sec,
        "input_sha256": window.pins,
        "attempts": attempts,
        "point_flags": sorted(point_flags),
        "observations": {
            field: _merge_attempts(attempts, field, point_flags) for field in FIELDS
        },
        "possible_track_relinks": risks,
        "identity_issues": [
            {
                "local_player_index": row.local_index,
                "player_track_id": row.track_id,
                "frames": [row.start, row.end],
                "global_player_id": row.global_id,
                **(
                    {
                        "placed_rows": int(
                            window.placed[row.local_index, row.start : row.end].sum()
                        )
                    }
                    if window.placed is not None
                    else {}
                ),
                **row.evidence,
            }
            for row in window.identities
            if row.global_id is None or row.evidence["identity_status"] == "mixed_track"
        ],
    }


def build_observations(
    inputs: FrozenInputs,
    identity: IdentityInput,
    *,
    opening_a_end: CourtEnd,
    roster_only: bool = False,
) -> Record:
    return build_observations_from_windows(
        inputs.release,
        identity,
        inputs.windows(identity, with_wrists=not roster_only),
        opening_a_end=opening_a_end,
        roster_only=roster_only,
    )


def build_observations_from_windows(
    release: AnnotatedMatch,
    identity: IdentityInput,
    windows: Iterable[FrozenWindow],
    *,
    opening_a_end: CourtEnd,
    roster_only: bool = False,
) -> Record:
    """Build the C16 candidate document from preloaded chronological observations."""
    remaining = iter(windows)
    first = next(remaining)
    automatic = identity.condition == "match_default"
    teams, anchor = _opening_anchor(first, opening_a_end, automatic=automatic)
    points = [
        point_candidates(
            window,
            teams,
            automatic=automatic,
            anchor_reason=anchor.get("reason"),
            roster_only=roster_only,
        )
        for window in chain((first,), remaining)
    ]
    return {
        "schema": SCHEMA,
        "schema_version": 1,
        "dataset_id": release.dataset_id,
        "video_id": release.video_id,
        "identity": {
            "condition": identity.condition,
            "source": identity.sidecars.links["source"],
            "scope": identity.sidecars.registry["identity_scope"],
            "registry_version": identity.sidecars.registry["registry_version"],
            "method": identity.sidecars.links["method"],
            "registry_ids": identity.sidecars.registry["registry_ids"],
        },
        "input_sha256": {
            "match_manifest": release.manifest_sha256,
            "match_checksums": release.sha256sums_sha256,
            **identity.pins,
        },
        "settings": {
            "opening_a_end": opening_a_end,
            "events": "annotation_time_and_type",
            "hitter_version": DEFAULT_THRESHOLDS.rule_version,
            "net_deadband_m": NET_DEADBAND_M,
            "min_stable_seconds": MIN_STABLE_SECONDS,
            "relink_gap_s": RELINK_GAP_S,
            "relink_neighbour_m": RELINK_NEIGHBOUR_M,
        },
        "opening_anchor": anchor,
        "teams_by_player": teams,
        "points": points,
    }
