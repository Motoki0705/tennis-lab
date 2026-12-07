"""Versioned player positions at the annotated instants of a reviewed point."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.identity.benchmark import IdentityClip
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES
from src.tennis_scene.analytics.positioning_contract import PositionPhase, PositionZone
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.statistics_attribution import (
    Row,
    group_rows,
    only_known,
)
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.utils.schema.court import HALF_LENGTH, SERVICE_LINE_DISTANCE
from src.utils.tennis_scoring import Side


def position_zone(y: float) -> PositionZone:
    distance = abs(y)
    if distance < SERVICE_LINE_DISTANCE:
        return "net_to_service_line"
    if distance < HALF_LENGTH:
        return "service_line_to_baseline"
    return "behind_baseline"


@dataclass(frozen=True)
class PositionScene:
    """Only the SceneResult arrays used by positioning."""

    tracks: NDArray[np.int32]
    positions: NDArray[np.float32]
    observed: NDArray[np.bool_]
    valid: NDArray[np.bool_]
    rejection: NDArray[np.uint8]

    @classmethod
    def read(cls, clip: IdentityClip) -> PositionScene:
        with clip.open_archive() as archive:
            scene = cls(
                *(
                    archive[name]
                    for name in (
                        "player_track_ids",
                        "player_position",
                        "player_observed",
                        "player_valid",
                        "player_rejection_code",
                    )
                )
            )
        shape = (len(scene.tracks), clip.frames)
        if (
            scene.tracks.shape != shape[:1]
            or scene.tracks.dtype != np.int32
            or len(set(scene.tracks)) != len(scene.tracks)
            or scene.positions.shape != (*shape, 3)
            or scene.positions.dtype != np.float32
            or not np.isfinite(scene.positions).all()
            or scene.observed.shape != shape
            or scene.observed.dtype != np.bool_
            or scene.valid.shape != shape
            or scene.valid.dtype != np.bool_
            or scene.rejection.shape != shape
            or scene.rejection.dtype != np.uint8
            or not np.array_equal(scene.valid, scene.rejection == 0)
            or (scene.valid & ~scene.observed).any()
        ):
            raise ValueError(f"{clip.clip_id}: invalid SceneResult placement arrays")
        return scene


@dataclass(frozen=True)
class Moment:
    phase: PositionPhase
    event: Row | None
    hold: str | None = None

    @property
    def frame(self) -> int | None:
        return int(self.event["frame"]) if self.event is not None else None


def point_moments(point: CanonicalPoint, clip_events: list[Row]) -> Iterator[Moment]:
    if not point.local:
        yield Moment("serve_contact", None, point.reason or "point_unresolved")
        yield Moment("point_end", None, point.reason or "point_unresolved")
        return
    has_serve = False
    for shot in point.shots:
        # Contact rows come from the same canonical point as the Web shot list.
        # In particular, an annotation rejected by V4 is not an extra contact.
        if shot.exclusion is not None:
            continue
        event = shot.views[0].event
        if event["clip_id"] != point.clip_id or event["event_source"] != "annotation":
            raise ValueError("Positioning requires a clip-local annotated contact")
        if event["subtype"] in SERVE_SUBTYPES:
            has_serve = True
            yield Moment("serve_contact", event)
        else:
            yield Moment("shot_contact", event)
    if not has_serve:
        yield Moment("serve_contact", None, "serve_contact_unresolved")

    source_id = (
        point.sequence["facts"]["terminal_event_id"]["confirmed"]
        if point.sequence is not None
        else None
    )
    end = point.local[0].row["end_frame"]
    if end is None or source_id is None:
        yield Moment("point_end", None, "point_end_unresolved")
    else:
        [terminal] = [
            event for event in clip_events if event["source_event_id"] == source_id
        ]
        if terminal["frame"] != end:
            raise ValueError("Stored point end disagrees with its annotation frame")
        yield Moment("point_end", terminal)


def _covers(row: Row, start: int, stop: int) -> bool:
    return bool(row["start_frame"] <= start <= stop < row["end_frame"])


def _identity(rows: list[Row], frame: int) -> Row | None:
    active = [row for row in rows if _covers(row, frame, frame)]
    return active[0] if len(active) == 1 else None


def _id_evidence(row: Row | None, version: str) -> Row | None:
    if row is None:
        return None
    evidence = row["evidence_json"]
    return {
        "id": str(row["id"]),
        "version": row[version],
        "links_sha256": evidence["links_sha256"],
        "start_frame": row["start_frame"],
        "end_frame": row["end_frame"],
        "reason": evidence.get("reason")
        if version == "mapping_version"
        else evidence.get("pair_missing_reason"),
    }


@dataclass(frozen=True)
class Membership:
    identity: Row | None
    player: str | None = None
    pair: Row | None = None
    side: Side | None = None
    reason: str | None = None


def _membership(
    identity: Row | None,
    duplicate_players: set[str],
    pairs: list[Row],
    point: CanonicalPoint,
) -> Membership:
    if identity is None:
        return Membership(None, reason="identity_map_unresolved")
    player = identity["global_player_id"]
    if identity["resolution_status"] != "resolved" or player is None:
        return Membership(identity, reason="player_identity_unresolved")
    if player in duplicate_players:
        return Membership(identity, reason="duplicate_player_identity")
    assignments = [
        pair
        for pair in pairs
        if identity["id"]
        in (pair["first_identity_map_id"], pair["second_identity_map_id"])
    ]
    if len(assignments) != 1:
        return Membership(identity, player, reason="pair_assignment_unresolved")
    [pair] = assignments
    if pair["court_side"] not in (-1, 1) or pair["pair_key"] is None:
        return Membership(identity, player, pair, reason="pair_assignment_unresolved")
    team = point.pairs.get(pair["pair_key"])
    scoring_team = (
        pair["scoring_team"] if pair["resolution_status"] == "resolved" else None
    )
    if team is not None and scoring_team not in (team, None):
        return Membership(identity, player, pair, reason="conflicting_pair_sides")
    side = team or scoring_team
    return Membership(
        identity, player, pair, side, None if side else "pair_side_unresolved"
    )


def _position(
    scene: PositionScene,
    slot: int,
    frame: int,
    uncertainty: int | None,
    membership: Membership,
    a_end: int | None,
) -> Row:
    valid = bool(scene.valid[slot, frame])
    observed = bool(scene.observed[slot, frame])
    quality: Row = {
        "observed": observed,
        "position_valid": valid,
        "rejection_code": int(scene.rejection[slot, frame]),
        "frame_uncertainty": uncertainty,
        "timing_spread_m": None,
        "timing_spread_missing_reason": "position_unavailable",
    }
    reason = (
        "player_not_observed"
        if not observed
        else "body_position_invalid"
        if not valid
        else membership.reason or ("court_end_unresolved" if a_end is None else None)
    )
    if reason is not None:
        return {
            "missing_reason": reason,
            "zone_missing_reason": reason,
            "quality_json": quality,
        }

    assert (
        a_end is not None
        and membership.identity is not None
        and membership.pair is not None
    )
    root = scene.positions[slot, :, :2].astype(np.float64)
    x, y = -a_end * root[frame]
    window_reason: str | None = "event_timing_uncertainty_missing"
    zone = None
    if uncertainty is not None:
        start, stop = frame - uncertainty, frame + uncertainty
        if not 0 <= start <= stop < len(root):
            window_reason = "timing_window_outside_clip"
        elif not (
            _covers(membership.identity, start, stop)
            and _covers(membership.pair, start, stop)
        ):
            window_reason = "timing_window_crosses_identity_or_pair"
        elif not scene.valid[slot, start : stop + 1].all():
            window_reason = "timing_window_position_missing"
        else:
            window = root[start : stop + 1]
            quality["timing_spread_m"] = float(
                np.linalg.norm(window - root[frame], axis=1).max()
            )
            zone = only_known(position_zone(float(py)) for py in window[:, 1])
            window_reason = "timing_window_crosses_zone" if zone is None else None
    quality["timing_spread_missing_reason"] = (
        window_reason if quality["timing_spread_m"] is None else None
    )
    return {
        "x": float(x),
        "y": float(y),
        "zone": zone,
        "zone_missing_reason": window_reason,
        "quality_json": quality,
    }


def _missing(reason: str, uncertainty: int | None) -> Row:
    return {
        "missing_reason": reason,
        "zone_missing_reason": reason,
        "quality_json": {
            "observed": None,
            "position_valid": None,
            "rejection_code": None,
            "frame_uncertainty": uncertainty,
            "timing_spread_m": None,
            "timing_spread_missing_reason": "position_unavailable",
        },
    }


def clip_positions(
    point: CanonicalPoint,
    scene: PositionScene,
    events: list[Row],
    identities: list[Row],
    pairs: list[Row],
) -> Iterator[Row]:
    by_track = group_rows(identities, "local_player_id")
    root = point.local[0] if point.local else None
    binding = (
        root.row["evidence_json"].get(SEQUENCE_BINDING, {}) if root is not None else {}
    )
    winner = (
        point.winner
        if root is not None
        and root.confirmed_outcome
        and root.row["score_source"] == "projects_json"
        and binding.get("score") is not None
        and point.reason is None
        else None
    )
    for moment in point_moments(point, events):
        frame, event = moment.frame, moment.event
        uncertainty = event["frame_uncertainty"] if event is not None else None
        missing_moment = moment.hold
        if len(scene.tracks) != 4:
            missing_moment = missing_moment or "four_player_slots_unavailable"
        memberships = [Membership(None)] * 4
        a_end = None
        if frame is not None and missing_moment is None:
            if not 0 <= frame < scene.positions.shape[1]:
                raise ValueError(
                    "Positioning event is outside the SceneResult timeline"
                )
            active = [
                _identity(by_track.get(int(track), []), frame) for track in scene.tracks
            ]
            duplicates = {
                player
                for player, count in Counter(
                    row["global_player_id"]
                    for row in active
                    if row is not None and row["resolution_status"] == "resolved"
                ).items()
                if count > 1
            }
            active_pairs = [pair for pair in pairs if _covers(pair, frame, frame)]
            memberships = [
                _membership(identity, duplicates, active_pairs, point)
                for identity in active
            ]
            ends = {
                member.pair["court_side"] * (1 if member.side == "A" else -1)
                for member in memberships
                if member.pair is not None and member.side is not None
            }
            a_end = only_known(ends)
            if len(ends) > 1:
                missing_moment = "conflicting_team_ends"

        for slot, member in enumerate(memberships):
            if frame is None or len(scene.tracks) != 4:
                position = _missing(
                    missing_moment or "event_frame_unresolved", uncertainty
                )
            else:
                position = _position(scene, slot, frame, uncertainty, member, a_end)
                if missing_moment is not None:
                    position.update(
                        missing_reason=missing_moment,
                        zone_missing_reason=missing_moment,
                    )
            side = member.side
            outcome = ("won" if winner == side else "lost") if winner and side else None
            outcome_hold = (
                None
                if outcome
                else (
                    point.score_hold_reason or "confirmed_winner_unavailable"
                    if winner is None
                    else member.reason or missing_moment or "pair_side_unresolved"
                )
            )
            yield {
                "point_id": point.id,
                "clip_id": point.clip_id,
                "event_id": event["id"] if event is not None else None,
                "phase": moment.phase,
                "frame": frame,
                "slot": slot,
                "local_track_id": int(scene.tracks[slot])
                if len(scene.tracks) == 4
                else None,
                "player_id": member.player,
                "side": side,
                "winner_side": winner,
                "outcome": outcome,
                "outcome_missing_reason": outcome_hold,
                "x": None,
                "y": None,
                "zone": None,
                "missing_reason": None,
                **position,
                "evidence_json": {
                    "source_event_id": event["source_event_id"]
                    if event is not None
                    else None,
                    "event_status": event["status"] if event is not None else None,
                    "identity": _id_evidence(member.identity, "mapping_version"),
                    "pair": _id_evidence(member.pair, "assignment_version"),
                    "pair_key": member.pair["pair_key"]
                    if member.pair is not None
                    else None,
                    "team_assignment_ids": [
                        str(key) for key in point.pair_evidence(member.pair["pair_key"])
                    ]
                    if member.pair is not None
                    else [],
                    "source_court_end_of_a": a_end,
                    "winner_source": "projects_json" if winner is not None else None,
                    "projects_sha256": binding.get("projects_sha256"),
                    "outcome_label_id": str(binding["label_id"])
                    if binding.get("label_id") is not None
                    else None,
                    "sequence_point_id": str(point.sequence["id"])
                    if point.sequence is not None
                    else None,
                },
            }


def position_coverage(rows: Iterable[Row]) -> Row:
    rows = tuple(rows)
    unassigned = Counter(
        row["outcome_missing_reason"] if row["winner_side"] is not None else row["missing_reason"]
        for row in rows if row["side"] is None
    )
    return {
        "rows": len(rows),
        "with_position": sum(row["x"] is not None for row in rows),
        "with_outcome": sum(row["outcome"] is not None for row in rows),
        "unassigned_by_reason": dict(sorted(unassigned.items())),
        **{
            name: dict(
                sorted(
                    Counter(
                        row[column] for row in rows if row[column] is not None
                    ).items()
                )
            )
            for name, column in (
                ("missing_by_reason", "missing_reason"),
                ("outcome_missing_by_reason", "outcome_missing_reason"),
                ("zone_missing_by_reason", "zone_missing_reason"),
            )
        },
    }
