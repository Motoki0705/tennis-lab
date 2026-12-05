"""Project stored identities and shot geometry into the Web court frame."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, get_args

from src.tennis_scene.analytics.player_observations.court_ends import (
    UNREGISTERED_COURT_END_INPUT,
    C16Documents,
    read_c16_court_ends,
)
from src.tennis_scene.analytics.statistics_attribution import (
    Row,
    Tables,
    group_rows,
    only_known,
)
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_scene.analytics.statistics_outcomes import OUT_CAUSES
from src.tennis_web.backend.schemas import (
    ContactPosition,
    CourtEndSource,
    LandingPosition,
    MatchPair,
    MatchSide,
    PlayerRef,
    Shot,
    ShotHitter,
    ShotRole,
    StrokeType,
)
from src.utils.tennis_scoring import Side, require_side

_STROKE_LABELS = {
    "groundstroke_forehand": "forehand",
    "groundstroke_backhand": "backhand",
}


def sequence_fact(sequence: Row | None, name: str) -> Any:
    if sequence is None:
        return None
    fact = sequence["facts"].get(name)
    return fact["confirmed"] if fact is not None else None


def _a_end(team: Side, end: int) -> int:
    if type(end) is not int or end not in (-1, 1):
        raise ValueError("A persisted court end must be -1 or +1")
    return end if require_side(team, "court end team") == "A" else -end


class ShotProjection:
    def __init__(self, tables: Tables, c16_documents: C16Documents | None = None):
        self.clips = {row["id"]: row for row in tables["clips"]}
        self.assignments = group_rows(tables["team_pair_assignments"], "clip_id")
        self.crossings = group_rows(tables["net_plane_crossings"], "flight_arc_id")
        self.sequence_by_point = {
            row["point_id"]: row
            for row in tables.get("match_sequence_points", ())
            if row["point_id"] is not None
        }
        identities = {
            row["id"]: row["global_player_id"]
            for row in tables["player_identity_maps"]
            if row["resolution_status"] == "resolved"
            and row["global_player_id"] is not None
        }
        self.players = {
            player: PlayerRef(
                id=player,
                display_name=f"選手 {player}",
                name_is_placeholder=True,
                role=None,
            )
            for player in sorted(set(identities.values()))
        }
        members: dict[str, set[str]] = defaultdict(set)
        votes: dict[str, set[Side]] = defaultdict(set)
        for row in tables["team_pair_assignments"]:
            pair = row["pair_key"]
            if pair is None:
                continue
            members[pair].update(
                identities[link]
                for link in (
                    row["first_identity_map_id"],
                    row["second_identity_map_id"],
                )
                if link in identities
            )
            if (
                row["scoring_team"] is not None
                and row["resolution_status"] == "resolved"
            ):
                votes[pair].add(row["scoring_team"])
        for sequence in self.sequence_by_point.values():
            for role in ("server", "winner"):
                pair, team = (
                    sequence_fact(sequence, f"{role}_{fact}")
                    for fact in ("pair", "team")
                )
                if pair is not None and team is not None:
                    votes[pair].add(team)
        self.scoring_sides = {pair: only_known(known) for pair, known in votes.items()}
        self.c16 = (
            read_c16_court_ends(c16_documents or {}, tables, votes)
            if tables.get("match_sequence_runs")
            else None
        )
        display_sides = self.c16.sides_by_pair.copy() if self.c16 is not None else {}
        display_sides.update(self.scoring_sides)
        self.pairs = {
            pair: MatchPair(
                id=pair,
                label="ペア " + " / ".join(sorted(players)),
                label_is_placeholder=True,
                side=display_sides.get(pair),
                player_ids=sorted(players),
            )
            for pair, players in sorted(members.items())
            if players
        }

    def side(self, side: Side) -> MatchSide:
        pairs = [pair for pair in self.pairs.values() if pair.side == side]
        return MatchSide(
            id=side,
            label=pairs[0].label if len(pairs) == 1 else f"ペア {side}",
            label_is_placeholder=True,
            players=[
                self.players[key]
                for key in sorted({key for pair in pairs for key in pair.player_ids})
            ],
        )

    def _end(
        self, event: Row, frame: int
    ) -> tuple[int | None, CourtEndSource | None, str | None]:
        if (
            self.c16 is not None
            and self.c16.hold_reason == UNREGISTERED_COURT_END_INPUT
        ):
            return None, None, UNREGISTERED_COURT_END_INPUT
        sequence = self.sequence_by_point.get(event["point_id"])
        candidates: list[tuple[int, CourtEndSource]] = []
        explicit_end = sequence_fact(sequence, "team_a_end")
        if explicit_end is not None:
            candidates.append((_a_end("A", explicit_end), "match_sequence"))
        for role in ("server", "winner"):
            team, end = (
                sequence_fact(sequence, f"{role}_{fact}") for fact in ("team", "side")
            )
            if team is not None and end is not None:
                candidates.append((_a_end(team, end), "match_sequence"))
        for row in self.assignments.get(event["clip_id"], ()):
            if (
                row["court_side"] is None
                or not row["start_frame"] <= frame < row["end_frame"]
            ):
                continue
            team = (
                row["scoring_team"] if row["resolution_status"] == "resolved" else None
            )
            if team is None:
                team = self.scoring_sides.get(row["pair_key"])
            if team is not None:
                candidates.append((_a_end(team, row["court_side"]), "pair_assignment"))
        reason = "team_end_unresolved"
        if self.c16 is not None:
            observation = self.c16.by_point.get(event["point_id"])
            if observation is None:
                reason = self.c16.hold_reason
            elif observation.a_end is not None:
                candidates.append((observation.a_end, "c16_player_observations"))
            elif observation.hold_reason is not None:
                reason = observation.hold_reason
        if not candidates:
            return None, None, reason
        end, source = candidates[0]
        if any(other != end for other, _ in candidates):
            return None, None, "conflicting_team_ends"
        return end, source, None

    def _hitter(self, shot: Contact) -> ShotHitter:
        player = only_known(view.attribution.player for view in shot.views)
        pair = self.pairs.get(
            only_known(view.attribution.pair for view in shot.views) or ""
        )
        side = only_known(
            [
                *(view.attribution.team for view in shot.views),
                pair.side if pair is not None else None,
            ]
        )
        return ShotHitter(
            side=side,
            player_id=player,
            status="estimated" if side is not None or player is not None else "unknown",
        )

    def shot(self, shot: Contact, index: int) -> Shot:
        event = shot.views[0].event
        geometry = shot.geometry
        if geometry is not None:
            geometry_event = next(
                view.event
                for view in shot.views
                if view.id == geometry["ball_event_id"]
            )
            end, end_source, reason = self._end(
                geometry_event, geometry["contact_frame"]
            )
        else:
            end, end_source, reason = self._end(event, event["frame"])
        contact, landing = None, None
        contact_reason = landing_reason = reason
        speed, clearance = None, None
        if geometry is not None:
            speed_mps = geometry["outgoing_speed_mps"]
            speed = speed_mps * 3.6 if speed_mps is not None else None
            clearance = only_known(
                row["net_clearance_bottom_m"]
                for row in self.crossings.get(geometry["flight_arc_id"], ())
                if row["is_primary"] and row["crossing_in_net_span"] is True
            )
        if end is not None:
            sign = -end
            contact, contact_reason = _contact_position(geometry, sign)
            landing, landing_reason = _landing_position(shot, sign)
        subtype = shot.subtype
        if subtype is not None:
            subtype = _STROKE_LABELS.get(subtype, subtype)
        role = shot.role
        return Shot(
            id=f"s-{shot.id}",
            index=index,
            time_sec=event["time_s"],
            clip_id=self.clips[event["clip_id"]]["clip_id"],
            hitter=self._hitter(shot),
            stroke=subtype if subtype in get_args(StrokeType) else None,
            role=role if role in get_args(ShotRole) else None,
            court_end_source=end_source,
            contact=contact,
            contact_missing_reason=contact_reason,
            landing=landing,
            landing_missing_reason=landing_reason,
            net_fault=_net_fault(shot),
            speed_kmh=speed,
            net_clearance_m=clearance,
        )


def _contact_position(
    geometry: Row | None, sign: int
) -> tuple[ContactPosition | None, str | None]:
    if geometry is None:
        return None, "shot_geometry_missing"
    x, y = geometry["contact_x_m"], geometry["contact_y_m"]
    if x is None or y is None:
        return None, "contact_coordinates_missing"
    return ContactPosition(
        x=sign * x, y=sign * y, height_m=geometry["contact_height_m"]
    ), None


def _landing_position(
    shot: Contact, sign: int
) -> tuple[LandingPosition | None, str | None]:
    geometry = shot.geometry
    if geometry is None:
        return None, "shot_geometry_missing"
    source = geometry["landing_source_kind"]
    if source is None:
        return None, geometry["landing_missing_reason"]
    x, y = geometry["first_bounce_x_m"], geometry["first_bounce_y_m"]
    if x is None or y is None:
        return None, "landing_coordinates_missing"
    call = shot.landing_call
    return LandingPosition(
        x=sign * x,
        y=sign * y,
        source=source,
        call="in" if call == "in" else "out" if call in OUT_CAUSES else "unknown",
    ), None


def _net_fault(shot: Contact) -> bool | None:
    if shot.immediate == "net_error":
        return True
    if shot.immediate in ("legal", "in", *OUT_CAUSES):
        return False
    if shot.immediate == "fault":
        cause = only_known(attempt["fault_cause"] for attempt in shot.attempts)
        if cause is not None:
            return cause in ("net", "net_error", "net_fault")
    return None
