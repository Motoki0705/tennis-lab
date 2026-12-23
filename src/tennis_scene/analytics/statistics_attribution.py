"""Read S3 shot attribution and persisted point-level pair context."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from src.tennis_scene.analytics.identity.pairs import active_pair_assignments
from src.utils.tennis_scoring import Side, other_side

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_estimates import EstimatedInput

Row = dict[str, Any]
Tables = Mapping[str, list[Row]]
_T = TypeVar("_T")
_MISSING_ATTRIBUTION = "s3_shot_attribution_missing"


class AttributionReading(Protocol):
    def identity(self, row: Row) -> Row: ...

    def pair(self, row: Row) -> Row: ...

    def attribution(self, row: Row) -> Row: ...


def only_known(values: Iterable[_T | None]) -> _T | None:
    known: _T | None = None
    for value in values:
        if value is None or value == known:
            continue
        if known is not None:
            return None
        known = value
    return known


def group_rows(rows: Iterable[Row], column: str) -> dict[Any, list[Row]]:
    groups: dict[Any, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row[column]].append(row)
    return dict(groups)


@dataclass(frozen=True)
class Attribution:
    team: Side | None = None
    pair: str | None = None
    player: str | None = None
    hitter_ids: tuple[int, ...] = ()
    identity_ids: tuple[int, ...] = ()
    pair_ids: tuple[int, ...] = ()
    player_missing_reason: str | None = None
    pair_missing_reason: str | None = None
    team_missing_reason: str | None = None
    player_estimates: tuple[EstimatedInput, ...] = ()
    pair_estimates: tuple[EstimatedInput, ...] = ()
    team_estimates: tuple[EstimatedInput, ...] = ()

    def estimates_for(self, subject: str) -> tuple[EstimatedInput, ...]:
        if subject == "player":
            return self.player_estimates
        if subject == "pair":
            return self.pair_estimates
        return self.team_estimates


@dataclass(frozen=True)
class ReviewedPointAttribution:
    teams: dict[str, Side]
    pair_ids: dict[str, tuple[int, ...]]
    server: Attribution | None
    server_contact_id: int | None
    server_hold: str | None


def _covers(row: Row, start: int, end: int) -> bool:
    return bool(row["start_frame"] <= start <= end < row["end_frame"])


def opening_pair_assignments(
    sequence: Row, anchor: Row, server: Side, assignments: Iterable[Row],
) -> dict[str, tuple[Side, int]]:
    """Link the reviewed server and receive side to the S3 pairs at the opening."""
    end = anchor["court_side"]
    facts = sequence["facts"]
    if end not in (-1, 1) or facts["server_side"]["confirmed"] not in (None, end):
        return {}
    pairs: dict[str, tuple[Side, int]] = {}
    for court_end, team in ((end, server), (-end, other_side(server))):
        candidates = [
            row for row in assignments
            if row["court_side"] == court_end and row["pair_key"] is not None
            and row["first_identity_map_id"] is not None
            and _covers(row, anchor["frame"], anchor["frame"])
        ]
        if len(candidates) != 1:
            continue
        [pair] = candidates
        key = pair["pair_key"]
        if pair["scoring_team"] not in (None, team) or (
            team == server and facts["server_pair"]["confirmed"] not in (None, key)
        ):
            continue
        if key in pairs:
            del pairs[key]
        else:
            pairs[key] = (team, pair["id"])
    return pairs


class AttributionReader:
    def __init__(self, tables: Tables, reading: AttributionReading | None = None):
        identities = tables["player_identity_maps"]
        assignments = active_pair_assignments(tables["team_pair_assignments"])
        attributions = tables.get("shot_attributions", [])
        if reading is not None:
            identities = [reading.identity(row) for row in identities]
            assignments = [reading.pair(row) for row in assignments]
            attributions = [reading.attribution(row) for row in attributions]
        self.players = {
            row["global_player_id"]
            for row in identities
            if row["resolution_status"] == "resolved" and row["global_player_id"]
        }
        self.identities = group_rows(identities, "clip_id")
        self.pairs = group_rows(assignments, "clip_id")
        if (identities or assignments) and "shot_attributions" not in tables:
            raise ValueError(
                "Persisted identities or pairs require S3 shot_attributions"
            )
        self.attributions = {row["ball_event_id"]: row for row in attributions}
        if len(self.attributions) != len(attributions):
            raise ValueError("Multiple S3 shot_attributions rows for one ball event")
        self._require_one_version(identities, "mapping_version")
        for clip_assignments in self.pairs.values():
            self._require_one_version(clip_assignments, "assignment_version")

    @staticmethod
    def _require_one_version(rows: list[Row], column: str) -> None:
        versions = {row[column] for row in rows}
        if len(versions) > 1:
            raise ValueError(
                f"Statistics require one {column}, found {sorted(versions)}"
            )

    def _attribution(self, event: Row) -> Attribution:
        row = self.attributions.get(event["id"])
        if row is None:
            return Attribution(
                player_missing_reason=_MISSING_ATTRIBUTION,
                pair_missing_reason=_MISSING_ATTRIBUTION,
                team_missing_reason=_MISSING_ATTRIBUTION,
            )
        return Attribution(
            team=row["scoring_team"],
            pair=row["pair_key"],
            player=row["global_player_id"],
            hitter_ids=(row["hitter_estimate_id"],)
            if row["hitter_estimate_id"]
            else (),
            identity_ids=(row["player_identity_map_id"],)
            if row["player_identity_map_id"]
            else (),
            pair_ids=(row["team_pair_assignment_id"],)
            if row["team_pair_assignment_id"]
            else (),
            player_missing_reason=row["identity_missing_reason"],
            pair_missing_reason=row["pair_missing_reason"],
            team_missing_reason=row["scoring_team_missing_reason"],
        )

    def shot(self, event: Row, teams: Mapping[str, Side] | None = None) -> Attribution:
        attribution = self._attribution(event)
        if teams is None:
            return attribution
        team = teams.get(attribution.pair) if attribution.pair is not None else None
        if team is not None and attribution.team not in (None, team):
            return replace(attribution, team=None, team_missing_reason="reviewed_shot_team_conflict")
        return replace(
            attribution, team=team,
            team_missing_reason=None if team is not None else "reviewed_shot_pair_team_unresolved",
        )

    def reviewed_point(
        self, point: Row, sequence: Row, events: Iterable[Row],
        pairs: Mapping[str, tuple[Side, int]],
    ) -> ReviewedPointAttribution:
        """Join the ledger server to S3's opening pair and hitter on the same end."""
        anchor = next((event for event in events if event["id"] == sequence["anchor_event_id"]), None)
        if anchor is None or anchor["court_side"] not in (-1, 1):
            return ReviewedPointAttribution({}, {}, None, None, "reviewed_opening_end_unresolved")
        server: Side = point["server_team"]
        end = anchor["court_side"]
        facts = sequence["facts"]
        if facts["server_side"]["confirmed"] not in (None, end):
            return ReviewedPointAttribution({}, {}, None, None, "reviewed_opening_end_conflict")
        teams = {key: team for key, (team, _) in pairs.items()}
        evidence: dict[str, tuple[int, ...]] = {
            key: (row_id,) for key, (_, row_id) in pairs.items()
        }
        shot = self.shot(anchor, teams)
        if shot.player is None or not shot.identity_ids:
            hold = shot.player_missing_reason or "reviewed_server_identity_unresolved"
        elif shot.team != server or not shot.pair_ids:
            hold = shot.pair_missing_reason or "reviewed_server_pair_unresolved"
        elif facts["server_player"]["confirmed"] not in (None, shot.player):
            hold = "reviewed_server_player_conflict"
        else:
            return ReviewedPointAttribution(teams, evidence, shot, anchor["id"], None)
        return ReviewedPointAttribution(teams, evidence, None, None, hold)

    def point_pairs(
        self, point: Row, frames: list[int], *, include_unlabelled: bool = False,
    ) -> tuple[dict[str, Side | None], dict[str, tuple[int, ...]]]:
        start, end = point.get("start_frame"), point.get("end_frame")
        if start is None:
            start = min(frames) if frames else None
        if end is None:
            end = max(frames) if frames else None
        if start is None or end is None:
            return {}, {}
        rows = [
            row
            for row in self.pairs.get(point["clip_id"], ())
            if row["pair_key"] and _covers(row, start, end)
        ]
        teams = {}
        evidence = {}
        for key, group in group_rows(rows, "pair_key").items():
            team: Side | None = only_known(row["scoring_team"] for row in group)
            teams[key] = team
            if team is not None or include_unlabelled:
                evidence[key] = tuple(
                    sorted(row["id"] for row in group if row["scoring_team"] == team)
                )
        return teams, evidence

    def singles_receiver(
        self, clip_id: int, frame: int, receiver_team: Side | None
    ) -> str | None:
        if receiver_team is None:
            return None
        members = {
            row["first_identity_map_id"]
            for row in self.pairs.get(clip_id, ())
            if row["resolution_status"] == "resolved"
            and row["scoring_team"] == receiver_team
            and row["second_identity_map_id"] is None
            and _covers(row, frame, frame)
        }
        return only_known(
            row["global_player_id"]
            for row in self.identities.get(clip_id, ())
            if row["id"] in members
            and row["resolution_status"] == "resolved"
            and _covers(row, frame, frame)
        )
