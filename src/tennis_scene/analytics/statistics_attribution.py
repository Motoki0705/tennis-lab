"""Read S3 shot attribution and persisted point-level pair context."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from src.utils.tennis_scoring import Side

Row = dict[str, Any]
Tables = Mapping[str, list[Row]]
_T = TypeVar("_T")
_MISSING_ATTRIBUTION = "s3_shot_attribution_missing"


def only_known(values: Iterable[_T | None]) -> _T | None:
    known = {value for value in values if value is not None}
    return next(iter(known)) if len(known) == 1 else None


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


def _covers(row: Row, start: int, end: int) -> bool:
    return bool(row["start_frame"] <= start <= end < row["end_frame"])


class AttributionReader:
    def __init__(self, tables: Tables):
        identities = tables["player_identity_maps"]
        self.players = {
            row["global_player_id"]
            for row in identities
            if row["resolution_status"] == "resolved" and row["global_player_id"]
        }
        self.identities = group_rows(identities, "clip_id")
        assignments = tables["team_pair_assignments"]
        self.pairs = group_rows(assignments, "clip_id")
        if (identities or assignments) and "shot_attributions" not in tables:
            raise ValueError(
                "Persisted identities or pairs require S3 shot_attributions"
            )
        attributions = tables.get("shot_attributions", [])
        self.attributions = {row["ball_event_id"]: row for row in attributions}
        if len(self.attributions) != len(attributions):
            raise ValueError("Multiple S3 shot_attributions rows for one ball event")
        self._require_one_version(identities, "mapping_version")
        self._require_one_version(assignments, "assignment_version")

    @staticmethod
    def _require_one_version(rows: list[Row], column: str) -> None:
        versions = {row[column] for row in rows}
        if len(versions) > 1:
            raise ValueError(
                f"Statistics require one {column}, found {sorted(versions)}"
            )

    def shot(self, event: Row) -> Attribution:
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
