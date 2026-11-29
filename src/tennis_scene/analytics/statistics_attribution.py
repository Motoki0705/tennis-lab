"""Read persisted attribution for the statistics input.

This reader joins S2/S3 rows. Identity linking, pair construction and A/B
anchoring belong to the writers.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.utils.tennis_scoring import Side

Row = dict[str, Any]
Tables = Mapping[str, list[Row]]
_T = TypeVar("_T")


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
        self.pairs = group_rows(tables["team_pair_assignments"], "clip_id")
        self.derived = (
            {row["ball_event_id"]: row for row in tables["shot_attributions"]}
            if "shot_attributions" in tables
            else None
        )
        self.hitters = {
            row["ball_event_id"]: row
            for row in tables["shot_hitter_estimates"]
            if row["rule_version"] == DEFAULT_THRESHOLDS.rule_version
        }
        self._require_one_version(identities, "mapping_version")
        self._require_one_version(tables["team_pair_assignments"], "assignment_version")

    @staticmethod
    def _require_one_version(rows: list[Row], column: str) -> None:
        versions = {row[column] for row in rows}
        if len(versions) > 1:
            raise ValueError(
                f"Statistics require one {column}, found {sorted(versions)}"
            )

    def shot(self, event: Row) -> Attribution:
        if self.derived is not None:
            row = self.derived.get(event["id"])
            if row is None:
                return Attribution()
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
        clip_id = event["clip_id"]
        hitter = self.hitters.get(event["id"])
        frame = event["frame"]
        width = event["frame_uncertainty"] or 0
        start, end = max(0, frame - width), frame + width
        identity_rows = []
        if hitter is not None and hitter["resolution_status"] == "resolved":
            identity_rows = [
                row
                for row in self.identities.get(clip_id, ())
                if row["local_player_id"] == hitter["local_player_id"]
                and row["start_frame"] <= end
                and start < row["end_frame"]
            ]
        complete = any(_covers(row, start, end) for row in identity_rows)
        player = (
            only_known(row["global_player_id"] for row in identity_rows)
            if complete
            and all(
                row["resolution_status"] == "resolved" and row["global_player_id"]
                for row in identity_rows
            )
            else None
        )
        member_ids = {row["id"] for row in identity_rows} if player else set()
        pairs = [
            row
            for row in self.pairs.get(clip_id, ())
            if row["resolution_status"] == "resolved"
            and _covers(row, start, end)
            and (
                row["court_side"] == event["court_side"]
                and event["court_side"] in (-1, 1)
                or bool(member_ids & self.member_ids(row))
            )
        ]
        # A member and a court side can disagree. Preserve both rows for audit.
        pair = only_known(row["pair_key"] for row in pairs)
        team = only_known(row["scoring_team"] for row in pairs)
        if len({row["pair_key"] for row in pairs if row["pair_key"]}) > 1:
            pair = team = None
        if (
            member_ids
            and pairs
            and not any(member_ids & self.member_ids(row) for row in pairs)
        ):
            # A persisted pair on the event side does not contain the resolved hitter.
            pair = team = None
        return Attribution(
            team,
            pair,
            player,
            (hitter["id"],) if hitter else (),
            tuple(row["id"] for row in identity_rows),
            tuple(row["id"] for row in pairs),
        )

    @staticmethod
    def member_ids(row: Row) -> set[int]:
        return {
            row[key]
            for key in ("first_identity_map_id", "second_identity_map_id")
            if row[key] is not None
        }

    def point_pairs(self, point: Row, frames: list[int]) -> dict[str, Side | None]:
        start, end = point.get("start_frame"), point.get("end_frame")
        if start is None:
            start = min(frames) if frames else None
        if end is None:
            end = max(frames) if frames else None
        if start is None or end is None:
            return {}
        rows = [
            row
            for row in self.pairs.get(point["clip_id"], ())
            if row["pair_key"] and _covers(row, start, end)
        ]
        return {
            key: only_known(row["scoring_team"] for row in group)
            for key, group in group_rows(rows, "pair_key").items()
        }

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
