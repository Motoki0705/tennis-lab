"""Bind match-local player evidence for the best-estimate statistics reading."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES
from src.tennis_scene.analytics.metrics import MATCH_SEQUENCE_SOURCE
from src.tennis_scene.analytics.statistics_attribution import (
    Attribution,
    AttributionReader,
    AttributionReading,
    Row,
    Tables,
)
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
)
from src.tennis_scene.analytics.statistics_outcomes import PointFacts
from src.utils.tennis_scoring import Side

Inputs = tuple[EstimatedInput, ...]
_FIRST_SERVE = "first_serving_pair_is_a"
_ROSTER_GAPS = {"court_roster_incomplete", "court_roster_not_stable"}


def _distance(row: Row, frame: int) -> int:
    return int(max(row["start_frame"] - frame, frame - row["end_frame"] + 1, 0))


def _nearest(rows: Iterable[Row], frame: int) -> Row | None:
    # Bounds are half-open. Prefer the earlier observation at an equal distance.
    return min(rows, key=lambda r: (_distance(r, frame), r["start_frame"], r["id"]), default=None)


class EstimatedAttributionReader(AttributionReader):
    """Resolve shots first, then anchor the physical pairs once in source time."""

    def __init__(self, tables: Tables, events: list[Row], reading: AttributionReading | None) -> None:
        super().__init__(tables, reading)
        self.maps = {row["id"]: row for rows in self.identities.values() for row in rows}
        hitters = {row["id"]: row for row in tables["shot_hitter_estimates"]}
        self.stable = [
            row for rows in self.pairs.values() for row in rows if row["pair_key"] is not None
        ]
        self.clips = {row["id"]: row for row in tables["clips"]}
        self.shots: dict[int, Attribution] = {}
        serves = []
        linked_serves = {row["ball_event_id"] for row in tables["serve_attempts"]}
        for event in events:
            if event["kind"] != "shot" or not statistically_eligible(event) or event["adopted"] is False:
                continue
            # Projection can hold an entire point while its opening serve is
            # already observed. An explicitly out-of-play annotation stays out.
            provenance = event["provenance_json"]
            in_play = provenance.get("annotation_in_point", event["in_point"])
            if (
                in_play and provenance.get("outside_point_reason") != "projects_not_point"
                and (event["subtype"] in SERVE_SUBTYPES or event["id"] in linked_serves)
            ):
                serves.append(event)
            row = self.attributions.get(event["id"])
            if row is None:
                continue
            original = super()._attribution(event)
            actor = self._player(original, event, row, hitters.get(row["hitter_estimate_id"]))
            self.shots[event["id"]] = self._pair(actor, event)
        self.teams: dict[str, Side] = {}
        self.anchor: Inputs = ()
        if serves:
            first = min(serves, key=lambda e: (
                self.clips[e["clip_id"]]["global_start_sec"] + e["time_s"], e["id"],
            ))
            self._anchor(first)

    def _player(self, actor: Attribution, event: Row, row: Row, hitter: Row | None) -> Attribution:
        if actor.player is not None:
            return actor
        frame = event["frame"]
        inputs: Inputs = ()
        if actor.player_missing_reason == "hitter_unresolved" and hitter is not None:
            candidates = [c for c in hitter["candidates_json"] if c["score"] is not None]
            if not candidates:
                return actor
            best = max(candidates, key=lambda c: (c["score"], -c["local_player_index"]))
            track = best["local_player_id"]
            index = best["local_player_index"]
            inputs = (EstimatedInput("shot_hitter_estimates", hitter["id"], "local_player_id",
                                     "hitter_unresolved", "highest_hitter_score", track),)
        elif actor.player_missing_reason in ("frame_global_identity_unresolved", "global_identity_unresolved"):
            track, index = row["local_player_id"], row["local_player_index"]
        else:
            return actor
        # A track number has no identity meaning in another clip.
        identity = _nearest((
            item for item in self.identities.get(event["clip_id"], ())
            if item["local_player_id"] == track and item["global_player_id"] is not None
            and item.get("evidence_json", {}).get("local_player_index") == index
        ), frame)
        if identity is None:
            return actor
        player = identity["global_player_id"]
        if _distance(identity, frame) or actor.pair_missing_reason == "global_identity_unresolved":
            inputs += (EstimatedInput("ball_events", event["id"], "global_player_id",
                                      "global_identity_unresolved", "nearest_track_identity", player),)
        return replace(actor, player=player, player_missing_reason=None,
                       identity_ids=(identity["id"],), player_estimates=inputs)

    def _members(self, pair: Row) -> set[str]:
        return {
            self.maps[key]["global_player_id"]
            for key in (pair["first_identity_map_id"], pair["second_identity_map_id"])
            if key in self.maps and self.maps[key]["global_player_id"] is not None
        }

    def _neighbor(self, event: Row, candidates: list[Row]) -> Row | None:
        clip, frame = event["clip_id"], event["frame"]
        local = _nearest((row for row in candidates if row["clip_id"] == clip), frame)
        if local is not None:
            return local
        time = self.clips[clip]["global_start_sec"] + event["time_s"]

        def distance(row: Row) -> tuple[float, float, int]:
            source = self.clips[row["clip_id"]]
            start = source["global_start_sec"] + row["start_frame"] / source["fps"]
            end = source["global_start_sec"] + (row["end_frame"] - 1) / source["fps"]
            return max(start - time, time - end, 0), start, row["id"]

        return min(candidates, key=distance, default=None)

    def _pair(self, actor: Attribution, event: Row) -> Attribution:
        if actor.pair is not None or actor.player is None:
            return actor
        reason = actor.pair_missing_reason
        if reason is None or (
            reason not in _ROSTER_GAPS
            and reason not in ("global_identity_unresolved", "court_pair_unresolved", "hitter_unresolved")
        ):
            return actor
        court = self._neighbor(event, [row for row in self.stable if actor.player in self._members(row)])
        if court is None:
            return actor
        key = court["pair_key"]
        inputs = actor.player_estimates
        if reason in _ROSTER_GAPS or (reason == "global_identity_unresolved" and not inputs):
            inputs += (EstimatedInput("ball_events", event["id"], "roster", reason,
                                      "nearest_stable_roster", sorted(self._members(court))),)
        inputs += (EstimatedInput("ball_events", event["id"], "pair_key", "court_pair_unresolved",
                                  "nearest_player_pair", key),)
        return replace(
            actor, pair=key, pair_ids=(court["id"],), pair_missing_reason=None, pair_estimates=inputs,
            team=court["scoring_team"], team_estimates=inputs,
            team_missing_reason=court.get("evidence_json", {}).get("scoring_team_missing_reason"),
        )

    def _anchor(self, event: Row) -> None:
        keys = {row["pair_key"] for row in self.stable}
        if len(keys) != 2 or any(row["scoring_team"] is not None for row in self.stable):
            return
        if any(row.get("evidence_json", {}).get("scoring_team_missing_reason") not in (
            None, "no_confirmed_scoring_anchor",
        ) for row in self.stable):
            return
        actor = self.shots.get(event["id"])
        serving = actor.pair if actor is not None else None
        support = actor.pair_estimates if actor is not None else ()
        if event["court_side"] in (-1, 1):
            row = _nearest((r for r in self.stable if r["clip_id"] == event["clip_id"]
                            and r["court_side"] == event["court_side"]), event["frame"])
            if row is not None and (serving is None or not _distance(row, event["frame"])):
                serving = row["pair_key"]
                support = ()
        if serving is None or serving not in keys:
            return
        [other] = keys - {serving}
        self.teams = {serving: "A", other: "B"}
        self.anchor = (*contact_estimates(event), *support, EstimatedInput(
            "ball_events", event["id"], "scoring_teams", "no_confirmed_scoring_anchor",
            _FIRST_SERVE, self.teams,
        ))

    def _attribution(self, event: Row) -> Attribution:
        actor = self.shots.get(event["id"])
        return actor if actor is not None else super()._attribution(event)

    def shot(self, event: Row, teams: Mapping[str, Side] | None = None) -> Attribution:
        actor = super().shot(event, teams)
        if teams is not None:
            # The reviewed opening already defines the team. Its only
            # possible estimated dependency here is the physical pair.
            return replace(actor, team_estimates=actor.pair_estimates)
        if actor.team is None and actor.pair is not None and actor.pair in self.teams:
            return replace(actor, team=self.teams[actor.pair], team_missing_reason=None,
                           team_estimates=(*actor.pair_estimates, *self.anchor))
        return actor

    def _diagonal(self, event: Row, server: str | None, *, conflicting_hitter: bool) -> str | None:
        positions = {
            row["global_player_id"]: xy
            for row in self.identities.get(event["clip_id"], ())
            if row["resolution_status"] == "resolved" and row["global_player_id"] is not None
            and (xy := row.get("evidence_json", {}).get("serve_root_xy_m", {}).get(str(event["frame"])))
        }
        if server is None or server not in positions:
            return None
        x, y = positions[server]
        if not x or not y:
            return None
        if conflicting_hitter and (event["court_side"] not in (-1, 1) or event["court_side"] * y <= 0):
            return None
        # Rank the opposite end toward the opposite lateral sideline, in
        # world coordinates. This is invariant to a 180-degree court change.
        candidates = sorted(
            (x * rx, player) for player, (rx, ry) in positions.items() if y * ry < 0 and x * rx < 0
        )
        if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
            return None
        return str(candidates[0][1])

    def _roles(self, point: PointFacts) -> PointFacts:
        serves = [
            shot for shot in point.shots
            if shot.role == "serve" and shot.excluded is None
            and (shot.attribution.player is not None or point.server_player is not None)
        ]
        if not serves:
            return point
        delivery = next((shot for shot in serves if shot.immediate == "in"), serves[0])
        actor, event = delivery.attribution, delivery.event
        # Choosing a later contact over the opening one depends on its in call.
        selection = delivery.immediate_estimates if point.reviewed_play is not None and delivery is not serves[0] else ()
        support = (*actor.player_estimates, *contact_estimates(event), *selection)
        # Non-sequence binding can already have obtained the server from a
        # newly attributed shot. The inferred identity still needs its source.
        inferred = (
            point.row.get("score_source") != MATCH_SEQUENCE_SOURCE and point.server_contact_id is None
            and point.server_player == actor.player and bool(actor.team_estimates or actor.player_estimates)
        )
        if (point.server_player is None or inferred) and point.server_player_hold is None and actor.player is not None:
            point = replace(point, server_player=actor.player, server_contact_id=delivery.id, server_estimates=(
                *support, *(actor.team_estimates if inferred else ()),
                EstimatedInput("points", point.id, "server_player", "server_player_unknown",
                               "serve_contact_hitter", actor.player),
            ))
        if point.receiver_player is None and point.server_player_hold is None:
            receiver = self._diagonal(
                event, point.server_player,
                conflicting_hitter=actor.player is not None and actor.player != point.server_player,
            )
            if receiver is not None:
                point = replace(point, receiver_player=receiver, receiver_estimates=(
                    *point.server_estimates, *contact_estimates(event), *selection,
                    EstimatedInput("points", point.id, "receiver_player", "designated_receiver_unknown",
                                   "diagonal_to_server", receiver),
                ))
        return point

    def complete_points(self, points: Iterable[PointFacts]) -> dict[int, PointFacts]:
        # Use only originally supported point rosters as neighbors. Never let
        # an estimate become the source for the next gap.
        ordered = sorted(points, key=lambda p: (p.clip["global_start_sec"], p.row["start_frame"] or 0, p.id))
        observed = {i: p for i, p in enumerate(ordered) if len(p.pairs) == 2}
        result = {}
        for i, original in enumerate(ordered):
            point = self._roles(original)
            if len(point.pairs) < 2 and observed:
                neighbor = observed[min(observed, key=lambda j: (abs(i - j), j))]
                if point.pairs.keys() <= neighbor.pairs.keys():
                    point = replace(
                        point, pairs={**neighbor.pairs, **point.pairs},
                        pair_assignment_ids={**neighbor.pair_assignment_ids, **point.pair_assignment_ids},
                        pair_estimates=(EstimatedInput("points", point.id, "pairs", "pair_participation_unknown",
                                                       "nearest_point_pairs", sorted(neighbor.pairs)),),
                    )
            if any(team is None and key in self.teams for key, team in point.pairs.items()):
                teams = {key: team or self.teams.get(key) for key, team in point.pairs.items()}
                point = replace(point, pairs=teams, team_estimates=(
                    *self.anchor,
                    EstimatedInput("points", point.id, "scoring_teams", "scoring_team_unknown", _FIRST_SERVE, teams),
                ))
            result[point.id] = point
        return result
