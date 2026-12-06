"""Read display names only for identities used by the authorized match."""

from collections import defaultdict
from collections.abc import Mapping

from sqlalchemy import Connection, distinct, func, select, tuple_

from src.tennis_scene.analytics.db.models import Clip, PlayerIdentityMap
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_web.backend.access_store import PlayerProfile
from src.tennis_web.backend.schemas import MatchSide, MatchSummary


def read_display_names(
    connection: Connection, owner_team_id: int, identities: list[Row],
) -> dict[str, str]:
    scopes: dict[str, set[str | None]] = defaultdict(set)
    for row in identities:
        if row["resolution_status"] == "resolved" and row["global_player_id"]:
            scopes[row["global_player_id"]].add(row["evidence_json"].get("identity_scope"))
    keys = [
        (scope, player) for player, candidates in scopes.items()
        if len(candidates) == 1 and (scope := next(iter(candidates)))
    ]
    if not keys:
        return {}
    profile = PlayerProfile
    query = select(profile.global_player_id, profile.display_name).where(
        profile.owner_team_id == owner_team_id,
        tuple_(profile.identity_scope, profile.global_player_id).in_(keys),
    )
    return {player_id: name for player_id, name in connection.execute(query)}


def display_name(names: Mapping[str, str], player_id: str | None) -> str | None:
    return names.get(player_id, player_id) if player_id is not None else None


def read_summary_display_names(
    connection: Connection, matches: list[tuple[int, int]],
) -> dict[int, dict[str, str]]:
    if not matches:
        return {}
    # Resolve only the identity keys for the authorized summaries in one query.
    # A global ID with an unknown or ambiguous scope does not pick up a name.
    identity = PlayerIdentityMap
    scope = identity.evidence_json["identity_scope"].as_string()
    players = (
        select(Clip.match_context_id, Clip.owner_team_id, identity.global_player_id, func.min(scope).label("scope"))
        .join_from(Clip, identity, (identity.owner_team_id == Clip.owner_team_id) & (identity.clip_id == Clip.id))
        .where(
            tuple_(Clip.owner_team_id, Clip.match_context_id).in_(matches),
            identity.resolution_status == "resolved", identity.global_player_id.is_not(None),
        )
        .group_by(Clip.match_context_id, Clip.owner_team_id, identity.global_player_id)
        .having(func.count(distinct(scope)) == 1, func.count(scope) == func.count())
        .subquery()
    )
    profile = PlayerProfile
    query = select(players.c.match_context_id, profile.global_player_id, profile.display_name).join_from(
        players, profile,
        (profile.owner_team_id == players.c.owner_team_id)
        & (profile.identity_scope == players.c.scope)
        & (profile.global_player_id == players.c.global_player_id),
    )
    names: dict[int, dict[str, str]] = defaultdict(dict)
    for match_id, player_id, name in connection.execute(query):
        names[match_id][player_id] = name
    return dict(names)


def summary_with_display_names(summary: MatchSummary, names: Mapping[str, str]) -> MatchSummary:
    if not summary.players:
        return summary
    players = {
        player.id: player.model_copy(update={
            "display_name": names.get(player.id, player.id), "name_is_placeholder": player.id not in names,
        })
        for player in summary.players
    }
    pairs = [pair.model_copy(update={
        "label": "ペア " + " / ".join(players[key].display_name for key in pair.player_ids),
        "label_is_placeholder": any(players[key].name_is_placeholder for key in pair.player_ids),
    }) for pair in summary.pairs]

    def named_side(side: MatchSide) -> MatchSide:
        updates: dict[str, object] = {"players": [players[player.id] for player in side.players]}
        sided_pairs = [pair for pair in pairs if pair.side == side.id]
        if len(sided_pairs) == 1:
            updates.update(label=sided_pairs[0].label, label_is_placeholder=sided_pairs[0].label_is_placeholder)
        named: MatchSide = side.model_copy(update=updates)
        return named

    a, b = summary.sides
    named: MatchSummary = summary.model_copy(update={
        "players": list(players.values()), "pairs": pairs, "sides": (named_side(a), named_side(b)),
    })
    return named
