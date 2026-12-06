"""Read display names only for identities used by the authorized match."""

from collections import defaultdict
from collections.abc import Mapping

from sqlalchemy import Connection, select, tuple_

from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_web.backend.access_store import PlayerProfile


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
