"""Local Tennis Web administration against the dedicated Web database."""

from __future__ import annotations

import argparse
import json
import os
import sys
from getpass import getpass
from typing import Any
from uuid import UUID

from alembic import command
from sqlalchemy import URL, Connection, delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError

from src.tennis_scene.analytics.db.connection import analytics_engine, database_url
from src.tennis_scene.analytics.db.models import MatchContext
from src.tennis_web.backend import access, matches
from src.tennis_web.backend.access_store import (
    WEB_SCHEMA,
    AccessRequest,
    Account,
    AccountPlayer,
    MatchGrant,
    MediaConsent,
    PlayerProfile,
)
from src.tennis_web.backend.match_list import registered_c16
from src.tennis_web.backend.migration import MIGRATION_DIRECTORY, migration_config
from src.tennis_web.backend.sessions import revoke_account_sessions
from src.utils.configuration.paths import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

_ADMIN_DSN_ENV = "TENNIS_WEB_ADMIN_DATABASE_URL"
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_web.admin",
    fields=(
        BoundaryPathField(
            "migration_directory",
            PathRole.PROJECT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
        ),
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    db = actions.add_parser("db", help="migrate the Web schema")
    db.add_argument("direction", choices=("upgrade", "downgrade"))
    db.add_argument("revision", nargs="?")
    match_list = actions.add_parser("publish-match-list", help="refresh the stored Web match summaries")
    match_list.add_argument("match_id", nargs="?", type=int)
    requests = actions.add_parser("requests", help="list access requests and decisions")
    requests.add_argument("--status", choices=("pending", "approved", "stopped"))
    players = actions.add_parser("players", help="list resolved player IDs for a match")
    players.add_argument("match_id", type=int)
    set_name = actions.add_parser("set-player-name", help="set a local player display name")
    delete_name = actions.add_parser("delete-player-name", help="remove a local player display name")
    for action in (set_name, delete_name):
        action.add_argument("global_player_id")
        action.add_argument("--match-id", type=int, required=True)
    set_name.add_argument("display_name", nargs="?", help="omit to enter the name at a private prompt")
    actions.add_parser("list-player-names", help="list local player display names and their scopes")
    approve = actions.add_parser("approve", help="approve a pending account")
    approve.add_argument("account_id", type=UUID)
    approve.add_argument("--role", choices=("player", "admin"), default="player")
    approve.add_argument("--by", required=True)
    stop = actions.add_parser("stop", help="disable an account")
    stop.add_argument("account_id", type=UUID)
    stop.add_argument("--by", required=True)
    link = actions.add_parser("link-player", help="link an account to a scoped player")
    link.add_argument("account_id", type=UUID)
    link.add_argument("owner_team_id", type=int)
    link.add_argument("identity_scope")
    link.add_argument("global_player_id")
    grant = actions.add_parser("grant-match", help="grant access to a single match")
    grant.add_argument("account_id", type=UUID)
    grant.add_argument("match_id", type=int)
    consent = actions.add_parser(
        "media-consent", help="record or withdraw publication consent"
    )
    consent.add_argument("account_id", type=UUID)
    consent.add_argument("match_id", type=int)
    consent.add_argument("decision", choices=("grant", "withdraw"))
    consent.add_argument("--by", required=True)
    return parser


def _requests(connection: Connection, status: str | None) -> list[dict[str, Any]]:
    query = (
        select(
            Account.id,
            Account.email,
            Account.display_name,
            Account.status,
            Account.role,
            AccessRequest.requested_at,
            AccessRequest.approved_at,
            AccessRequest.approved_by,
            AccessRequest.stopped_at,
            AccessRequest.stopped_by,
        )
        .join_from(Account, AccessRequest)
        .order_by(AccessRequest.requested_at, Account.id)
    )
    if status is not None:
        query = query.where(Account.status == status)
    return [dict(row) for row in connection.execute(query).mappings()]


def _dispatch(connection: Connection, args: argparse.Namespace) -> object:
    if args.action == "requests":
        return _requests(connection, args.status)
    if args.action == "players":
        return [dict(row) for row in access.scoped_players(connection, args.match_id)]
    if args.action == "list-player-names":
        profile = PlayerProfile
        query = select(profile.__table__).order_by(
            profile.owner_team_id, profile.identity_scope, profile.global_player_id,
        )
        return [dict(row) for row in connection.execute(query).mappings()]
    if args.action in {"set-player-name", "delete-player-name"}:
        return _change_player_name(connection, args)
    account_id = args.account_id
    account = connection.execute(
        select(Account.status, Account.role, Account.google_sub)
        .where(Account.id == account_id)
        .with_for_update()
    ).one_or_none()
    if account is None:
        raise ValueError("Unknown account")
    if args.action in {"approve", "stop"}:
        _decide(connection, args, account.status, account.role, account.google_sub)
    elif args.action == "link-player":
        if not access.has_scoped_player(
            connection, args.owner_team_id, args.identity_scope, args.global_player_id
        ):
            raise ValueError("Unknown player in this team and identity scope")
        connection.execute(
            pg_insert(AccountPlayer)
            .values(
                account_id=account_id,
                owner_team_id=args.owner_team_id,
                identity_scope=args.identity_scope,
                global_player_id=args.global_player_id,
            )
            .on_conflict_do_nothing()
        )
    else:
        _set_match_scope(connection, args)
    return {"account_id": account_id, "operation": args.action}


def _change_player_name(connection: Connection, args: argparse.Namespace) -> dict[str, Any]:
    matches = [
        row for row in access.scoped_players(connection, args.match_id)
        if row["global_player_id"] == args.global_player_id
    ]
    if len(matches) != 1:
        raise ValueError("Player ID must identify one resolved player in this match")
    [player] = matches
    profile = PlayerProfile
    keys = {
        key: player[key] for key in ("owner_team_id", "identity_scope", "global_player_id")
    }
    if args.action == "set-player-name":
        provided = args.display_name if args.display_name is not None else getpass("Display name: ")
        name = provided.strip()
        if not name or "\x00" in name:
            raise ValueError("Display name must be nonempty and contain no null characters")
        connection.execute(
            pg_insert(profile).values(**keys, display_name=name).on_conflict_do_update(
                index_elements=[profile.owner_team_id, profile.identity_scope, profile.global_player_id],
                set_={"display_name": name},
            )
        )
    else:
        connection.execute(delete(profile).filter_by(**keys))
    return {**keys, "operation": args.action}


def _decide(
    connection: Connection,
    args: argparse.Namespace,
    status: str,
    role: str,
    subject: str,
) -> None:
    operator = _operator(args)
    if args.action == "approve":
        if status == "approved" and role == args.role:
            return
        if status != "pending":
            raise ValueError("Only pending accounts can be approved")
        account = {"status": "approved", "role": args.role}
        record = {"approved_at": func.now(), "approved_by": operator}
    else:
        revoke_account_sessions(connection, subject)
        if status == "stopped":
            return
        account = {"status": "stopped"}
        record = {"stopped_at": func.now(), "stopped_by": operator}
    updated = connection.execute(
        update(AccessRequest)
        .where(AccessRequest.account_id == args.account_id)
        .values(**record)
        .returning(AccessRequest.account_id)
    ).scalar_one_or_none()
    if updated is None:
        raise ValueError("Account has no access request")
    connection.execute(
        update(Account).where(Account.id == args.account_id).values(**account)
    )


def _operator(args: argparse.Namespace) -> str:
    name: str = args.by
    operator = name.strip()
    if not operator:
        raise ValueError("--by must identify the operator")
    return operator


def _set_match_scope(connection: Connection, args: argparse.Namespace) -> None:
    owner = connection.scalar(
        select(MatchContext.owner_team_id).where(
            MatchContext.id == args.match_id, MatchContext.sport_type == "soft_tennis"
        )
    )
    if owner is None:
        raise ValueError("Unknown soft tennis match")
    scope = {
        "account_id": args.account_id,
        "owner_team_id": owner,
        "match_context_id": args.match_id,
    }
    if args.action == "grant-match":
        connection.execute(
            pg_insert(MatchGrant).values(**scope).on_conflict_do_nothing()
        )
    else:
        fields = {"granted": args.decision == "grant", "recorded_by": _operator(args)}
        connection.execute(
            pg_insert(MediaConsent)
            .values(**scope, **fields)
            .on_conflict_do_update(
                index_elements=[
                    MediaConsent.account_id,
                    MediaConsent.owner_team_id,
                    MediaConsent.match_context_id,
                ],
                set_={**fields, "recorded_at": func.now()},
            )
        )


def main(
    argv: list[str] | None = None,
    *,
    url: str | URL | None = None,
    schema: str = WEB_SCHEMA,
) -> int:
    args = _parser().parse_args(argv)
    try:
        configured = url if url is not None else os.environ.get(_ADMIN_DSN_ENV)
        if not configured:
            raise ValueError(f"Set {_ADMIN_DSN_ENV} to the Web administrator URL")
        target = database_url(configured)
        if args.action == "db":
            roots = RuntimePathRoots.from_mapping(
                {f"{role.value}_root": "." for role in PathRole},
                repository_root=PROJECT_ROOT,
            )
            paths = PATH_BOUNDARY.validate(
                {"migration_directory": MIGRATION_DIRECTORY},
                resolver=PathResolver(roots),
            )
            config = migration_config(
                target,
                schema=schema,
                directory=paths.declared("migration_directory").path,
            )
            if args.direction == "upgrade":
                command.upgrade(config, args.revision or "head")
            else:
                command.downgrade(config, args.revision or "base")
            return 0
        engine = analytics_engine(target)
        result: object
        try:
            with engine.connect().execution_options(schema_translate_map={WEB_SCHEMA: schema}) as connection:
                if args.action == "publish-match-list":
                    connection.execution_options(isolation_level="REPEATABLE READ")
                    with connection.begin():
                        result = {"match_ids": matches.publish_match_list(
                            connection, registered_c16(), args.match_id,
                        )}
                else:
                    with connection.begin():
                        result = _dispatch(connection, args)
            print(json.dumps(result, default=str, ensure_ascii=False))
        finally:
            engine.dispose()
    except (SQLAlchemyError, ValueError) as error:
        print(
            "Tennis Web database operation failed"
            if isinstance(error, SQLAlchemyError)
            else str(error),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
