"""Persist requests and scope reads to the account's matches."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import (
    ColumnElement,
    Connection,
    RowMapping,
    Select,
    and_,
    insert,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.tennis_scene.analytics.db.models import Clip, MatchContext, PlayerIdentityMap
from src.tennis_scene.analytics.identity.pairs import MAPPING_VERSION
from src.tennis_web.backend.access_store import (
    AccessRequest,
    Account,
    AccountPlayer,
    AccountRole,
    AccountStatus,
    MatchGrant,
    MediaConsent,
)
from src.tennis_web.backend.schemas import ResponseModel

_IDENTITY_SCOPE = PlayerIdentityMap.evidence_json["identity_scope"].as_string()
_ACCOUNT_INFO = (Account.id, Account.status, Account.role)


class GoogleIdentity(BaseModel):
    sub: Annotated[str, Field(min_length=1, max_length=255)]
    email: Annotated[str, Field(min_length=1, max_length=254)]
    name: Annotated[str, Field(max_length=200)] | None = None


class AccountInfo(ResponseModel):
    id: UUID
    status: AccountStatus
    role: AccountRole


def account_for_google(connection: Connection, subject: str) -> AccountInfo | None:
    row = (
        connection.execute(select(*_ACCOUNT_INFO).where(Account.google_sub == subject))
        .mappings()
        .one_or_none()
    )
    return AccountInfo.model_validate(row) if row is not None else None


def request_access(connection: Connection, identity: GoogleIdentity) -> AccountInfo:
    row = (
        connection.execute(
            pg_insert(Account)
            .values(
                google_sub=identity.sub,
                email=identity.email,
                display_name=identity.name,
            )
            .on_conflict_do_nothing(index_elements=[Account.google_sub])
            .returning(*_ACCOUNT_INFO)
        )
        .mappings()
        .one_or_none()
    )
    if row is not None:
        account: AccountInfo = AccountInfo.model_validate(row)
        connection.execute(insert(AccessRequest).values(account_id=account.id))
        return account
    existing = account_for_google(connection, identity.sub)
    if existing is None:
        raise ValueError("Access request account disappeared")
    return existing


def is_approved(connection: Connection, account_id: UUID) -> bool:
    return (
        connection.scalar(
            select(Account.id).where(
                Account.id == account_id, Account.status == "approved"
            )
        )
        is not None
    )


def _scoped_players() -> Select[Any]:
    return (
        select(
            Clip.owner_team_id,
            Clip.match_context_id,
            _IDENTITY_SCOPE.label("identity_scope"),
            PlayerIdentityMap.global_player_id,
        )
        .join_from(
            Clip,
            PlayerIdentityMap,
            and_(
                PlayerIdentityMap.owner_team_id == Clip.owner_team_id,
                PlayerIdentityMap.clip_id == Clip.id,
            ),
        )
        .where(
            PlayerIdentityMap.mapping_version == MAPPING_VERSION,
            PlayerIdentityMap.resolution_status == "resolved",
            PlayerIdentityMap.global_player_id.is_not(None),
            _IDENTITY_SCOPE.is_not(None),
        )
    )


def scoped_players(connection: Connection, match_id: int) -> list[RowMapping]:
    return list(
        connection.execute(
            _scoped_players()
            .where(Clip.match_context_id == match_id)
            .distinct()
            .order_by(
                Clip.owner_team_id, _IDENTITY_SCOPE, PlayerIdentityMap.global_player_id
            )
        ).mappings()
    )


def has_scoped_player(
    connection: Connection, team_id: int, scope: str, player_id: str
) -> bool:
    query = _scoped_players().where(
        Clip.owner_team_id == team_id,
        scope == _IDENTITY_SCOPE,
        PlayerIdentityMap.global_player_id == player_id,
    )
    return bool(connection.scalar(select(query.exists())))


def visible_match(account_id: UUID) -> ColumnElement[bool]:
    explicit_grant = (
        select(MatchGrant.account_id)
        .where(
            MatchGrant.account_id == account_id,
            MatchGrant.owner_team_id == MatchContext.owner_team_id,
            MatchGrant.match_context_id == MatchContext.id,
        )
        .exists()
    )
    linked_player = (
        _scoped_players()
        .join_from(
            Clip,
            AccountPlayer,
            and_(
                AccountPlayer.owner_team_id == Clip.owner_team_id,
                AccountPlayer.identity_scope == _IDENTITY_SCOPE,
                AccountPlayer.global_player_id == PlayerIdentityMap.global_player_id,
            ),
        )
        .where(
            AccountPlayer.account_id == account_id,
            Clip.owner_team_id == MatchContext.owner_team_id,
            Clip.match_context_id == MatchContext.id,
        )
        .exists()
    )
    return or_(explicit_grant, linked_player)


def has_media_consent(connection: Connection, account_id: UUID, match_id: int) -> bool:
    return bool(
        connection.scalar(
            select(MediaConsent.granted)
            .join_from(
                MediaConsent,
                MatchContext,
                and_(
                    MediaConsent.owner_team_id == MatchContext.owner_team_id,
                    MediaConsent.match_context_id == MatchContext.id,
                ),
            )
            .where(MediaConsent.account_id == account_id, MatchContext.id == match_id)
        )
    )
