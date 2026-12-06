"""Tables managed by the Tennis Web migrations."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

WEB_SCHEMA = "tennis_web"
AccountStatus = Literal["pending", "approved", "stopped"]
AccountRole = Literal["player", "admin"]


class WebBase(DeclarativeBase):
    metadata = MetaData(schema=WEB_SCHEMA)


class Account(WebBase):
    __tablename__ = "accounts"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'approved', 'stopped')", name="account_status"
        ),
        CheckConstraint("role IN ('player', 'admin')", name="account_role"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    google_sub: Mapped[str] = mapped_column(Text, unique=True)
    email: Mapped[str] = mapped_column(Text)
    display_name: Mapped[str | None] = mapped_column(Text)
    status: Mapped[AccountStatus] = mapped_column(Text, server_default="pending")
    role: Mapped[AccountRole] = mapped_column(Text, server_default="player")


class WebSession(WebBase):
    __tablename__ = "sessions"
    __table_args__ = (Index("ix_sessions_google_sub", "google_sub"),)

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    # Google sign-in precedes the access request and account record.
    google_sub: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class AccessRequest(WebBase):
    __tablename__ = "access_requests"
    __table_args__ = (
        CheckConstraint(
            "(approved_at IS NULL) = (approved_by IS NULL)", name="approval_record"
        ),
        CheckConstraint(
            "(stopped_at IS NULL) = (stopped_by IS NULL)", name="stop_record"
        ),
    )

    account_id: Mapped[UUID] = mapped_column(
        ForeignKey("accounts.id"), primary_key=True
    )
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approved_by: Mapped[str | None] = mapped_column(Text)
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stopped_by: Mapped[str | None] = mapped_column(Text)


class _AccountScope:
    account_id: Mapped[UUID] = mapped_column(
        ForeignKey("accounts.id"), primary_key=True
    )
    owner_team_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)


class AccountPlayer(_AccountScope, WebBase):
    __tablename__ = "account_players"

    identity_scope: Mapped[str] = mapped_column(Text, primary_key=True)
    global_player_id: Mapped[str] = mapped_column(Text, primary_key=True)


class PlayerProfile(WebBase):
    __tablename__ = "player_profiles"
    __table_args__ = (
        CheckConstraint("length(btrim(display_name)) > 0", name="player_display_name"),
    )

    owner_team_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    identity_scope: Mapped[str] = mapped_column(Text, primary_key=True)
    global_player_id: Mapped[str] = mapped_column(Text, primary_key=True)
    display_name: Mapped[str] = mapped_column(Text)


class _MatchScope(_AccountScope):
    match_context_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)


class MatchGrant(_MatchScope, WebBase):
    __tablename__ = "match_grants"


class MediaConsent(_MatchScope, WebBase):
    __tablename__ = "media_consents"

    granted: Mapped[bool]
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    recorded_by: Mapped[str] = mapped_column(Text)
