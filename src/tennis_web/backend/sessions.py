"""Issue and revoke the Web sessions referenced by Auth.js and API tokens."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

from sqlalchemy import Connection, delete, func, insert, select

from src.tennis_web.backend.access_store import Account, AccountStatus, WebSession

_LIFETIME = timedelta(days=30)


def _lock_subject(connection: Connection, subject: str) -> None:
    # The account may not exist yet. Serialize new sessions with account stops
    # without granting the session writer UPDATE permission on accounts.
    connection.execute(
        select(func.pg_advisory_xact_lock(func.hashtextextended(subject, 0)))
    )


def issue_session(connection: Connection, subject: str) -> UUID | None:
    _lock_subject(connection, subject)
    status = connection.scalar(
        select(Account.status).where(Account.google_sub == subject)
    )
    if status == "stopped":
        return None
    connection.execute(
        delete(WebSession).where(
            WebSession.google_sub == subject, WebSession.expires_at <= func.now()
        )
    )
    session_id: UUID = connection.execute(
        insert(WebSession)
        .values(google_sub=subject, expires_at=func.now() + _LIFETIME)
        .returning(WebSession.id)
    ).scalar_one()
    return session_id


def active_google_session(
    connection: Connection, session_id: UUID, subject: str
) -> bool:
    return (
        connection.scalar(
            select(WebSession.id).where(
                WebSession.id == session_id,
                WebSession.google_sub == subject,
                WebSession.expires_at > func.now(),
            )
        )
        is not None
    )


def account_status(
    connection: Connection, session_id: UUID, account_id: UUID
) -> AccountStatus | None:
    status: AccountStatus | None = connection.scalar(
        select(Account.status)
        .join_from(Account, WebSession, Account.google_sub == WebSession.google_sub)
        .where(
            Account.id == account_id,
            WebSession.id == session_id,
            WebSession.expires_at > func.now(),
        )
    )
    return status


def revoke_session(connection: Connection, session_id: UUID, subject: str) -> None:
    connection.execute(
        delete(WebSession).where(
            WebSession.id == session_id, WebSession.google_sub == subject
        )
    )


def revoke_account_sessions(connection: Connection, subject: str) -> None:
    _lock_subject(connection, subject)
    connection.execute(delete(WebSession).where(WebSession.google_sub == subject))
