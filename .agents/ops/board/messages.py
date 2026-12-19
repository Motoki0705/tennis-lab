"""Append-only posts, frozen mentions and explicit read/response operations."""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from lib.identity import SESSION_ENGINES

from .access import as_parent, as_participant, parent_state, registry
from .delivery import Notifiers, dispatch
from .errors import BoardError, QuestionAlreadyAnswered
from .membership import assignment_owners, reference, require_name
from .names import by_id, load_names, resolve_name, timestamp
from .participants import HUMAN, Human, Participant
from .prose import without_code
from .questions import Details
from .records import (
    PostProjection,
    human_question,
    post_row,
    post_view,
    require_participant,
    require_thread_participant,
)
from .safety import MAX_BODY_LENGTH, MAX_SUBJECT_LENGTH, public, text, truncate
from .service import _runtime_states
from .storage import Store, directory, session_schema

# A word/email/path prefix prevents an @ token from becoming a board mention.
MENTION = re.compile(r"(?<![\w@.+/\-])@([A-Za-z]+)(?![\w@\-])", re.ASCII)


def _mentions(body: str) -> list[str]:
    """Extract catalog names and reserved recipients from prose, excluding code."""
    catalog = {name.casefold() for name in load_names()} | {"all", "human"}
    return sorted(
        {match[1].casefold() for match in MENTION.finditer(without_code(body))}
        & catalog
    )


def _recipient(
    connection: sqlite3.Connection, assignment: Participant, parents: Mapping[str, Any]
) -> str:
    if isinstance(assignment, Human):
        return "available"
    if assignment.retired_at is not None:
        raise BoardError("recipient name is retired")
    owners = assignment_owners(connection, parents, assignment)
    if not owners:
        raise BoardError("recipient has no registered assignment or is retired")
    owner = next(iter(owners.values()))
    engine = owner["session"].partition(":")[0]
    if engine not in SESSION_ENGINES:
        raise BoardError("invalid recipient engine identity")
    return (
        "pending"
        if any(row["status"] == "active" for row in owners.values())
        else "held"
    )


def _destinations(
    connection: sqlite3.Connection,
    parents: Mapping[str, Any],
    sender: Participant,
    to: Sequence[str],
    original: dict[str, Any] | None,
    live_sessions: set[str] | None = None,
) -> tuple[list[Participant], bool]:
    destinations: dict[int | None, Participant] = {}
    if original is not None and original["sender_assignment_id"] != sender.id:
        if original["sender_assignment_id"] is None:
            assignment: Participant = HUMAN
        else:
            assignment = by_id(connection, original["sender_assignment_id"])
        destinations[assignment.id] = assignment
    broadcast = any(value.casefold() == "all" for value in to)
    for value in to:
        if value.casefold() == "all":
            for identity in sorted(live_sessions or ()):
                assignment = require_name(connection, parents, identity)
                if assignment.id != sender.id:
                    destinations[assignment.id] = assignment
        else:
            assignment = (
                HUMAN
                if value.casefold() == "human"
                else resolve_name(connection, value)
            )
            if assignment.id == sender.id:
                raise BoardError("sender cannot be a recipient")
            destinations[assignment.id] = assignment
    if not destinations:
        raise BoardError("post requires at least one recipient")
    return sorted(destinations.values(), key=lambda entry: entry.id or 0), broadcast


def _identity(connection: sqlite3.Connection, now: datetime) -> tuple[str, str]:
    timestamp(now)  # Reject naive time before arithmetic.
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    elapsed = now.astimezone(UTC) - epoch
    micros = (elapsed.days * 86400 + elapsed.seconds) * 1000000 + elapsed.microseconds
    previous = connection.execute(
        "SELECT id FROM posts ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if previous is not None:
        micros = max(micros, int(previous[0][:16], 16) + 1)
    if not 0 <= micros < 2**64:
        raise BoardError("board clock is outside the supported range")
    try:
        stamp = timestamp(epoch + timedelta(microseconds=micros))
    except OverflowError:
        raise BoardError("board clock is outside the supported range") from None
    return f"{micros:016x}{secrets.token_hex(8)}", stamp


def _mark_read(
    connection: sqlite3.Connection, post_id: str, assignment_id: int | None, stamp: str
) -> None:
    connection.execute(
        "UPDATE recipients SET read_at=COALESCE(read_at, ?) WHERE post_id=? AND assignment_id IS ?",
        (stamp, post_id, assignment_id),
    )


def _created(
    env: Mapping[str, str], post_id: str, project_post: PostProjection
) -> dict[str, Any]:
    with parent_state(env) as parents, Store(directory(env)).read() as connection:
        result = {"post": project_post(connection, post_id)}
        public(result, parents, env)
        return result


def _active_owners(parents: Mapping[str, Any]) -> dict[str, tuple[str, int]]:
    return {
        key: (row["session"], row["generation"])
        for key, row in parents.items()
        if row["status"] == "active"
    }


def _question_reference(
    connection: sqlite3.Connection,
    sender: Participant,
    parents: Mapping[str, Any],
    parent: int,
) -> tuple[str, int]:
    if isinstance(sender, Human):
        raise BoardError("question subject requires an assigned session")
    matches = [
        (repo, number)
        for key, owner in assignment_owners(connection, parents, sender).items()
        if owner["status"] == "active"
        for repo, number in (reference(key),)
        if number == parent
    ]
    if len(matches) != 1:
        raise BoardError("question subject must identify one assigned issue")
    return matches[0]


def _create(
    env: Mapping[str, str],
    *,
    to: Sequence[str],
    kind: str,
    subject: str,
    body: str,
    original_id: str | None,
    notifiers: Notifiers | None,
    now: datetime | None,
    human: bool,
    question_action: Literal["ask", "resolve"] | None = None,
    question_details: Details | None = None,
    question_parent: int | None = None,
    project_post: PostProjection = post_view,
) -> dict[str, Any]:
    if notifiers is not None and set(notifiers) - {"claude", "codex"}:
        raise BoardError("unknown board notification engine")
    destinations = [HUMAN.name] if question_action else [*to, *_mentions(body)]
    observed_owners = None
    live_sessions = None
    if any(value.casefold() == "all" for value in destinations):
        # Herdr subprocesses must run before taking the registry/SQLite locks.
        observed_owners = _active_owners(registry(env))
        states = _runtime_states(
            env, [session for session, _ in observed_owners.values()]
        )
        live_sessions = {
            identity for identity, state in states.items() if state != "unknown"
        }
    with as_participant(env, human=human, write=True) as (connection, sender, parents):
        if observed_owners is not None and _active_owners(parents) != observed_owners:
            raise BoardError(
                "assignment registry changed during recipient lookup; retry"
            )
        original = (
            post_row(connection, original_id) if original_id is not None else None
        )
        if original is not None:
            require_participant(connection, original, sender.id)
            subject = "Re: " + original["subject"]
            public(subject, parents, env)
            subject = truncate(subject, MAX_SUBJECT_LENGTH)
        if original_id is not None and (human or question_action == "resolve"):
            question = human_question(connection, original_id)
            if question_action == "resolve" and (
                question is None or question.assignment_id != sender.id
            ):
                raise BoardError(
                    "only the asking lead may record a conversation answer"
                )
            if question is not None and question.answer_id is not None:
                raise QuestionAlreadyAnswered("the human question is already answered")
        if body or question_details is None:
            text(body, parents, env)
        text(subject, parents, env, subject=True)
        recipients, broadcast = _destinations(
            connection, parents, sender, destinations, original, live_sessions
        )
        is_human_question = kind == "question" and HUMAN in recipients
        fields = None
        if is_human_question:
            if question_details is None:
                raise BoardError(
                    "human questions require --operation, --options and --while-waiting"
                )
            fields = (
                question_details.operation,
                question_details.options,
                question_details.while_waiting,
            )
            for value in fields:
                text(value, parents, env)
            if len(body) + sum(map(len, fields)) > MAX_BODY_LENGTH:
                raise BoardError("combined question text is too long")
        elif question_details is not None:
            raise BoardError("question details require a question addressed to human")
        target = None
        if question_parent is not None:
            if (
                kind != "question"
                or type(question_parent) is not int
                or question_parent < 1
            ):
                raise BoardError(
                    "question subject requires a positive issue number for a question"
                )
            target = _question_reference(connection, sender, parents, question_parent)
        sessions = session_schema(connection)
        post_id, stamp = _identity(
            connection, now if now is not None else datetime.now(UTC)
        )
        connection.execute(
            "INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                post_id,
                stamp,
                sender.id,
                sender.name,
                None if sessions else sender.repo,
                None if sessions else sender.parent,
                kind,
                int(broadcast),
                subject,
                body,
                original_id,
                original["thread_id"] if original else post_id,
            ),
        )
        if fields is not None:
            connection.execute(
                "INSERT INTO question_details(post_id,operation,options,while_waiting) VALUES(?,?,?,?)",
                (post_id, *fields),
            )
        if sessions and target is not None:
            connection.execute(
                "INSERT INTO question_subjects(post_id,repo,parent) VALUES(?,?,?)",
                (post_id, *target),
            )
        for recipient in recipients:
            state = _recipient(connection, recipient, parents)
            recipient_key = "human" if recipient.id is None else str(recipient.id)
            key = hashlib.sha256(
                f"board:{post_id}:{recipient_key}".encode()
            ).hexdigest()
            connection.execute(
                "INSERT INTO recipients(post_id,assignment_id,name,repo,parent) VALUES(?,?,?,?,?)",
                (
                    post_id,
                    recipient.id,
                    recipient.name,
                    None if sessions else recipient.repo,
                    None if sessions else recipient.parent,
                ),
            )
            connection.execute(
                "INSERT INTO deliveries(post_id,assignment_id,idempotency_key,state,reason,retryable) VALUES(?,?,?,?,?,?)",
                (
                    post_id,
                    recipient.id,
                    key,
                    state,
                    "recipient_unavailable" if state == "held" else None,
                    int(state == "held"),
                ),
            )
        if original is not None:
            respondent = HUMAN.id if question_action == "resolve" else sender.id
            _mark_read(connection, original["id"], respondent, stamp)
            connection.execute(
                """UPDATE recipients SET response_state='answered', responded_at=?
                   WHERE post_id=? AND assignment_id IS ? AND response_state IS NULL""",
                (stamp, original_id, respondent),
            )
        public(post_view(connection, post_id), parents, env)
    # Commit the post and all recipient rows before attempting any bells.
    dispatch(env, notifiers if notifiers is not None else {}, post_id=post_id)
    from .display import posted

    return posted(env, _created(env, post_id, project_post))


def post(
    env: Mapping[str, str],
    *,
    to: Sequence[str] = (),
    kind: str,
    subject: str,
    body: str,
    notifiers: Notifiers | None = None,
    now: datetime | None = None,
    human: bool = False,
    question_details: Details | None = None,
    question_parent: int | None = None,
    project_post: PostProjection = post_view,
) -> dict[str, Any]:
    if kind not in {"info", "question", "request"}:
        raise BoardError("invalid board post kind")
    return _create(
        env,
        to=to,
        kind=kind,
        subject=subject,
        body=body,
        original_id=None,
        notifiers=notifiers,
        now=now,
        human=human,
        question_details=question_details,
        question_parent=question_parent,
        project_post=project_post,
    )


def reply(
    env: Mapping[str, str],
    *,
    post_id: str,
    body: str,
    to: Sequence[str] = (),
    notifiers: Notifiers | None = None,
    now: datetime | None = None,
    human: bool = False,
    project_post: PostProjection = post_view,
) -> dict[str, Any]:
    return _create(
        env,
        to=to,
        kind="reply",
        subject="",
        body=body,
        original_id=post_id,
        notifiers=notifiers,
        now=now,
        human=human,
        project_post=project_post,
    )


def ask_human(
    env: Mapping[str, str],
    *,
    subject: str,
    operation: str,
    options: str,
    while_waiting: str,
    question_parent: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    return _create(
        env,
        to=(),
        kind="question",
        subject=subject,
        body="",
        original_id=None,
        notifiers=None,
        now=now,
        human=False,
        question_action="ask",
        question_details=Details(operation, options, while_waiting),
        question_parent=question_parent,
    )


def resolve_human(
    env: Mapping[str, str], *, post_id: str, source: str, answer: str
) -> dict[str, Any]:
    if not source.strip() or "\n" in source or "\t" in source or not answer.strip():
        raise BoardError(
            "conversation answer requires a one-line source and answer text"
        )
    return _create(
        env,
        to=(),
        kind="reply",
        subject="",
        body=f"会話で得た人間の回答\n出典 {source}\n\n{answer}",
        original_id=post_id,
        notifiers=None,
        now=None,
        human=False,
        question_action="resolve",
    )


def read(
    env: Mapping[str, str],
    post_id: str,
    *,
    human: bool = False,
    project_post: PostProjection = post_view,
) -> dict[str, Any]:
    with as_participant(env, human=human, write=True) as (connection, caller, parents):
        row = post_row(connection, post_id)
        require_participant(connection, row, caller.id)
        _mark_read(connection, post_id, caller.id, timestamp(datetime.now(UTC)))
        result = {"post": project_post(connection, post_id)}
        public(result, parents, env)
    if human:
        return result
    from .display import read_by_caller

    return read_by_caller(env, result)


def ack(env: Mapping[str, str], *, post_id: str, state: str) -> dict[str, Any]:
    if state not in {"accepted", "declined", "done"}:
        raise BoardError("invalid board acknowledgement state")
    with as_parent(env, write=True) as (connection, caller, parents):
        post_row(connection, post_id)
        row = connection.execute(
            "SELECT response_state FROM recipients WHERE post_id=? AND assignment_id=?",
            (post_id, caller.id),
        ).fetchone()
        if row is None:
            raise BoardError("only a post recipient may acknowledge it")
        previous = row[0]
        if previous != state:
            if previous in {"declined", "done"} or (
                previous == "accepted" and state != "done"
            ):
                raise BoardError("board acknowledgement is already final")
            stamp = timestamp(datetime.now(UTC))
            _mark_read(connection, post_id, caller.id, stamp)
            connection.execute(
                "UPDATE recipients SET response_state=?, responded_at=? WHERE post_id=? AND assignment_id=?",
                (state, stamp, post_id, caller.id),
            )
        result = {"post": post_view(connection, post_id)}
        public(result, parents, env)
    from .display import read_by_caller

    return read_by_caller(env, result)


def inbox(env: Mapping[str, str], *, unread: bool = False) -> dict[str, Any]:
    with as_parent(env) as (connection, caller, parents):
        ids = connection.execute(
            "SELECT post_id FROM recipients WHERE assignment_id=?"
            + (" AND read_at IS NULL" if unread else "")
            + " ORDER BY post_id",
            (caller.id,),
        ).fetchall()
        result = {
            "posts": [post_view(connection, post_id, body=False) for (post_id,) in ids]
        }
        public(result, parents, env)
        return result


def status(env: Mapping[str, str]) -> dict[str, Any]:
    with as_parent(env) as (connection, caller, parents):
        ids = connection.execute(
            "SELECT id FROM posts WHERE sender_assignment_id=? ORDER BY id",
            (caller.id,),
        ).fetchall()
        result = {
            "posts": [post_view(connection, post_id, body=False) for (post_id,) in ids]
        }
        public(result, parents, env)
        return result


def thread(env: Mapping[str, str], post_id: str) -> dict[str, Any]:
    with as_parent(env, write=True) as (connection, caller, parents):
        root = post_row(connection, post_id)["thread_id"]
        require_thread_participant(connection, root, caller.id)
        ids = connection.execute(
            "SELECT id FROM posts WHERE thread_id=? ORDER BY id", (root,)
        ).fetchall()
        stamp = timestamp(datetime.now(UTC))
        for (item,) in ids:
            _mark_read(connection, item, caller.id, stamp)
        result = {
            "thread_id": root,
            "posts": [post_view(connection, item) for (item,) in ids],
        }
        public(result, parents, env)
    from .display import read_by_caller

    return read_by_caller(env, result)
