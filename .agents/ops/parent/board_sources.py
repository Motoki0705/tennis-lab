"""Verify board references when writing a parent agreement or notification."""

from __future__ import annotations

import os
import re
import sqlite3
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from board.storage import Store

    from .history import History
    from .session import ParentSession

BOARD_REF = re.compile(r"board:([0-9a-f]{32})")
BOARD_SOURCE_LINE = re.compile(r"^\s*(?:出典[\s:：]+)?board:", re.MULTILINE)


def board_question_ref(value: str) -> bool:
    return BOARD_REF.fullmatch(value) is not None


def _store(session: ParentSession) -> Store:
    from board.parent_bells import shared_registry
    from board.storage import Store, directory

    if not shared_registry(os.environ, session.store):
        raise ValueError("board references require the shared parent registry")
    return Store(directory(os.environ))


def _human_post(
    connection: sqlite3.Connection,
    target: tuple[str, int],
    assignment_id: int,
    source: str,
    quote: str,
) -> str | None:
    from board.records import human_question, post_row, question_subject

    post = post_row(connection, source.removeprefix("board:"))
    if post["sender_assignment_id"] is not None or post["sender_name"] != "human":
        raise ValueError("board confirmation requires a post sent by human")
    if post["body"] != quote:
        raise ValueError("board confirmation quote differs from the saved post")
    if (
        connection.execute(
            "SELECT 1 FROM recipients WHERE post_id=? AND assignment_id=?",
            (post["id"], assignment_id),
        ).fetchone()
        is None
    ):
        raise ValueError("board confirmation was not addressed to this parent")
    if post["in_reply_to"] is None:
        return None
    root: str = post["thread_id"]
    root_post = post_row(connection, root)
    if root_post["kind"] != "question":
        return None
    if question_subject(connection, root_post) not in (None, target):
        raise ValueError("board confirmation does not answer this parent's question")
    question = human_question(connection, root)
    if question is None:
        return None
    if question.assignment_id != assignment_id or question.answer_id != post["id"]:
        raise ValueError("board confirmation does not answer this parent's question")
    return root


def _assignment_id(session: ParentSession, connection: sqlite3.Connection) -> int:
    from board.membership import require_name

    owner = session.owner()
    return require_name(
        connection, session.store.ownership_index(), owner["session"]
    ).id


def pending_answers(
    session: ParentSession, history: History
) -> tuple[list[dict[str, str]], str]:
    """Read saved human replies not yet cited by this parent's records."""
    from board.errors import BoardError
    from board.parent_bells import shared_registry
    from board.records import human_question, post_row

    if not shared_registry(os.environ, session.store):
        return [], "not_shared"
    handled = set()
    for record in history.records:
        if not record.publisher_verified:
            continue
        payload = record.payload
        if payload.get("event") == "notification_record":
            handled.update(payload["notification"]["resolves"])
        if payload.get("event") in {"agreed", "proposal_agreed"}:
            confirmation = payload.get("agreement", {}).get("human_confirmation", "")
            _, _, source = confirmation.rpartition("\n出典 ")
            if board_question_ref(source):
                handled.add(source)
    target = (session.gh.repo.casefold(), session.parent)
    pending = []
    try:
        with _store(session).read() as connection:
            assignment = _assignment_id(session, connection)
            questions = connection.execute(
                """SELECT q.id FROM posts q JOIN recipients r ON r.post_id=q.id
                   WHERE q.sender_assignment_id=? AND q.kind='question'
                     AND r.assignment_id IS NULL AND r.response_state='answered'
                   ORDER BY r.responded_at, q.id""",
                (assignment,),
            )
            for (question_id,) in questions:
                question_ref = f"board:{question_id}"
                if question_ref in handled:
                    continue
                question = human_question(connection, question_id)
                if question is None or question.subject != target or question.answer_id is None:
                    continue
                source = f"board:{question.answer_id}"
                if source in handled:
                    continue
                post = post_row(connection, question.answer_id)
                if post["sender_assignment_id"] is None and post["sender_name"] == "human":
                    pending.append({"question": question_ref, "source": source, "quote": post["body"]})
    except BoardError:
        return [], "unavailable"
    return pending, "available"


def verify_confirmation(session: ParentSession, confirmation: str) -> bool:
    """Return whether the original string contains a verified board citation."""
    quote, _, source = confirmation.rpartition("\n出典 ")
    if not board_question_ref(source) or not quote:
        if BOARD_SOURCE_LINE.search(confirmation) or BOARD_REF.search(confirmation):
            raise ValueError(
                "board confirmation requires the original quote and a final '出典 board:POST_ID' line"
            )
        return False
    with _store(session).read() as connection:
        _human_post(
            connection,
            (session.gh.repo.casefold(), session.parent),
            _assignment_id(session, connection),
            source,
            quote,
        )
    return True


def verify_notification(session: ParentSession, spec: dict[str, Any]) -> None:
    questions = {
        ref.removeprefix("board:")
        for ref in spec["resolves"]
        if board_question_ref(ref)
    }
    answers = []
    for answer in spec["details"].get("answers", []):
        source = answer["source"]
        if board_question_ref(source):
            answers.append(answer)
        elif source.strip().startswith("board:") or BOARD_REF.search(source):
            raise ValueError("board answer source must use board:POST_ID")
    if not questions and not answers:
        return
    from board.records import human_question, post_row

    target = (session.gh.repo.casefold(), session.parent)
    with _store(session).read() as connection:
        assignment_id = _assignment_id(session, connection)
        answered_by_human = set()
        for post_id in questions:
            question = human_question(connection, post_id)
            if (
                question is None
                or question.assignment_id != assignment_id
                or question.subject not in (None, target)
                or question.answer_id is None
            ):
                raise ValueError(
                    "resolves requires an answered board question from this parent"
                )
            answer_post = post_row(connection, question.answer_id)
            if answer_post["sender_assignment_id"] is None:
                answered_by_human.add(post_id)
        cited = {
            root
            for answer in answers
            if (
                root := _human_post(
                    connection, target, assignment_id, answer["source"], answer["quote"]
                )
            )
            is not None
        }
        if questions and cited - questions:
            raise ValueError(
                "board confirmation does not match a target question in resolves"
            )
        if spec["kind"] == "agreement" and answered_by_human - cited:
            raise ValueError(
                "resolves requires the saved human answer and quote for each board question"
            )
