"""Read-only board projections and process-local cursors, without web imports."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from threading import Lock
from typing import Any

from parent.session_records import assignments_for
from worker_status.safety import Guard

from . import activity
from .access import registry
from .errors import BoardError
from .membership import identifier_for, session_name
from .records import post_view
from .retirement import departed_assignments
from .runtime import session_summary
from .safety import public
from .service import agents, roster_entry
from .storage import Store, directory, session_schema

POST_ID = re.compile(r"[0-9a-f]{32}")
CURSOR = re.compile(r"([0-9a-f]{16})\.([0-9a-f]{16})\.([0-9]{1,20})")


class InvalidQuery(ValueError):
    """A query does not match the public API contract."""


class MissingPost(LookupError):
    """A well-formed post ID has no saved post."""


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def matches(post: dict[str, Any], name: str, direction: str) -> bool:
    if not name:
        return True
    sent = post["sender"]["name"].casefold() == name
    received = any(row["name"].casefold() == name for row in post["recipients"])
    return (sent and direction != "received") or (received and direction != "sent")


def _retired_assignments(connection: sqlite3.Connection) -> set[int]:
    return {
        assignment_id
        for (assignment_id,) in connection.execute(
            "SELECT id FROM name_assignments WHERE retired_at IS NOT NULL"
        )
    }


def _waiting_attention(
    kind: str,
    recipient: dict[str, Any],
    recipient_history: str | None,
    sender_retired: bool,
) -> str | None:
    if kind not in {"question", "request"}:
        return None
    if recipient["response_state"] is not None:
        return "responded"
    if recipient["assignment_id"] is None and sender_retired:
        return "sender_retired"
    return recipient_history or "open"


def _delivery_attention(
    recipient: dict[str, Any], recipient_history: str | None
) -> str | None:
    if recipient["delivery_state"] not in {"held", "delivery_failed"}:
        return None
    if recipient["read_at"] is not None:
        return "read_or_answered"
    return recipient_history or "open"


def _summarize_attention(states: list[str | None]) -> str | None:
    if "open" in states:
        return "open"
    return "history" if any(states) else None


def web_post_view(
    connection: sqlite3.Connection,
    post_id: str,
    *,
    retired_assignments: set[int] | None = None,
    live_assignments: set[int] | None = None,
) -> dict[str, Any]:
    """Project the saved delivery record and current attention separately."""
    if retired_assignments is None:
        retired_assignments = _retired_assignments(connection)
    post: dict[str, Any] = post_view(connection, post_id)
    attempts = dict(
        connection.execute(
            "SELECT assignment_id, attempted_at FROM deliveries WHERE post_id=?",
            (post_id,),
        )
    )
    sender_retired = post["sender"]["assignment_id"] in retired_assignments
    for recipient in post["recipients"]:
        assignment_id = recipient["assignment_id"]
        recipient_history = None
        if assignment_id in retired_assignments:
            recipient_history = "recipient_retired"
        elif (
            assignment_id is not None
            and live_assignments is not None
            and assignment_id not in live_assignments
        ):
            recipient_history = "recipient_inactive"
        recipient["attempted_at"] = attempts[assignment_id]
        recipient["attention"] = {
            "waiting": _waiting_attention(
                post["kind"], recipient, recipient_history, sender_retired
            ),
            "issues": _delivery_attention(recipient, recipient_history),
        }
    post["attention"] = {
        view: _summarize_attention(
            [recipient["attention"][view] for recipient in post["recipients"]]
        )
        for view in ("waiting", "issues")
    }
    return post


class BoardReader:
    """Cache external roster sources until an explicit refresh is requested.

    Cursors track appended posts, recipient/delivery updates, reactions and attention.
    Each post keeps its latest revision, so clients need no retained event log.
    A process restart or changed name/direction requires a full reset.
    """

    def __init__(self, env: Mapping[str, str]) -> None:
        self.env = dict(env)
        self.store = Store(directory(env))
        self.roster: list[dict[str, Any]] = []
        self.roster_observed_at: str | None = None
        try:
            self._refresh_roster()
        except BoardError:
            # Start without a roster when its sources are unavailable. Reads
            # still require valid board data and an ownership index.
            with self.store.read():
                self.parents = registry(self.env)
        self.epoch = secrets.token_hex(8)
        self.revision = 0
        self.versions: dict[str, int] = {}
        self.hashes: dict[str, str] = {}
        self.roster_hash = ""
        self.roster_revision = 0
        self.lock = Lock()

    def _load_roster(self) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        parents = registry(self.env)
        roster = agents(self.env)["agents"]
        if registry(self.env) != parents:
            raise BoardError("parent registry changed during roster lookup; retry")
        # Publish the replacement only after all source reads and validation
        # succeed. A failed refresh leaves the last successful observation intact.
        public(roster, parents, self.env)
        return parents, roster, datetime.now(UTC).isoformat()

    def _refresh_roster(self) -> None:
        self.roster_verified = False
        self.parents, self.roster, self.roster_observed_at = self._load_roster()
        self.roster_verified = True

    def _snapshot(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        with self.store.read() as connection:
            sessions = session_schema(connection)
            parents = registry(self.env) if sessions else self.parents
            retired_assignments = _retired_assignments(connection)
            if sessions:
                retired_assignments.update(departed_assignments(connection, parents))
            roster = []
            for row in self.roster:
                # Cache presence for the observed session. Name and counts are
                # refreshed by that same session on each local DB snapshot.
                parent = row["parents"][0]
                identity = self.parents[f"{parent['repo']}#{parent['parent']}"][
                    "session"
                ]
                if sessions and not assignments_for(parents, identity):
                    continue
                roster.append(
                    roster_entry(connection, parents, identity, self.env, row["state"])
                )
            live_assignments = None
            if self.roster_verified:
                live_names = {row["name"] for row in roster}
                # Roster names are current. Saved posts still address the
                # same assignment ID after a rename.
                live_assignments = {
                    assignment_id
                    for assignment_id, name in connection.execute(
                        "SELECT id, name FROM name_assignments WHERE retired_at IS NULL"
                    )
                    if name in live_names
                }
            posts = [
                web_post_view(
                    connection,
                    post_id,
                    retired_assignments=retired_assignments,
                    live_assignments=live_assignments,
                )
                for (post_id,) in connection.execute(
                    "SELECT id FROM posts ORDER BY id DESC"
                )
            ]
            state = activity.summary(connection, None)
            human = {
                "name": "human",
                "assignment_id": None,
                "repo": None,
                "parent": None,
                "unread_count": state.unread_count,
                "awaiting_response_count": state.awaiting_response_count,
                "last_activity": state.last_post_at,
            }
        # Revalidate saved public text, including legacy/direct-SQL data. Never
        # serialize private source records or exception messages to the browser.
        result = {"posts": posts, "agents": roster, "human": human}
        public(result, self.parents, self.env)
        if parents != self.parents:
            public(result, parents, self.env)
        return posts, roster, human

    def changes(
        self,
        *,
        cursor: str | None = None,
        name: str = "",
        direction: str = "both",
        refresh_roster: bool = False,
    ) -> dict[str, Any]:
        if direction not in {"both", "sent", "received"}:
            raise InvalidQuery
        if name and not re.fullmatch(r"[A-Za-z]+", name):
            raise InvalidQuery
        parsed = CURSOR.fullmatch(cursor) if cursor is not None else None
        if cursor is not None and parsed is None:
            raise InvalidQuery
        name = name.casefold()
        scope = fingerprint([name, direction])[:16]
        with self.lock:
            if refresh_roster:
                self._refresh_roster()
            posts, roster, human = self._snapshot()
            # Include the complete projection, including reaction actors and
            # timestamps, so additions/removals also refresh open threads.
            hashes = {post["id"]: fingerprint(post) for post in posts}
            roster_hash = fingerprint(
                [roster, human, self.roster_observed_at, self.roster_verified]
            )
            changed = [
                post_id
                for post_id, value in hashes.items()
                if self.hashes.get(post_id) != value
            ]
            if changed or roster_hash != self.roster_hash:
                self.revision += 1
                self.versions.update(dict.fromkeys(changed, self.revision))
                if roster_hash != self.roster_hash:
                    self.roster_revision = self.revision
                self.hashes, self.roster_hash = hashes, roster_hash
            reset = parsed is None or parsed[1] != self.epoch or parsed[2] != scope
            after = 0 if reset or parsed is None else int(parsed[3])
            if after > self.revision:
                reset, after = True, 0
            result = {
                "cursor": f"{self.epoch}.{scope}.{self.revision}",
                "reset": reset,
                "posts": [
                    post
                    for post in posts
                    if (reset or self.versions[post["id"]] > after)
                    and matches(post, name, direction)
                ],
                "agents": (
                    roster
                    if self.roster_observed_at is not None
                    and (reset or self.roster_revision > after)
                    else None
                ),
                "human": human,
                "changed_threads": sorted(
                    {
                        post["thread_id"]
                        for post in posts
                        if reset or self.versions[post["id"]] > after
                    }
                ),
                "roster_observed_at": self.roster_observed_at,
                "roster_verified": self.roster_verified,
            }
        return result

    def thread(self, post_id: str) -> dict[str, Any]:
        if POST_ID.fullmatch(post_id) is None:
            raise InvalidQuery
        with self.lock:
            posts, _, _ = self._snapshot()
        selected = next((post for post in posts if post["id"] == post_id), None)
        if selected is None:
            raise MissingPost
        return {
            "thread_id": selected["thread_id"],
            "posts": [
                post
                for post in reversed(posts)
                if post["thread_id"] == selected["thread_id"]
            ],
        }

    def execution_names(
        self, observation: dict[str, Any], herdr: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Join board names and read transcript tails using private session references."""
        parents = registry(self.env)
        private = herdr["private"] if herdr else {}
        session_ids = herdr["session_ids"] if herdr else {}
        secrets = {**parents, **private}
        guard = Guard(secrets, self.env)
        summaries = []
        with self.store.read() as connection:
            for parent in observation["parents"]:
                repo, number = parent["repo"].casefold(), parent["parent"]
                row = parents.get(f"{repo}#{number}")
                engine, session_id, identifier = None, None, None
                assignment = None
                if (
                    row is not None
                    and row["generation"] == parent["generation"]
                    and row["status"] == parent["assignment"]
                ):
                    engine, _, session_id = row["session"].partition(":")
                    assignment = session_name(connection, parents, row["session"])
                    identifier = identifier_for(connection, repo, number, assignment)
                parent["roster"] = {
                    "name": assignment.name if assignment else None,
                    "identifier": identifier,
                    "source": "board_names / parent_registry",
                }
                parent["engine"] = engine
                summaries.append((parent, session_id))
        for parent, session_id in summaries:
            parent["summary"] = session_summary(
                parent["engine"],
                session_id
                if parent["herdr"]["status"] in {"matched", "not_requested"}
                else None,
                guard,
                self.env,
            )
        for session in observation["sessions"]:
            session["summary"] = session_summary(
                session["engine"], session_ids.get(session["key"]), guard, self.env
            )
        public(observation, secrets, self.env)
        return observation
