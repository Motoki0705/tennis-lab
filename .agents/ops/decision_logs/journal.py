"""Append-only parent histories, with independent preparation/publication entries.

The JSON file is atomically replaced under flock; its entry list only grows.
Storage primitives, JSON duplicate-key rejection and public errors are shared
with worker_logs. No HTTP, Git, runner or parent-registry lock is involved.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from worker_logs.journal import (
    PUBLIC_ERRORS,
    PublicationError,
    atomic,
    decode,
    locked,
    require,
)
from worker_logs.ownership import require_owner
from worker_logs.safety import Guard
from worker_logs.schema import digest, fields, integer, json_bytes, sha

from .graph import references, states, validate_graph
from .projection import render, validate_public
from .schema import evidence_list, new_id, public_id, scope, timestamp, validate_record

PRIVATE_FIELDS = {"sessions", "runs", "identifiers", "roots", "checkout_commit"}


def private_context(value: Any) -> None:
    fields(
        value,
        PRIVATE_FIELDS
        | (
            {"publication_actor"}
            if isinstance(value, dict) and "publication_actor" in value
            else set()
        ),
    )
    for key in ("sessions", "runs", "identifiers", "roots"):
        require(isinstance(value[key], list), "journal_source")
        require(
            all(isinstance(v, str) and v.strip() for v in value[key]), "journal_source"
        )
        require(len(value[key]) == len(set(value[key])), "journal_source")
    require(
        value["checkout_commit"] is None or digest(value["checkout_commit"], 40),
        "journal_source",
    )
    if "publication_actor" in value:
        actor = value["publication_actor"]
        fields(actor, {"parent", "session", "generation"})
        require(
            integer(actor["parent"])
            and integer(actor["generation"])
            and actor["session"] in value["sessions"],
            "journal_source",
        )


def transform_guard(value: Any, repo: str) -> Guard:
    """Validate the private conditions frozen when a projection was prepared."""
    fields(value, {"version", "private", "roots", "repo", "commit"})
    require(type(value["version"]) is int and value["version"] == 1, "journal_version")
    require(value["repo"] == repo, "journal_identity_changed")
    private_context(
        {
            "sessions": [],
            "runs": [],
            "identifiers": value["private"],
            "roots": value["roots"],
            "checkout_commit": value["commit"],
        }
    )
    return Guard(value["private"], value["roots"], repo=repo, commit=value["commit"])


def preparation_sha(entry: dict[str, Any]) -> str:
    """Integrity of the fixed envelope and conditions, without re-rendering."""
    return cast(
        str,
        sha(
            json_bytes(
                {
                    key: value
                    for key, value in entry.items()
                    if key not in {"sequence", "snapshot_sha256"}
                }
            )
        ),
    )


class Journal:
    """Use the existing parent store.directory as state_dir (including tests).

    capture accepts an otherwise complete record without an ID and allocates
    uuid4 inside the lock. Retrying the same private key returns that same ID.
    A caller may instead supply a previously allocated new_id().
    """

    def __init__(self, state_dir: Path, repo: str, parent: int) -> None:
        # Validate namespace without depending on a live parent session.
        scope(
            {
                "repo": repo,
                "parent": parent,
                "issue": None,
                "activity_key": new_id(),
                "delegation": None,
                "review_key": None,
            }
        )
        self.repo, self.parent = repo, parent
        self.path = (
            Path(state_dir)
            / "decision-logs"
            / sha(repo.casefold().encode())
            / f"parent-{parent}"
            / "journal.json"
        )
        self._validated_bytes: bytes | None = None

    def _safe_path(self) -> None:
        require(
            not any(p.is_symlink() for p in (self.path, *self.path.parents)),
            "private_storage_symlink",
        )

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self._safe_path()
        try:
            with locked(self.path):
                yield
        except OSError:
            raise PublicationError("journal_unavailable") from None

    def _empty(self) -> dict[str, Any]:
        return {"version": 1, "repo": self.repo, "parent": self.parent, "entries": []}

    @staticmethod
    def _captures(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {e["record"]["id"]: e for e in row["entries"] if e["event"] == "capture"}

    @staticmethod
    def _preparations(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {e["record_id"]: e for e in row["entries"] if e["event"] == "prepare"}

    @staticmethod
    def _private_values(row: dict[str, Any]) -> set[str]:
        return {
            v
            for e in row["entries"]
            if e["event"] == "capture"
            for k in ("sessions", "runs", "identifiers")
            for v in e["private"][k]
        }

    def _guard(self, private: set[str], context: dict[str, Any] | None = None) -> Guard:
        return Guard(
            private,
            (context or {}).get("roots", []),
            repo=self.repo,
            commit=(context or {}).get("checkout_commit"),
        )

    def _validate(self, row: Any) -> dict[str, Any]:
        fields(row, {"version", "repo", "parent", "entries"})
        require(type(row["version"]) is int and row["version"] == 1, "journal_version")
        require(
            row["repo"] == self.repo
            and type(row["parent"]) is int
            and row["parent"] == self.parent,
            "journal_identity_changed",
        )
        require(isinstance(row["entries"], list), "journal_invalid")
        keys: set[str] = set()
        captured: dict[str, dict[str, Any]] = {}
        contexts: dict[str, dict[str, Any]] = {}
        known_private: set[str] = set()
        prepared: dict[str, dict[str, Any]] = {}
        published: set[str] = set()
        # Collect no values from an entry until that entry has passed validation.
        for sequence, entry in enumerate(row["entries"], 1):
            require(isinstance(entry, dict), "journal_invalid")
            event = entry.get("event")
            common = {"sequence", "event", "key"}
            if event == "capture":
                fields(entry, common | {"record", "private"})
            elif event == "prepare":
                fields(
                    entry,
                    common
                    | {
                        "record_id",
                        "status",
                        "payload",
                        "error",
                        "at",
                        "transform",
                        "snapshot_sha256",
                    },
                )
            elif event == "publication":
                fields(
                    entry,
                    common
                    | {"record_id", "status", "evidence", "error", "at"}
                    | (
                        {"publication_actor"} if "publication_actor" in entry else set()
                    ),
                )
            else:
                require(False, "journal_invalid")
            require(
                type(entry["sequence"]) is int and entry["sequence"] == sequence,
                "journal_invalid",
            )
            key = entry["key"]
            require(
                isinstance(key, str) and bool(key.strip()) and key not in keys,
                "journal_key",
            )
            keys.add(key)
            if event == "capture":
                record = validate_record(entry["record"])
                require(
                    record["scope"]["repo"] == self.repo
                    and record["scope"]["parent"] == self.parent,
                    "journal_identity_changed",
                )
                private_context(entry["private"])
                require(record["id"] not in captured, "record_already_exists")
                require(
                    all(ref in captured for ref in references(record)),
                    "invalid_log_reference",
                )
                captured[record["id"]] = record
                contexts[record["id"]] = entry["private"]
                known_private.update(
                    v
                    for name in ("sessions", "runs", "identifiers")
                    for v in entry["private"][name]
                )
                continue
            record_id = entry["record_id"]
            require(
                isinstance(record_id, str) and record_id in captured,
                "invalid_log_reference",
            )
            timestamp(entry["at"])
            status, error = entry["status"], entry["error"]
            require(
                error is None or isinstance(error, str) and error in PUBLIC_ERRORS,
                "invalid_error_code",
            )
            if event == "prepare":
                checker = transform_guard(entry["transform"], self.repo)
                context = contexts[record_id]
                require(
                    set(entry["transform"]["private"]) == known_private
                    and set(entry["transform"]["roots"])
                    == {p.rstrip("/") for p in context["roots"] if p}
                    and entry["transform"]["commit"] == context["checkout_commit"],
                    "journal_source",
                )
                require(
                    digest(entry["snapshot_sha256"])
                    and entry["snapshot_sha256"] == preparation_sha(entry),
                    "prepared_content_changed",
                )
                require(
                    record_id not in prepared
                    or prepared[record_id]["status"] == "blocked",
                    "prepared_content_changed",
                )
                require(status in ("ready", "blocked"), "journal_state")
                if status == "ready":
                    payload = validate_public(entry["payload"], checker)
                    require(
                        error is None and payload["record"]["id"] == record_id,
                        "journal_source",
                    )
                    # A projection may change prose, not record identity or causality.
                    for field in ("schema_version", "kind", "scope", "time"):
                        require(
                            payload["record"][field] == captured[record_id][field],
                            "prepared_content_changed",
                        )
                    require(
                        references(payload["record"])
                        == references(captured[record_id]),
                        "prepared_content_changed",
                    )
                    require(
                        all(
                            ref in prepared and prepared[ref]["status"] == "ready"
                            for ref in references(payload["record"])
                        ),
                        "invalid_log_reference",
                    )
                else:
                    require(
                        entry["payload"] is None and error is not None, "journal_state"
                    )
                prepared[record_id] = entry
            else:
                if "publication_actor" in entry:
                    actor = entry["publication_actor"]
                    fields(actor, {"parent", "request_id"})
                    public_id(actor["request_id"])
                    request = captured.get(actor["request_id"], {})
                    require(
                        integer(actor["parent"])
                        and request.get("kind") == "action"
                        and request["data"]["operation"] == "publish"
                        and contexts[actor["request_id"]]
                        .get("publication_actor", {})
                        .get("parent")
                        == actor["parent"],
                        "journal_source",
                    )
                require(
                    record_id in prepared and prepared[record_id]["status"] == "ready",
                    "final_not_ready",
                )
                require(status in ("pending", "published", "blocked"), "journal_state")
                require(record_id not in published, "publication_identity_changed")
                evidence_list(entry["evidence"])
                Guard().check(entry["evidence"])
                require((status == "blocked") == (error is not None), "journal_state")
                if status == "published":
                    require(
                        any(e["kind"] == "public" for e in entry["evidence"]),
                        "record_source",
                    )
                    published.add(record_id)
        validate_graph(list(captured.values()))
        return dict(row)

    def read(self) -> dict[str, Any]:
        """Read-only; absence is empty, corruption is an error, never a reset."""
        self._safe_path()
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return self._empty()
        except OSError:
            raise PublicationError("journal_unavailable") from None
        try:
            row = decode(raw)
            # Callers may edit the decoded row. Reuse validation only for the
            # exact bytes read from disk, and always return a fresh object.
            if raw == self._validated_bytes:
                return row
            checked = self._validate(row)
            self._validated_bytes = raw
            return checked
        except (PublicationError, TypeError, KeyError, ValueError, OverflowError):
            raise PublicationError("journal_invalid") from None

    @staticmethod
    def _key(row: dict[str, Any], key: str) -> dict[str, Any] | None:
        require(isinstance(key, str) and bool(key.strip()), "journal_key")
        return next((e for e in row["entries"] if e["key"] == key), None)

    @staticmethod
    def _stage(row: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
        entry = {"sequence": len(row["entries"]) + 1, **entry}
        row["entries"].append(entry)
        return entry

    def _commit(
        self,
        row: dict[str, Any],
        *,
        owner_check: Callable[[], bool] | None = None,
    ) -> None:
        self._validate(row)
        require_owner(owner_check)
        atomic(self.path, row)

    def capture(
        self, key: str, record: dict[str, Any], *, private: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        context = (
            copy.deepcopy(private)
            if private is not None
            else {
                "sessions": [],
                "runs": [],
                "identifiers": [],
                "roots": [],
                "checkout_commit": None,
            }
        )
        private_context(context)
        require(isinstance(record, dict), "record_schema")
        candidate = copy.deepcopy(record)
        with self._locked():
            row = self.read()
            previous = self._key(row, key)
            if previous is not None:
                require(previous["event"] == "capture", "record_already_exists")
                candidate.setdefault("id", previous["record"]["id"])
                candidate = validate_record(candidate)
                require(
                    candidate == previous["record"] and context == previous["private"],
                    "source_changed",
                )
                return copy.deepcopy(previous["record"])
            candidate.setdefault("id", new_id())
            candidate = validate_record(candidate)
            same_id = self._captures(row).get(candidate["id"])
            if same_id is not None:
                require(
                    same_id["record"] == candidate and same_id["private"] == context,
                    "record_already_exists",
                )
                # Exact record replay is idempotent even with a new delivery key.
                return copy.deepcopy(candidate)
            self._stage(
                row,
                {
                    "event": "capture",
                    "key": key,
                    "record": candidate,
                    "private": context,
                },
            )
            self._commit(row)
            return copy.deepcopy(candidate)

    def prepare(
        self,
        record_id: str,
        *,
        key: str,
        at: str,
        retry: bool = False,
        owner_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Prepare one captured record, keeping idempotency by key."""
        public_id(record_id)
        return self.prepare_many(
            {record_id: key}, at=at, retry=retry, owner_check=owner_check
        )[record_id]

    def prepare_many(
        self,
        requests: dict[str, str],
        *,
        at: str,
        retry: bool = False,
        owner_check: Callable[[], bool] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Prepare a fixed mapping of record IDs to keys in dependency order.

        Freeze the projections and blocked reasons together. A blocked
        dependency blocks its dependents until explicitly retried.
        """
        timestamp(at)
        require(type(retry) is bool, "record_schema")
        if not requests:
            return {}
        with self._locked():
            row = self.read()
            count = len(row["entries"])
            keys = {e["key"]: e for e in row["entries"]}
            captures = self._captures(row)
            prepared = self._preparations(row)
            private = self._private_values(row)
            result = {}
            for record_id, key in requests.items():
                public_id(record_id)
                require(isinstance(key, str) and bool(key.strip()), "journal_key")
                existing = keys.get(key)
                if existing is not None:
                    require(
                        existing["event"] == "prepare"
                        and existing["record_id"] == record_id
                        and existing["at"] == at,
                        "source_changed",
                    )
                    result[record_id] = existing
                    continue
                require(record_id in captures, "invalid_log_reference")
                previous = prepared.get(record_id)
                if previous is not None and (
                    previous["status"] == "ready" or not retry
                ):
                    result[record_id] = previous
                    continue
                capture = captures[record_id]
                checker = self._guard(private, capture["private"])
                entry: dict[str, Any] = {
                    "event": "prepare",
                    "key": key,
                    "record_id": record_id,
                    "status": "ready",
                    "payload": None,
                    "error": None,
                    "at": at,
                    "transform": {
                        "version": 1,
                        "private": sorted(checker.private, key=len, reverse=True),
                        "roots": list(checker.roots),
                        "repo": checker.repo,
                        "commit": checker.commit,
                    },
                }
                try:
                    payload = render(capture["record"], checker)
                    require(
                        all(
                            ref in prepared and prepared[ref]["status"] == "ready"
                            for ref in references(capture["record"])
                        ),
                        "invalid_log_reference",
                    )
                    entry["payload"] = payload
                except PublicationError as error:
                    entry.update(status="blocked", error=str(error))
                entry["snapshot_sha256"] = preparation_sha(entry)
                staged = self._stage(row, entry)
                keys[key] = prepared[record_id] = result[record_id] = staged
            if len(row["entries"]) != count:
                validate_graph(
                    [
                        e["payload"]["record"]
                        for e in prepared.values()
                        if e["status"] == "ready"
                    ]
                )
                self._commit(row, owner_check=owner_check)
            return copy.deepcopy(result)

    def publication(
        self,
        record_id: str,
        *,
        key: str,
        status: str,
        at: str,
        evidence: list[dict[str, Any]],
        error: str | None = None,
        publication_actor: dict[str, Any] | None = None,
        owner_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Record one publication fact, keeping idempotency by key."""
        public_id(record_id)
        return self.publication_many(
            {record_id: (key, evidence)},
            status=status,
            at=at,
            error=error,
            publication_actor=publication_actor,
            owner_check=owner_check,
        )[record_id]

    def publication_many(
        self,
        facts: dict[str, tuple[str, list[dict[str, Any]]]],
        *,
        status: str,
        at: str,
        error: str | None = None,
        publication_actor: dict[str, Any] | None = None,
        owner_check: Callable[[], bool] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Validate and append one stage's record IDs, keys and evidence together."""
        if not facts:
            return {}
        actor_fields = (
            {"publication_actor": copy.deepcopy(publication_actor)}
            if publication_actor is not None
            else {}
        )
        with self._locked():
            row = self.read()
            count = len(row["entries"])
            keys = {e["key"]: e for e in row["entries"]}
            preparations = self._preparations(row)
            checker = self._guard(self._private_values(row))
            result = {}
            for record_id, (key, evidence) in facts.items():
                public_id(record_id)
                require(isinstance(key, str) and bool(key.strip()), "journal_key")
                entry = {
                    "event": "publication",
                    "key": key,
                    "record_id": record_id,
                    "status": status,
                    "evidence": copy.deepcopy(evidence),
                    "error": error,
                    "at": at,
                    **actor_fields,
                }
                existing = keys.get(key)
                if existing is not None:
                    require(
                        {k: v for k, v in existing.items() if k != "sequence"} == entry,
                        "source_changed",
                    )
                    result[record_id] = existing
                    continue
                checker.check(entry["evidence"])
                if status in ("pending", "published"):
                    prepared = preparations.get(record_id)
                    if prepared is None or prepared["status"] != "ready":
                        raise PublicationError("final_not_ready")
                    validate_public(prepared["payload"], checker)
                keys[key] = result[record_id] = self._stage(row, entry)
            if len(row["entries"]) != count:
                self._commit(row, owner_check=owner_check)
            return copy.deepcopy(result)

    def publication_request(
        self,
        actor: dict[str, Any],
        *,
        at: str,
        boundary: str | None = None,
        owner_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any] | None:
        """Freeze one explicit foreign-publication request per actor/boundary.

        This is an action request, never a fabricated decision or merge success.
        Session identity remains private. Retry reuses the frozen action, so
        publication bookkeeping cannot recursively generate further batches.
        """
        fields(actor, {"parent", "session", "generation"})
        require(
            integer(actor["parent"])
            and actor["parent"] != self.parent
            and integer(actor["generation"])
            and isinstance(actor["session"], str)
            and bool(actor["session"]),
            "journal_source",
        )
        timestamp(at)
        prefix = "unassigned-publication:"
        actor_prefix = prefix + sha(json_bytes(actor)) + ":"
        with self._locked():
            row = self.read()
            pending = {
                s["id"] for s in self.status() if s["publication_status"] != "published"
            }
            if not pending and boundary is None:
                return None
            captures = [e for e in row["entries"] if e["event"] == "capture"]
            request = next(
                (
                    e
                    for e in captures
                    if e["key"].startswith(actor_prefix)
                    and e["record"]["id"] in pending
                ),
                None,
            )
            if request is None:
                targets = sorted(
                    e["record"]["id"]
                    for e in captures
                    if e["record"]["id"] in pending and not e["key"].startswith(prefix)
                )
                key = actor_prefix + sha(
                    json_bytes({"records": targets, "batch": boundary})
                )
                request = self._key(row, key)
                if request is None:
                    record = {
                        "schema_version": 1,
                        "id": new_id(),
                        "kind": "action",
                        "scope": {
                            "repo": self.repo,
                            "parent": self.parent,
                            "issue": None,
                            "activity_key": new_id(),
                            "delegation": None,
                            "review_key": None,
                        },
                        "time": {
                            "occurred_at": {"status": "observed", "value": at},
                            "received_at": {"status": "observed", "value": at},
                            "recorded_at": at,
                        },
                        "data": {
                            "decision_id": None,
                            "plan_id": None,
                            "decision_missing_reason": "No decision linked to this explicit publication request",
                            "previous_action_id": None,
                            "operation": "publish",
                            "state": "requested",
                            "result_ids": [],
                            "summary": f"公開の担当: 親 #{actor['parent']}。担当なしの親 #{self.parent} の判断記録の公開要求（完了は別途照合）。",
                        },
                    }
                    request = {
                        "event": "capture",
                        "key": key,
                        "record": record,
                        "private": {
                            "sessions": [actor["session"]],
                            "runs": [],
                            "identifiers": [],
                            "roots": [],
                            "checkout_commit": None,
                            "publication_actor": copy.deepcopy(actor),
                        },
                    }
                    self._stage(row, request)
                    self._commit(row, owner_check=owner_check)
            return {"parent": actor["parent"], "request_id": request["record"]["id"]}

    def public_payloads(self) -> list[dict[str, Any]]:
        """Publication units in dependency order, including sanitization counts."""
        row = self.read()
        checker = self._guard(self._private_values(row))
        payloads = {
            e["record_id"]: validate_public(e["payload"], checker)
            for e in self._preparations(row).values()
            if e["status"] == "ready"
        }
        ordered = validate_graph([p["record"] for p in payloads.values()])
        return [payloads[key] for key in ordered]

    def public_records(self) -> list[dict[str, Any]]:
        """Safe records for graph/grouping consumers; publication uses payloads."""
        return [p["record"] for p in self.public_payloads()]

    def preview_publication(self, *, retry: bool = False) -> dict[str, Any]:
        """Read-only transformation; never fixes an envelope or preparation time.

        Ready envelopes retain their frozen bytes. Unprepared captures use the
        same renderer and current guard as prepare(), in dependency order. A
        blocked preparation is reconsidered only with the explicit retry flag.
        This is a snapshot preview, not a promise about a later publication.
        """
        row = self.read()
        preparations = self._preparations(row)
        private = self._private_values(row)
        checker = self._guard(private)
        payloads = {}
        blocked = []
        for record_id, capture in self._captures(row).items():
            previous = preparations.get(record_id)
            try:
                if previous and previous["status"] == "blocked" and not retry:
                    raise PublicationError(previous["error"])
                require(
                    all(ref in payloads for ref in references(capture["record"])),
                    "invalid_log_reference",
                )
                payload = (
                    validate_public(previous["payload"], checker)
                    if previous and previous["status"] == "ready"
                    else render(
                        capture["record"], self._guard(private, capture["private"])
                    )
                )
                payloads[record_id] = payload
            except PublicationError as error:
                blocked.append({"id": record_id, "error": str(error)})
        validate_graph([p["record"] for p in payloads.values()])
        return {
            "payloads": list(payloads.values()),
            "blocked": blocked,
            "prepared_records": sum(
                p["status"] == "ready" for p in preparations.values()
            ),
        }

    def status(self) -> list[dict[str, Any]]:
        return self._status(self.read())

    def _status(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        captures = self._captures(row)
        result_states = states([e["record"] for e in captures.values()])
        latest = {e["record_id"]: e for e in row["entries"] if e["event"] != "capture"}
        result = []
        for record_id, capture in captures.items():
            publication = latest.get(record_id)
            result.append(
                {
                    "id": record_id,
                    "kind": capture["record"]["kind"],
                    "capture_status": "captured",
                    "publication_status": publication["status"]
                    if publication
                    else "unprepared",
                    "error": publication["error"] if publication else None,
                    "result": result_states.get(record_id),
                    **(
                        {"publication_actor": publication["publication_actor"]}
                        if publication and "publication_actor" in publication
                        else {}
                    ),
                }
            )
        self._guard(self._private_values(row)).check(result)
        return result
