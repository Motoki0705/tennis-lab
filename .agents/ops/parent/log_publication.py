"""One publication continuation boundary shared by parent CLI mutations."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from runtime.context import repo_root
from worker_logs.journal import PublicationError, require
from worker_logs.lifecycle import (
    capture_exit,
    publish_decisions,
    record_exit,
    unavailable_exit,
)
from worker_logs.ownership import publication_owner
from worker_logs.reconciliation import (
    AUTOMATIC_RECOVERY,
    continue_workers,
    decision_journal,
    require_batch_captures,
)
from worker_logs.schema import integer

from . import metrics
from .publication_deadline import PublicationBudgetExpired, publication_budget
from .state import Store

READ_ONLY = {
    "acceptance-template",
    "agreement-template",
    "create-child-template",
    "inbox",
    "status",
    "worker-log-status",
    "worker-diagnostics",
    "decision-log-status",
    "review-inspect",
    "review-preflight",
    "basis-input",
    "basis-check",
    "wait-supplement",
    "merge-status",
    "merge-parked",
    "state-migrate",
}
EXPLICIT_PUBLICATION = {"publish-worker-log", "publish-decision-log"}
MUTATIONS = {
    "register",
    "summary",
    "checking",
    "agree",
    "agreement-ignore-comments",
    "basis-record",
    "basis-revoke",
    "note",
    "notify",
    "decide",
    "create-child",
    "receive-proposal",
    "delegate",
    "configure-delegation",
    "record-worker-run",
    "record-worker-ended",
    "cancel-worker-launch",
    "verify-result",
    "record-cancellation",
    "refresh-worker-plan",
    "workflow-report",
    "reconcile",
    "stop",
    "resume",
    "stop-worker",
    "improvement",
    "improvement-propose",
    "improvement-extract",
    "improvement-decide",
    "review-request",
    "merge-knowledge",
    "merge-continue",
    "merge-hold",
    "merge-abandon",
    "merge-rebind",
    "retry-decision-capture",
    "release",
    "handoff",
    "publish-worker-log",
    "publish-decision-log",
}


def read_only(args: Any) -> bool:
    return bool(
        args.command in READ_ONLY
        or args.command == "merge-rebind" and args.template
        or getattr(args, "dry_run", False)
        or args.command in {"project-setup", "project-sync"}
        and not args.apply
        or args.command == "evidence"
        and not args.create
    )


def publish_decision_boundary(
    repo: str,
    parent: int,
    *,
    state_dir: Path,
    root: Path,
    retry: bool,
    owner_check: Callable[[], bool],
    actor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Finish at most one existing batch and one fixed set of new captures."""
    from decision_logs.capture import status as capture_status
    from decision_logs.publication import Publisher
    from decision_logs.publication_state import read

    require(owner_check(), "log_owner_mismatch")
    log = decision_journal(repo, parent, state_dir=state_dir)
    captured = capture_status(state_dir, log.repo, parent, include_records=False)
    if captured["status"] != "captured":
        require(owner_check(), "log_owner_mismatch")
        captured = capture_status(
            state_dir, log.repo, parent, retry=True, include_records=False
        )
    existing = read(log.path.with_name("publication.json"), log.repo, parent)
    require_batch_captures(log, existing)
    limit = {r["id"] for r in log.status() if r["publication_status"] != "published"}
    publisher = Publisher(root, log, record_ids=limit)
    value: dict[str, Any] = {}
    for _ in range(2):
        value = publisher.publish(retry=retry, owner_check=owner_check, actor=actor)
        if value["state"] != "merged" or value.get("error") or not value["unpublished"]:
            break
        if not any(
            r["id"] in limit and r["publication_status"] != "published"
            for r in log.status()
        ):
            break
    if captured["status"] != "captured":
        value.update(
            saved_to_main=False, error=value.get("error") or "input_capture_failed"
        )
    return value


def refresh_ended_exit(
    value: dict[str, Any],
    *,
    repo: str,
    parent: int,
    owner: dict[str, Any],
    state_dir: Path,
    root: Path,
    owner_check: Callable[[], bool],
) -> dict[str, Any]:
    generation = owner.get("generation")
    if owner.get("status") != "ended" or type(generation) is not int or generation < 1:
        return value
    try:
        checkpoint = record_exit(
            repo,
            parent,
            generation,
            "ended",
            state_dir=state_dir,
            root=root,
            publication_error=value.get("error"),
            owner_check=owner_check,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        checkpoint = unavailable_exit(repo, parent, generation, "ended")
        if isinstance(exc, PublicationError):
            checkpoint["error"] = str(exc)
    if checkpoint["error"] and not value.get("error"):
        value = {**value, "error": checkpoint["error"]}
    if "unpublished" in value:
        unpublished = (
            next(
                (
                    r["unpublished_count"]
                    for r in checkpoint["remaining"]
                    if r["kind"] == "decision_log"
                ),
                0,
            )
            if checkpoint["remaining_complete"]
            else None
        )
        value = {
            **value,
            "unpublished": unpublished,
            "saved_to_main": value["saved_to_main"] and unpublished == 0,
        }
    return {**value, "publication_exit": checkpoint}


def publish_unassigned_decisions(
    args: Any, continuation: Continuation, *, root: Path
) -> dict[str, Any]:
    """An active parent publishes a foreign journal without adopting its work."""
    from decision_logs.publication import Publisher

    store, repo, parent, identity = (
        continuation.store,
        continuation.repo,
        continuation.parent,
        continuation.identity,
    )
    target = args.unassigned_parent
    require(integer(target) and target != parent, "invalid_log_reference")
    target_key = f"{repo.casefold()}#{target}"
    with store.snapshot():
        owner = dict(store.parents.get(continuation.key, {}))
        original_target = dict(store.parents.get(target_key, {}))
    if not (
        identity is not None
        and owner.get("session") == identity
        and owner.get("status") == "active"
        and owner.get("generation") == continuation.generation
        and integer(continuation.generation)
    ):
        raise ValueError(
            "unassigned decision publication requires an active assigned parent"
        )
    if original_target and original_target["status"] not in {"ended", "released"}:
        raise ValueError(
            "decision publication target must be unassigned, not active or handoff_pending"
        )

    def current() -> bool:
        # No ownership is taken and no registry bytes are written. Snapshot is
        # also used on dry-run so inspection creates no operation/registry locks.
        try:
            with store.snapshot():
                actor = store.parents.get(continuation.key, {})
                source = store.parents.get(target_key, {})
                return bool(
                    actor.get("session") == identity
                    and actor.get("status") == "active"
                    and actor.get("generation") == continuation.generation
                    and {k: source.get(k) for k in ("session", "status", "generation")}
                    == {
                        k: original_target.get(k)
                        for k in ("session", "status", "generation")
                    }
                    and (not source or source["status"] in {"ended", "released"})
                )
        except (ValueError, OSError, KeyError, TypeError):
            raise PublicationError("log_owner_mismatch") from None

    if args.dry_run:
        from decision_logs.publication_state import read

        log = decision_journal(repo, target, state_dir=store.directory)
        existing = read(log.path.with_name("publication.json"), log.repo, target)
        require_batch_captures(log, existing)
        value = Publisher(root, log).publish(
            dry_run=True, retry=args.retry, owner_check=current
        )
    else:
        value = publish_decision_boundary(
            repo,
            target,
            state_dir=store.directory,
            root=root,
            retry=args.retry,
            owner_check=current,
            actor={
                "parent": parent,
                "session": identity,
                "generation": continuation.generation,
            },
        )
        value = refresh_ended_exit(
            value,
            repo=repo,
            parent=target,
            owner=original_target,
            state_dir=store.directory,
            root=root,
            owner_check=current,
        )
    return {**value, "recovery_parent": parent, "parent": target}


class Continuation:
    def __init__(
        self, args: Any, store: Store, repo: str, parent: int, identity: str | None
    ) -> None:
        self.args, self.store, self.repo, self.parent, self.identity = (
            args,
            store,
            repo,
            parent,
            identity,
        )
        self.done = False
        self.deferred_end = args.command == "release" and getattr(args, "ended", False)
        self.error: str | None = None
        self.generation: int | None = None
        self.key = f"{repo.casefold()}#{parent}"
        self.visited: set[tuple[int, str, int]] = set()
        try:
            self.initial_owner = self._owner_snapshot()
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            self.initial_owner = {}
        if (
            args.command in EXPLICIT_PUBLICATION | {"delegate"}
            and self.initial_owner.get("session") == identity
        ):
            # Publication after an explicit command or manual launch uses the
            # generation observed before that operation started.
            self.generation = self.initial_owner.get("generation")

    def _owner_snapshot(self) -> dict[str, Any]:
        with self.store.snapshot():
            return dict(self.store.parents.get(self.key, {}))

    def _publication_owner(self) -> dict[str, Any]:
        with self.store.operation(self.key), self.store.locked():
            return dict(self.store.parents.get(self.key, {}))

    def _same_owner(self, owner: dict[str, Any]) -> bool:
        return (
            self.identity is not None
            and self.generation is not None
            and owner.get("session") == self.identity
            and owner.get("generation") == self.generation
        )

    @contextmanager
    def ending_assignment(self) -> Iterator[None]:
        """Pin the ended generation before releasing the assignment locks."""
        if not self.deferred_end:
            yield
            return
        self.store.require_transaction()
        original = self.store.parents.get(self.key, {})
        generation = original.get("generation")
        was_active = original.get("status") == "active"
        if (
            self.identity is None
            or original.get("session") != self.identity
            or type(generation) is not int
            or generation < 1
        ):
            yield
            return

        completed = False
        try:
            yield
            completed = True
        finally:
            ended = {}
            if completed:
                ended = self.store.parents.get(self.key, {})
            elif was_active:
                # A failed save can leave the transaction's local row marked
                # ended. Only durable evidence confirms an exit on error.
                with suppress(ValueError, OSError, KeyError, TypeError):
                    ended = self.store.read_record(self.key) or {}
            if (
                ended.get("session") == self.identity
                and ended.get("status") == "ended"
                and ended.get("generation") == generation
            ):
                self.generation = generation

    def refresh_worker_resume(
        self,
        value: dict[str, Any],
        *,
        root: Path,
        source: int,
        source_owner: dict[str, Any],
    ) -> dict[str, Any]:
        """Refresh the ended source's checkpoint after its scoped bulk resume."""

        def current() -> bool:
            with self.store.snapshot():
                actor = self.store.parents.get(self.key, {})
                target = self.store.parents.get(f"{self.repo.casefold()}#{source}", {})
                return self._same_owner(actor) and all(
                    target.get(k) == source_owner.get(k)
                    for k in ("session", "status", "generation")
                )

        return refresh_ended_exit(
            value,
            repo=self.repo,
            parent=source,
            owner=source_owner,
            state_dir=self.store.directory,
            root=root,
            owner_check=current,
        )

    def recovery_visits(self, value: Any) -> None:
        """Exclude journals already visited by an explicit bulk operation."""
        if not isinstance(value, dict):
            return
        if value.get("parent") == self.parent and all(
            k in value for k in ("issue", "delegation_key", "sequence")
        ):
            self.visited.add(
                (value["issue"], value["delegation_key"], value["sequence"])
            )
        for row in value.get("logs", []):
            self.recovery_visits(row)

    def sweep(self, *, allow_batch: bool = True) -> None:
        if self.done or read_only(self.args):
            return
        self.done = True
        if self.deferred_end:
            return
        if (
            self.args.command == "publish-decision-log"
            and getattr(self.args, "unassigned_parent", None) is not None
        ):
            return
        command = self.args.command
        if command not in MUTATIONS | {"project-setup", "project-sync", "evidence"}:
            return
        if command in EXPLICIT_PUBLICATION and self.generation is None:
            self.error = "log_owner_unavailable"
            return
        try:
            with metrics.timed("publication.worker_logs"), publication_budget(30):
                self._sweep(command, allow_batch=allow_batch)
        except PublicationBudgetExpired:
            self.error = self.error or "publication_budget_exhausted"

    def _sweep(self, command: str, *, allow_batch: bool) -> None:
        try:
            # No lock is held during Git/GitHub publication. Both this short
            # claim and the durable receipt below recheck the current generation.
            with self.store.operation(self.key), self.store.locked():
                owner = self.store.parents.get(self.key, {})
                if self.generation is not None and not self._same_owner(owner):
                    self.error = "log_owner_mismatch"
                    return
                if owner.get("session") != self.identity or owner.get("status") not in (
                    {"active", "ended", "released", "handoff_pending"}
                    if command
                    in {
                        "release",
                        "handoff",
                        "publish-worker-log",
                        "publish-decision-log",
                    }
                    else {"active"}
                ):
                    return
                self.generation = owner["generation"]
            exclude = set(self.visited)
            if command == "publish-worker-log":
                from worker_logs.reconciliation import worker_paths, worker_row

                for path in worker_paths(
                    self.repo, self.parent, state_dir=self.store.directory
                ):
                    row = worker_row(path, self.repo)
                    s = row["source"]
                    if (
                        s["issue"] == getattr(self.args, "child", None)
                        and (self.args.turn is None or s["sequence"] == self.args.turn)
                        and (
                            not self.args.delegation_key
                            or "d-" + s["public_key"] == self.args.delegation_key
                        )
                    ):
                        exclude.add((s["issue"], "d-" + s["public_key"], s["sequence"]))
            milestone = allow_batch and command in {
                "review-request",
                "merge-knowledge",
                "release",
                "handoff",
                "workflow-report",
                "publish-worker-log",
            }
            values = continue_workers(
                self.repo,
                self.parent,
                state_dir=self.store.directory,
                exclude=exclude,
                milestone=milestone,
                owner_check=publication_owner(
                    self.store, self.repo, self.parent, self.identity, self.generation
                ),
            )
            with self.store.operation(self.key), self.store.locked():
                owner = self.store.parents.get(self.key, {})
                if (
                    owner.get("generation") != self.generation
                    or owner.get("session") != self.identity
                ):
                    self.error = "log_owner_mismatch"
                else:
                    receipt = {"logs": values}
                    if (
                        any(v.get("action") != "retain_failure" for v in values)
                        and owner.get("publication_continuation") != receipt
                    ):
                        owner["publication_continuation"] = receipt
                        self.store.save()
            if any(v.get("error") for v in values):
                self.error = self.error or "publication_failed"
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            self.error = (
                str(exc) if isinstance(exc, PublicationError) else "publication_failed"
            )

    def complete(self, args: Any, value: Any, *, exit_code: int = 0) -> Any:
        from decision_logs import parent_commands as capture

        with metrics.timed("decision.capture"):
            value = capture.complete(args, value, exit_code=exit_code)
        self.sweep()
        if self.error and isinstance(value, dict):
            value = {
                **value,
                "publication_error": self.error,
                "publication_recovery": dict(AUTOMATIC_RECOVERY),
            }
        return self.finish_exit(args, value)

    def failed(self) -> Any:
        """A durable assignment change still needs reconciliation on API failure."""
        if self.deferred_end:
            if self.generation is None:
                return None
            return self.finish_exit(self.args, {"assignment_observed": "ended"})
        if self.args.command not in {"release", "handoff"}:
            # A rejected progression request does not reach a batch milestone.
            self.sweep(
                allow_batch=self.args.command
                not in {"review-request", "merge-knowledge"}
            )
            return None
        observed = None
        try:
            owner = self._owner_snapshot()
            previous = self.initial_owner
            accepting = self.args.command == "handoff" and self.args.accept
            expected = (
                "active"
                if accepting
                else "handoff_pending"
                if self.args.command == "handoff"
                else "ended"
                if self.args.ended
                else "released"
            )
            applied = (
                bool(previous)
                and owner.get("session") == self.identity
                and owner.get("status") == expected
                and (
                    accepting
                    and owner.get("generation") == previous.get("generation", 0) + 1
                    or not accepting
                    and previous.get("session") == self.identity
                    and previous.get("status") == "active"
                    and owner.get("generation") == previous.get("generation")
                )
            )
            if applied:
                # Freeze the saved assignment before publication can overlap a
                # successor's handoff. That handoff must not erase this exit.
                self.generation = owner["generation"]
                observed = {"assignment_observed": expected}
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            pass
        self.sweep()
        return self.finish_exit(self.args, observed) if observed is not None else None

    def finish_exit(self, args: Any, value: Any) -> Any:
        if args.command not in {"release", "handoff"} or not isinstance(value, dict):
            return value
        if self.deferred_end and self.generation is None:
            return value
        owner: dict[str, Any] = {}
        event = (
            "handoff_accepted"
            if args.command == "handoff" and args.accept
            else "handoff_pending"
            if args.command == "handoff"
            else "ended"
        )
        try:
            owner = self._publication_owner()
            if not self._same_owner(owner):
                self.error = "log_owner_mismatch"
            if self.generation is not None and not capture_exit(
                self.repo,
                self.parent,
                self.generation,
                event,
                state_dir=self.store.directory,
                root=repo_root(),
                publication_actor=self.parent
                if owner.get("status") == "active"
                else "unassigned",
                publication_error=self.error,
            ):
                self.error = self.error or "input_capture_failed"
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
            self.error = self.error or "input_capture_failed"
        if not self.deferred_end:
            try:
                owner = self._publication_owner()
                if not self._same_owner(owner):
                    self.error = "log_owner_mismatch"
                else:
                    with publication_budget(60):
                        published = publish_decisions(
                            self.repo,
                            self.parent,
                            state_dir=self.store.directory,
                            root=repo_root(),
                            owner_check=lambda: self._same_owner(
                                self._publication_owner()
                            ),
                        )
                    self.error = self.error or published.get("error")
            except PublicationBudgetExpired:
                self.error = "publication_budget_exhausted"
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                subprocess.SubprocessError,
            ) as exc:
                self.error = (
                    str(exc)
                    if isinstance(exc, PublicationError)
                    else "publication_failed"
                )
        try:
            owner = self._publication_owner()
            if not self._same_owner(owner):
                self.error = "log_owner_mismatch"
            if self.generation is None:
                raise PublicationError("log_owner_mismatch")
            checkpoint = record_exit(
                self.repo,
                self.parent,
                self.generation,
                event,
                state_dir=self.store.directory,
                root=repo_root(),
                publication_actor=self.parent
                if owner.get("status") == "active"
                else "unassigned",
                publication_error=self.error,
            )
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
            checkpoint = unavailable_exit(
                self.repo, self.parent, self.generation, event
            )
        return {
            **value,
            **({"publication_error": self.error} if self.error else {}),
            "publication_exit": checkpoint,
            "remaining_publications": checkpoint["remaining"],
            "publication_inventory_error": None
            if checkpoint["remaining_complete"]
            else "journal_unavailable",
            "decision_resume_command": checkpoint["decision_resume_command"],
        }
