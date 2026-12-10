"""PR leases for automatic progressions; registry locks are never held here."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from lib.ops_review.progression import KNOWLEDGE_MERGE, read, save
from parent import metrics
from parent.policy import digest


class PRLeaseConflict(ValueError):
    def __init__(self, number: int, reason: str) -> None:
        super().__init__(f"PR #{number}: {reason}")
        self.number = number


@contextmanager
def exclusive_lock(path: Path, *, kind: str, read_only: bool) -> Iterator[None]:
    """Probe an existing lock for inspection, or create it for a mutation."""
    if read_only:
        try:
            lock = path.open("rb")
        except FileNotFoundError:
            yield
            return
    else:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = path.open("a")
    with lock:
        if not read_only:
            os.chmod(lock.name, 0o600)
        metrics.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, kind=kind)
        try:
            yield
        finally:
            metrics.closed(lock)


def lease_targets(state: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        (
            t
            for t in state["targets"].values()
            if t["stage"] not in {"transferred", "withdrawn"}
        ),
        key=lambda target: target["number"],
    )


@contextmanager
def pr_lease(
    directory: Path, repo: str, number: int, *, read_only: bool = False
) -> Iterator[Path]:
    path = directory / "progression-targets" / digest([repo.casefold(), number])
    with ExitStack() as locks:
        try:
            locks.enter_context(
                exclusive_lock(
                    path.with_suffix(".lock"), kind="pr-lease", read_only=read_only
                )
            )
        except BlockingIOError as exc:
            raise PRLeaseConflict(
                number, "PR already has an active progression"
            ) from exc
        yield path.with_suffix(".json")


@contextmanager
def targets(
    directory: Path, state: dict[str, Any], *, reserve: bool = True
) -> Iterator[None]:
    receipts = []
    with ExitStack() as stack:
        for target in lease_targets(state):
            receipt = stack.enter_context(
                pr_lease(directory, state["request"]["repo"], target["number"])
            )
            if receipt.exists():
                previous = read(receipt)["progression"]
                if previous != state["id"]:
                    prior = read(directory / "progressions" / previous / "state.json")
                    old = prior["targets"][str(target["number"])]
                    old_stage = old["stage"]
                    confirmation = state["request"].get(
                        "kind"
                    ) == "post_merge_confirmation" and (
                        old_stage == "completed"
                        or (
                            old_stage == "transferred"
                            and old.get("transferred_to") == state["id"]
                        )
                    )
                    transferred = (
                        prior["request"].get("kind") == KNOWLEDGE_MERGE
                        and old_stage == "transferred"
                        and prior["request"]["parent_issue"]
                        == state["request"]["parent_issue"]
                        and prior["request"]["repo"].casefold()
                        == state["request"]["repo"].casefold()
                    )
                    if not (confirmation or transferred):
                        raise PRLeaseConflict(
                            target["number"],
                            "PR has an unfinished progression; continue that request",
                        )
            receipts.append(receipt)
        if reserve:
            for receipt in receipts:
                save(receipt, {"progression": state["id"]})
        yield
