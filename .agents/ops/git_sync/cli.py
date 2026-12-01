"""Fast-forward the main checkout's main to a pinned fetched commit.

Ops code runs from runtime generations, so updating the checkout never waits
for running jobs. Only the checkout's own Git state can skip an update.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from lib.state_files import state_root
from lib.windows_toast import ToastError, ToastNotSent, send_windows_toast
from runtime.context import repo_root

from .git import Repository, Skip

SKIP_NOTICE_COUNT = 3


class Interrupted(RuntimeError):
    """A stop signal ended the update; it is recorded as a failure."""


class Journal:
    def __init__(self, directory: Path, root: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory = directory
        self.data: dict[str, Any] = {
            "schema_version": 1,
            "run_id": uuid.uuid4().hex,
            "checkout": str(root),
            "started_at": datetime.now(UTC).isoformat(),
            "outcome": "running",
            "reason": "starting",
            "head_before": None,
            "fetched_commit": None,
            "head_after": None,
            "dependency_changes": [],
            "submodule_changes": [],
        }

    def event(self, reason: str, **details: Any) -> None:
        row = {
            "at": datetime.now(UTC).isoformat(),
            "run_id": self.data["run_id"],
            "reason": reason,
            **details,
        }
        line = json.dumps(row, ensure_ascii=True, sort_keys=True)
        with (self.directory / "runs.jsonl").open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        print(line, file=sys.stderr, flush=True)

    def _save_status(self, path: Path) -> None:
        temporary = self.directory / f"status-{self.data['run_id']}.tmp"
        temporary.write_text(json.dumps(self.data, ensure_ascii=True, indent=2) + "\n")
        temporary.replace(path)

    def _skip_streak(self, path: Path, now: datetime) -> dict[str, Any]:
        count, since, notification = 0, now, "pending"
        try:
            previous = json.loads(path.read_text())
            if (
                previous["checkout"] == self.data["checkout"]
                and previous["outcome"] == "skipped"
                and (streak := previous.get("skip_streak")) is not None
            ):
                first = datetime.fromisoformat(streak["since"])
                if (
                    first.tzinfo is None
                    or type(streak["count"]) is not int
                    or streak["count"] < 1
                    or streak["notification"] not in {"pending", "sent", "uncertain"}
                ):
                    raise ValueError("invalid consecutive-skip record")
                count, since = streak["count"], first
                notification = streak["notification"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.event("skip_streak_history_unavailable", error=str(exc))
        return {
            "count": count + 1,
            "since": since.isoformat(),
            "elapsed_seconds": max(0, int((now - since).total_seconds())),
            "notification": notification,
        }

    def _notify_skip_streak(self, path: Path, streak: dict[str, Any]) -> None:
        elapsed = timedelta(seconds=streak["elapsed_seconds"])
        message = (
            f"{streak['count']} consecutive skips over {elapsed}. "
            f"Latest: {self.data['reason']}. Repair the main checkout's Git state."
        )
        # The attempt is ambiguous from this point through the external call.
        streak["notification"] = "uncertain"
        self._save_status(path)
        try:
            send_windows_toast("tennis-lab git-sync skipped", message)
        except ToastNotSent as exc:
            streak["notification"] = "pending"
            self._save_status(path)
            self.event("skip_streak_toast_not_sent", error=str(exc))
        except ToastError as exc:
            self.event("skip_streak_toast_uncertain", error=str(exc))
        else:
            streak["notification"] = "sent"
            self.event("skip_streak_toast_sent")

    def finish(self, outcome: str, reason: str, **details: Any) -> dict[str, Any]:
        path = self.directory / "status.json"
        # Serialize status and toast delivery even when manual runs overlap the timer.
        with (self.directory / "status.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            now = datetime.now(UTC)
            self.data.update(
                outcome=outcome, reason=reason, finished_at=now.isoformat(), **details
            )
            if outcome == "skipped":
                streak = self.data["skip_streak"] = self._skip_streak(path, now)
                if (
                    streak["count"] >= SKIP_NOTICE_COUNT
                    and streak["notification"] == "pending"
                ):
                    # Retain a retryable streak while recording the threshold.
                    self._save_status(path)
                    self.event("consecutive_skips", last_reason=reason, **streak)
                    self._notify_skip_streak(path, streak)
            self._save_status(path)
            self.event(reason, outcome=outcome, status=self.data)
        return self.data


def run(root: Path, directory: Path) -> dict[str, Any]:
    journal = Journal(directory, root)
    repo = Repository(root)
    outcome, reason, details = "failed", "unexpected_error", {}
    try:
        repo.validate_main()
        head = repo.preflight()
        journal.data["head_before"] = head
        try:
            target = repo.fetch()
            journal.data["fetched_commit"] = target
            journal.data.update(repo.changes(head, target))
            journal.event("fetched", snapshot=journal.data)
            repo.check_target(head, target)
            if head == target:
                outcome, reason = "unchanged", "already_current"
            else:
                # Recheck local edits and branch after the network operation.
                if repo.preflight() != head:
                    raise Skip("head_changed_during_preflight")
                repo.check_target(head, target)
                journal.event("fast_forward", target=target)
                repo.merge(target)
                if repo.git("rev-parse", "HEAD^{commit}").strip() != target:
                    raise ValueError("fast-forward did not reach the pinned commit")
                outcome, reason = "updated", "fast_forwarded"
            journal.data["head_after"] = repo.git("rev-parse", "HEAD^{commit}").strip()
        except Exception as exc:
            journal.event(
                "update_failed", error=str(exc), stderr=getattr(exc, "stderr", None)
            )
            raise
        finally:
            repo.release()
    except Skip as exc:
        outcome, reason, details = "skipped", exc.reason, exc.details
    except (
        Interrupted,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        outcome, reason = "failed", "operation_failed"
        details = {"error": str(exc)}
        if isinstance(exc, subprocess.CalledProcessError):
            details["stderr"] = exc.stderr
    return journal.finish(outcome, reason, **details)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root())
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)

    def interrupted(signum: int, frame: object) -> None:
        # selectors/subprocess may consume InterruptedError as a syscall EINTR.
        raise Interrupted(f"git-sync interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    result = run(args.repo.resolve(), args.state_dir or state_root() / "git-sync")
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return (
        75
        if result["outcome"] == "skipped"
        else 2
        if result["outcome"] == "failed"
        else 0
    )
