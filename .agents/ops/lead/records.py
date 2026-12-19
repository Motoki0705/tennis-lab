"""Local records and small shared helpers of the lead CLI.

Everything a lead keeps about its own work (worker turns, review rounds) is a
versioned JSON file under one directory per issue. Nothing here is published:
the issue and its pull request are the shared record.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VERSION = 1
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_REMOTE = re.compile(
    r"(?:https://github\.com(?::443)?/|ssh://git@github\.com(?::22)?/|git@github\.com:)"
    r"(?P<slug>[^/\s]+/[^/\s]+?)(?:\.git)?/?",
    re.IGNORECASE,
)


class LeadError(Exception):
    """A refusal the caller can act on: why, and what to do next."""

    def __init__(
        self,
        reason: str,
        detail: str,
        next_step: str | None = None,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail
        self.next_step = next_step
        # More facts for the caller, printed beside the refusal as they are.
        self.extra = dict(extra or {})


def state_root(env: Mapping[str, str] | None = None) -> Path:
    from lib.state_files import state_root as agent_state_root

    try:
        return agent_state_root(env) / "lead"
    except ValueError as exc:
        raise LeadError("invalid_state_root", str(exc)) from exc


def issue_dir(repo: str, issue: int, env: Mapping[str, str] | None = None) -> Path:
    """The directory of one issue's local records. This does not create it."""
    if not _SLUG.fullmatch(repo):
        raise LeadError("invalid_repo", f"not an owner/name repository: {repo!r}")
    if type(issue) is not int or issue <= 0:
        raise LeadError("invalid_issue", f"not an issue number: {issue!r}")
    root = state_root(env)
    key = repo.casefold().replace("/", "__")
    # Preserve an existing history in its original spelling. Never silently
    # select between two directories that may hold conflicting verdicts.
    try:
        matches = [p for p in root.iterdir() if p.name.casefold() == key]
    except FileNotFoundError:
        matches = []
    if len(matches) > 1:
        raise LeadError(
            "ambiguous_records",
            f"multiple lead histories for {repo} under {root}",
            "表記違いの担当・レビュー記録を照合し、一本化するまで再開しない。",
        )
    path = (matches[0] if matches else root / key) / f"issue-{issue}"
    require_private_path(path)
    return path


def require_private_path(path: Path) -> None:
    """Reject even non-existent destinations under a Git checkout or worktree."""
    resolved = path.resolve()
    if any((parent / ".git").exists() for parent in (resolved, *resolved.parents)):
        raise LeadError(
            "state_in_worktree",
            "lead state must be outside Git worktrees",
            "XDG_STATE_HOME に作業ツリー外のディレクトリを指定する。",
        )


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate key {key!r}")
        value[key] = item
    return value


def read_json(path: Path) -> dict[str, Any]:
    """Read one record. A damaged or unknown-version file is never replaced."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except FileNotFoundError as exc:
        raise LeadError("record_missing", f"no record at {path}") from exc
    except (OSError, ValueError) as exc:
        raise LeadError("record_unreadable", f"{path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("version") != VERSION:
        raise LeadError(
            "record_unreadable", f"{path}: expected an object with version {VERSION}"
        )
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Replace one record atomically; directories are private to the user."""
    if value.get("version") != VERSION:
        raise ValueError(f"a record must carry version {VERSION}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_git(cwd: Path, *args: str, timeout: float = 60) -> str:
    """Run git in ``cwd`` and return its stripped stdout; a failure is a refusal."""
    try:
        done = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LeadError("git_failed", f"git {' '.join(args)}: {exc}") from exc
    if done.returncode != 0:
        raise LeadError(
            "git_failed",
            f"git {' '.join(args)} exited {done.returncode}: {done.stderr.strip()}",
        )
    return done.stdout.strip()


def worktree_root(cwd: Path) -> Path:
    return Path(run_git(cwd, "rev-parse", "--show-toplevel"))


def main_root(cwd: Path) -> Path:
    """The main worktree's root: the parent of the shared git directory."""
    common = Path(
        run_git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
    )
    if common.name != ".git":
        raise LeadError("git_layout", f"unexpected git common directory: {common}")
    return common.parent


def repo_slug(cwd: Path) -> str:
    """owner/name of the origin remote, read locally (no GitHub request)."""
    repos: dict[str, str] = {}
    for direction in ((), ("--push",)):
        urls = run_git(cwd, "remote", "get-url", "--all", *direction, "origin")
        for url in urls.splitlines():
            match = _REMOTE.fullmatch(url)
            if not match or not _SLUG.fullmatch(match["slug"]):
                raise LeadError("repo_unknown", "origin must point to github.com")
            repos.setdefault(match["slug"].casefold(), match["slug"])
    if len(repos) != 1:
        raise LeadError("repo_unknown", "origin does not identify one repository")
    return next(iter(repos.values()))


@contextmanager
def held(path: Path, busy: LeadError) -> Iterator[None]:
    """Hold the exclusive lock file ``path`` for the block, or raise ``busy`` at once."""
    require_private_path(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise busy from exc
        yield
    finally:
        os.close(handle)  # closing releases the lock
