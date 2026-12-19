"""Private journal and pinned GitHub requests for reading-library publication."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import sleep
from typing import Any

PUBLIC_ERRORS = [
    "absolute_path",
    "ambiguous_encoding",
    "control_character",
    "credential",
    "duplicate_json_key",
    "empty_text",
    "github_failed",
    "github_invalid_response",
    "github_pagination",
    "invalid_json_object",
    "pr_identity_changed",
    "private_identifier",
    "private_storage_symlink",
    "private_value",
    "publication_failed",
    "reference_unavailable",
    "repository_changed",
    "unsafe_reference",
    "unsafe_url",
]


class PublicationError(ValueError):
    """Only a stable public code may cross the publisher boundary."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        super().__init__(code if code in PUBLIC_ERRORS else "publication_failed")
        self.detail = detail if code in PUBLIC_ERRORS else detail or code


def require(condition: bool, code: str, detail: str | None = None) -> None:
    if not condition:
        raise PublicationError(code, detail)


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    require(len(pairs) == len({k for k, _ in pairs}), "duplicate_json_key")
    return dict(pairs)


def decode(raw: bytes | str) -> dict[str, Any]:
    try:
        value = json.loads(raw, object_pairs_hook=unique)
        require(isinstance(value, dict), "invalid_json_object")
        return dict(value)
    except (ValueError, UnicodeError, TypeError):
        raise PublicationError("invalid_json_object") from None


def private_directory(path: Path) -> None:
    missing = []
    ancestor = path
    while not ancestor.exists():
        missing.append(ancestor)
        ancestor = ancestor.parent
    require(not ancestor.is_symlink(), "private_storage_symlink")
    for directory in reversed(missing):
        directory.mkdir(mode=0o700, exist_ok=True)
        require(not directory.is_symlink(), "private_storage_symlink")


def atomic(path: Path, value: dict[str, Any]) -> None:
    private_directory(path.parent)
    require(not path.is_symlink(), "private_storage_symlink")
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".journal-")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def locked(path: Path) -> Iterator[None]:

    private_directory(path.parent)
    fd = os.open(
        path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


PR_HEAD_RETRY_DELAYS = (0.25, 0.5, 1.0)


def pr_head(pr: dict[str, Any]) -> str | None:
    head = pr.get("head")
    sha = head.get("sha") if isinstance(head, dict) else None
    return sha if isinstance(sha, str) else None


def read_pr_at_head(
    fetch: Callable[[int], dict[str, Any]],
    number: int,
    heads: set[str],
    *,
    initial: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wait briefly for a pinned HEAD before the caller validates PR identity."""
    detail = "PR identity mismatch: head.sha"
    require(bool(heads), "pr_identity_changed", detail)
    pr = initial if initial is not None else fetch(number)
    for delay in PR_HEAD_RETRY_DELAYS:
        if pr_head(pr) in heads:
            return pr
        sleep(delay)
        pr = fetch(number)
    require(pr_head(pr) in heads, "pr_identity_changed", detail)
    return pr


class GitHubHTTPError(PublicationError):
    """A definite GitHub response, distinct from a lost transport response."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__("github_failed", detail)
        self.status = status


class GitHub:
    def __init__(self, repo: str) -> None:
        self.repo = repo

    def request(
        self, endpoint: str, method: str = "GET", payload: dict[str, Any] | None = None
    ) -> Any:
        command = [
            "gh",
            "api",
            "--hostname",
            "github.com",
            "--method",
            method,
            endpoint,
        ]
        merge_request = method == "PUT" and endpoint.endswith("/merge")
        if merge_request:
            command.append("--include")
        if payload is not None:
            command += ["--input", "-"]
        result = subprocess.run(
            command,
            input=json.dumps(payload).encode() if payload is not None else None,
            capture_output=True,
            check=False,
            timeout=60,
        )
        raw = result.stdout
        response_status = None
        if merge_request:
            # gh --include emits HTTP status/headers followed by a blank line.
            match = re.match(rb"HTTP/\S+\s+(\d{3})[^\r\n]*\r?\n", raw)
            if match:
                status = int(match[1])
                response_status = status
                parts = re.split(rb"\r?\n\r?\n", raw, maxsplit=1)
                require(len(parts) == 2, "github_invalid_response")
                raw = parts[1]
                if status != 200:
                    raise GitHubHTTPError(
                        status, raw.decode("utf-8", errors="replace")[:65536]
                    )
            elif not result.returncode:
                raise PublicationError("github_invalid_response")
        if result.returncode:
            if response_status is not None:
                raise GitHubHTTPError(
                    response_status, "gh failed after the HTTP response"
                )
            raise PublicationError(
                "github_failed", result.stderr.decode("utf-8", errors="replace")[:65536]
            )
        try:
            return json.loads(raw, object_pairs_hook=unique)
        except (ValueError, UnicodeError):
            if response_status is not None:
                raise GitHubHTTPError(
                    response_status, "merge response is not valid JSON"
                ) from None
            raise PublicationError("github_invalid_response") from None

    def repository(self) -> dict[str, Any]:
        value = self.request(f"repos/{self.repo}")
        require(
            isinstance(value, dict)
            and value.get("full_name", "").casefold() == self.repo.casefold(),
            "repository_changed",
        )
        return dict(value)

    def find(self, branch: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        page = 1
        while True:
            values = self.request(
                f"repos/{self.repo}/pulls?state=all&head={self.repo.split('/')[0]}:{branch}&per_page=100&page={page}"
            )
            require(
                isinstance(values, list) and len(values) <= 100, "github_pagination"
            )
            for pr in values:
                require(
                    isinstance(pr, dict)
                    and type(pr.get("number")) is int
                    and pr["number"] > 0
                    and pr["number"] not in {p["number"] for p in found},
                    "github_pagination",
                )
                found.append(pr)
            if len(values) < 100:
                return found
            page += 1

    def get(self, number: int) -> dict[str, Any]:
        result = self.request(f"repos/{self.repo}/pulls/{number}")
        require(isinstance(result, dict), "github_invalid_response")
        return dict(result)

    def files(self, number: int) -> list[Any]:
        # The reading-library file limit is smaller than a full page.
        result = self.request(f"repos/{self.repo}/pulls/{number}/files?per_page=100")
        require(isinstance(result, list), "github_invalid_response")
        return list(result)

    def create(self, branch: str, title: str, body: str) -> dict[str, Any]:
        result = self.request(
            f"repos/{self.repo}/pulls",
            "POST",
            {
                "base": "main",
                "head": branch,
                "title": title,
                "body": body,
                "maintainer_can_modify": False,
            },
        )
        require(isinstance(result, dict), "github_invalid_response")
        return dict(result)
