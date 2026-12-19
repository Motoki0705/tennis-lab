"""Read-only GitHub issue client. No role-based command surface."""

from __future__ import annotations

import json
import re
import subprocess
import time
from typing import Any
from urllib.parse import urlsplit

from lib.git_environment import git_environment
from runtime.context import repo_root

from .evidence import require_work_issue
from .transport import HTTPClient

_HTTP_STATUS = re.compile(r"HTTP/\S+ ([0-9]{3})(?:\s|$)")
_GET_RETRY_DELAYS = (1.0, 2.0)


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field}: expected an object")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected a string")
    return value


def _positive(value: object, field: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field}: expected a positive integer")
    return value


def repo_name(value: object) -> str:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", value)
        or value.split("/")[-1] in {".", ".."}
    ):
        raise ValueError("repo must be owner/repo")
    return value


def local_repository() -> str:
    """Resolve every effective fetch/push URL without contacting GitHub."""

    def git_lines(*args: str) -> list[str]:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=repo_root(),
                env=git_environment(),
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise ValueError(
                "cannot resolve a GitHub remote; specify --repo owner/repo"
            ) from None
        if result.returncode or not result.stdout.strip():
            raise ValueError(
                "cannot resolve a GitHub remote; specify --repo owner/repo"
            )
        return result.stdout.splitlines()

    urls = []
    for remote in git_lines("remote"):
        # Ask git to apply insteadOf/pushInsteadOf, including the fallback to
        # fetch URLs when pushurl is absent. Inspect every URL, not just origin
        # or the first destination, so a rewritten push cannot pick another repo.
        urls.extend(git_lines("remote", "get-url", "--all", "--", remote))
        urls.extend(git_lines("remote", "get-url", "--push", "--all", "--", remote))
    repos: dict[str, str] = {}
    for url in urls:
        scp = re.fullmatch(r"git@github\.com:([^?#]+)", url, re.IGNORECASE)
        if scp:
            path = scp[1]
        else:
            try:
                parsed = urlsplit(url)
                github = (
                    parsed.scheme in {"https", "ssh"}
                    and parsed.hostname is not None
                    and parsed.hostname.casefold() == "github.com"
                    and parsed.port in {None, 22 if parsed.scheme == "ssh" else 443}
                    and not parsed.query
                    and not parsed.fragment
                    and not parsed.password
                )
            except ValueError:
                github = False
            if not github:
                raise ValueError("non-GitHub git remote; specify --repo owner/repo")
            path = parsed.path.removeprefix("/")
        name = repo_name(path.removesuffix(".git"))
        repos.setdefault(name.casefold(), name)
    if len(repos) != 1:
        raise ValueError("ambiguous GitHub remotes; specify --repo owner/repo")
    return next(iter(repos.values()))


class GitHubHTTPError(ValueError):
    """A failed GET response with its actual HTTP status preserved."""

    def __init__(
        self, endpoint: str, status: int, detail: str, *, attempts: int = 1
    ) -> None:
        self.status = status
        self.attempts = attempts
        super().__init__(
            f"gh api GET {endpoint}: HTTP {status}; attempts={attempts}; "
            f"last_error_kind=http_{status} ({detail})"
        )


class GitHubTransportError(ValueError):
    """A GET exhausted its bounded retries without an HTTP response status."""

    def __init__(
        self, endpoint: str, attempts: int, error_kind: str, detail: str
    ) -> None:
        self.endpoint = endpoint
        self.attempts = attempts
        self.error_kind = error_kind
        super().__init__(
            f"gh api GET {endpoint}: attempts={attempts}; "
            f"last_error_kind={error_kind} ({detail})"
        )


class GitHub:
    def __init__(self, repo: str | None) -> None:
        self.repo = repo_name(repo) if repo is not None else local_repository()
        self._http = HTTPClient()

    def close(self) -> None:
        self._http.close()

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Scripted GET injection boundary retained for existing callers/tests."""
        return self._http.request("GET", args[-1], include=True)

    def _get_response(
        self, endpoint: str
    ) -> tuple[subprocess.CompletedProcess[str], int]:
        # Only REST GET reaches this loop. An HTTP response ends transport
        # retries even for auth/rate-limit/server errors or malformed bodies.

        for attempt, delay in enumerate((0.0, *_GET_RETRY_DELAYS), start=1):
            if delay:
                time.sleep(delay)
            try:
                result = self._run(
                    "api",
                    "--include",
                    "--method",
                    "GET",
                    "--header",
                    "Accept: application/vnd.github+json",
                    "--header",
                    "X-GitHub-Api-Version: 2022-11-28",
                    endpoint,
                )
            except subprocess.TimeoutExpired as exc:
                partial: str | bytes = exc.stdout or b""
                if isinstance(partial, bytes):
                    partial = partial.decode("utf-8", errors="replace")
                status = _HTTP_STATUS.match(partial)
                if status:
                    raise GitHubHTTPError(
                        self._http.redact(endpoint),
                        int(status[1]),
                        f"timeout after {exc.timeout}s after HTTP response status",
                        attempts=attempt,
                    ) from exc
                error_kind = "timeout_without_http_response"
                detail = f"timeout after {exc.timeout}s without HTTP response status"
            else:
                if _HTTP_STATUS.match(result.stdout):
                    return result, attempt
                if result.returncode == 0:
                    raise ValueError(
                        f"gh api GET {self._http.redact(endpoint)}: attempts={attempt}; "
                        "last_error_kind=invalid_http_response "
                        "(gh exited successfully without HTTP response status)"
                    )
                error_kind = "missing_http_response_status"
                detail = f"missing HTTP response status ({result.stderr.strip()})"
        raise GitHubTransportError(
            self._http.redact(endpoint), attempt, error_kind, self._http.redact(detail)
        )

    def get(self, endpoint: str) -> object:

        result, attempts = self._get_response(endpoint)
        headers, separator, body = result.stdout.replace("\r\n", "\n").partition("\n\n")
        status = _HTTP_STATUS.match(headers)
        assert status is not None  # _get_response requires an HTTP status.
        if result.returncode or status[1] != "200":
            raise GitHubHTTPError(
                self._http.redact(endpoint),
                int(status[1]),
                self._http.redact(result.stderr.strip()),
                attempts=attempts,
            )
        context = f"gh api GET {self._http.redact(endpoint)}: attempts={attempts};"
        if not separator:
            raise ValueError(f"{context} last_error_kind=missing_http_body_separator")
        try:
            redacted = self._http.redact_json(body)
            payload: object = json.loads(redacted)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{context} last_error_kind=invalid_json_response ({exc})"
            ) from exc
        if payload is None:
            raise ValueError(f"{context} last_error_kind=unexpected_null_response")
        return payload

    def identity(self, value: object) -> int:
        issue = _object(value, "issue")
        repository_url = _string(issue.get("repository_url"), "repository_url")
        if urlsplit(repository_url).path.casefold() != f"/repos/{self.repo}".casefold():
            raise ValueError(
                "cross-repository sub-issues are outside this contract; inspect them explicitly"
            )
        if issue.get("pull_request") is not None:
            raise ValueError("expected an issue, got a pull request")
        return _positive(issue.get("number"), "issue.number")

    def issue(self, number: int, *, allow_proposal: bool = False) -> dict[str, Any]:
        row = _object(self.get(f"repos/{self.repo}/issues/{number}"), "issue")
        if self.identity(row) != number:
            raise ValueError("GitHub issue identity mismatch")
        require_work_issue(row, allow_proposal=allow_proposal)
        return row
