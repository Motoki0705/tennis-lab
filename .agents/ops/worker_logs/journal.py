"""Private per-turn storage. Publication is never inferred from a process exit."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PUBLIC_ERRORS = frozenset(
    [
        "absolute_path",
        "ambiguous_encoding",
        "base_not_ancestor",
        "closed_unmerged",
        "committed_content_changed",
        "control_character",
        "credential",
        "duplicate_json_key",
        "empty_text",
        "empty_worker_instruction",
        "final_not_ready",
        "git_failed",
        "github_failed",
        "github_invalid_response",
        "github_pagination",
        "input_capture_failed",
        "instruction_unavailable",
        "invalid_error_code",
        "invalid_json_object",
        "invalid_log_reference",
        "invalid_public_key",
        "invalid_repository_layout",
        "journal_identity_changed",
        "journal_invalid",
        "journal_key",
        "journal_pr",
        "journal_source",
        "journal_stage",
        "journal_state",
        "journal_turn",
        "journal_unavailable",
        "journal_version",
        "log_operation_failed",
        "log_owner_mismatch",
        "log_owner_unavailable",
        "main_content_changed",
        "merge_conflict",
        "merge_rejected",
        "merge_response_uncertain",
        "merge_unconfirmed",
        "missing_final",
        "multiple_log_prs",
        "no_captured_turn",
        "pr_creation_uncertain",
        "pr_identity_changed",
        "prepared_content_changed",
        "private_identifier",
        "private_storage_symlink",
        "private_value",
        "public_key_missing",
        "publication_budget_exhausted",
        "publication_failed",
        "publication_identity_changed",
        "receipt_unavailable",
        "receipt_unverifiable",
        "received_final_changed",
        "record_already_exists",
        "record_artifact",
        "record_decision",
        "record_digest",
        "record_files",
        "record_instruction",
        "record_issue",
        "record_key",
        "record_phase",
        "record_repository",
        "record_runtime",
        "record_sanitization",
        "record_schema",
        "record_source",
        "record_time",
        "record_turn",
        "record_version",
        "record_worker",
        "reference_unavailable",
        "remote_head_changed",
        "repository_changed",
        "repository_unavailable",
        "runner_contract_changed",
        "runner_evidence_unavailable",
        "runner_not_ended",
        "runner_not_started",
        "runner_settings_changed",
        "runner_time_unavailable",
        "runtime_changed",
        "runtime_reference_unavailable",
        "sent_prompt_changed",
        "source_changed",
        "standard_unverifiable",
        "unexpected_commit_parent",
        "unsafe_diff",
        "unsafe_file_type",
        "unsafe_reference",
        "unsafe_url",
        "worker_failed",
        "worker_head_unavailable",
        "worktree_changed",
        "worktree_dirty",
        "worktree_symlink",
    ]
)


class PublicationError(ValueError):
    """Only a stable public code may cross the publisher boundary."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        super().__init__(code if code in PUBLIC_ERRORS else "publication_failed")
        self.detail = detail if code in PUBLIC_ERRORS else detail or code


def require(condition: bool, code: str, detail: str | None = None) -> None:
    if not condition:
        raise PublicationError(code, detail)


def failure_diagnostic(exc: Exception) -> str:
    """Summarize the failure without persisting exception messages or arguments."""
    if isinstance(exc, OSError):
        number = exc.errno
        reason = errno.errorcode.get(number) if type(number) is int else None
        reason = reason or "unknown errno"
        summary = f"System operation failed ({reason})"
    elif isinstance(exc, UnicodeError):
        summary = "Publication text could not be encoded or decoded"
    elif isinstance(exc, KeyError):
        summary = "Required publication data was missing"
    elif isinstance(exc, (TypeError, AttributeError)):
        summary = "Unexpected publication data type"
    elif isinstance(exc, ValueError):
        summary = "Invalid publication data or state"
    else:
        summary = "Unexpected publication failure"
    return f"{type(exc).__name__}: {summary}"


def unavailable_reason(exc: Exception) -> str:
    if isinstance(exc, PermissionError):
        return "journal_access_denied"
    if isinstance(exc, FileNotFoundError):
        return "journal_not_found"
    if isinstance(exc, OSError):
        return "journal_read_failed"
    if isinstance(exc, PublicationError):
        code = str(exc)
        if code == "journal_unavailable":
            return "journal_read_failed"
        # read() preserves its public error code while distinguishing IO failures.
        if code == "journal_invalid" and exc.detail in (
            "journal_access_denied",
            "journal_not_found",
            "journal_read_failed",
        ):
            return exc.detail
        return code
    return "journal_invalid"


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
    from parent import metrics

    private_directory(path.parent)
    fd = os.open(
        path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "a") as stream:
        with metrics.timed("lock.wait"):
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def read(path: Path) -> dict[str, Any]:
    try:
        mode = path.lstat().st_mode
        require(not stat.S_ISLNK(mode), "private_storage_symlink")
        require(stat.S_ISREG(mode), "journal_invalid", "journal_read_failed")
        raw = path.read_bytes()
    except OSError as exc:
        raise PublicationError("journal_invalid", unavailable_reason(exc)) from None
    try:
        row = decode(raw)
        require(
            type(row.get("version")) is int and row["version"] == 1, "journal_version"
        )
        require(isinstance(row.get("source"), dict), "journal_source")
        require(
            row.get("state")
            in {
                "captured",
                "ready",
                "pending",
                "merged",
                "blocked",
                "worker_failed",
                "missing_final",
                "legacy",
            },
            "journal_state",
        )
        if row["state"] in {"ready", "pending", "merged"}:
            require(
                isinstance(row.get("files"), dict)
                and set(row["files"]) == {"instruction.md", "final.md", "meta.json"}
                and isinstance(row.get("receipt"), dict),
                "journal_source",
            )
        if row["state"] == "merged":
            require(
                row.get("stage") == "merged"
                and type(row.get("pr_number")) is int
                and row["pr_number"] > 0,
                "journal_pr",
            )
            require(
                all(
                    isinstance(row.get(k), str)
                    and re.fullmatch(r"[a-f0-9]{40}", row[k])
                    for k in ("base", "head", "merge_commit", "main_observed")
                ),
                "journal_source",
            )
        return row
    except (ValueError, KeyError, TypeError):
        raise PublicationError("journal_invalid") from None


def fail(path: Path, row: dict[str, Any], code: str, *, state: str = "blocked") -> None:
    require(code in PUBLIC_ERRORS, "invalid_error_code")
    row.update(state=state, error=code)
    atomic(path, row)


def unstarted(row: dict[str, Any]) -> bool:
    if row.get("stage") != "not_started" and row.get("error") != "runner_not_started":
        return False
    directory = row["source"].get("run_directory")
    require(
        row.get("state") == "worker_failed"
        and row.get("stage") == "not_started"
        and row.get("error") == "runner_not_started"
        and isinstance(directory, str)
        and Path(directory).is_absolute()
        and row.keys().isdisjoint(
            {
                "receipt",
                "files",
                "base",
                "head",
                "branch",
                "pr_number",
                "publication_batch",
                "merge_commit",
                "main_observed",
                "merge_http_status",
            }
        ),
        "journal_invalid",
    )
    return True


def retryable_rejection(row: dict[str, Any]) -> bool:
    return bool(
        row["state"] == "blocked"
        and row.get("stage") == "merge_rejected"
        and row.get("merge_http_status") == 405
        and row.get("error") == "merge_conflict"
        and row.get("merge_attempted") is False
        and "files" in row
    )


def retry_action(row: dict[str, Any]) -> str | None:
    if row["state"] == "blocked" and not retryable_rejection(row):
        return "After fixing the failure, rerun publish-worker-log with --child and --retry."
    return None


def view(row: dict[str, Any]) -> dict[str, Any]:
    unstarted(row)
    source = row["source"]
    require(
        type(source.get("sequence")) is int and source["sequence"] > 0, "journal_turn"
    )
    key = source.get("public_key")
    require(
        isinstance(key, str) and bool(re.fullmatch(r"[a-f0-9]{32}", key)), "journal_key"
    )
    code = row.get("error")
    require(code is None or code in PUBLIC_ERRORS, "invalid_error_code")
    number = row.get("pr_number")
    require(number is None or type(number) is int and number > 0, "journal_pr")
    require(
        row.get("stage")
        in {
            None,
            "awaiting_final",
            "not_started",
            "receipt_verified",
            "committed",
            "pushed",
            "pr_create",
            "pr_open",
            "mergeability_pending",
            "merge_attempted",
            "merge_rejected",
            "merged",
        },
        "journal_stage",
    )
    result = {
        "delegation_key": "d-" + key,
        "sequence": source["sequence"],
        "state": row["state"],
        "stage": row.get("stage"),
        "error": code,
        "pr": number,
        "saved_to_main": row["state"] == "merged",
    }
    action = retry_action(row)
    if action is not None:
        result["next_action"] = action
    if "publication_batch" in row:
        result["batch_first_turn"] = row["publication_batch"]
    if "merge_http_status" in row:
        require(
            type(row["merge_http_status"]) is int
            and 100 <= row["merge_http_status"] <= 599,
            "journal_invalid",
        )
        result["merge_http_status"] = row["merge_http_status"]
    if "files" in row:
        from .schema import sanitization

        result["sanitization"] = sanitization(
            decode(row["files"]["meta.json"])["sanitization"]
        )
    return result
