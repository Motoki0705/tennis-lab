"""Conditional Actions reads and bounded incremental collection for main push CI."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from issues.polling import rate_limit
from issues.transport import HTTPClient

from . import classify
from .collect import FAILED, collect_attempt, job_log, validate_status
from .github import FetchError, GitHub, positive_int, required, sha
from .incidents import utc
from .watch_store import WatchStore


class WatchGitHub(GitHub):
    """Share the HTTP transport and rate policy. Only the watch owns this cache."""

    def __init__(self, repo: str, store: WatchStore, cwd: Path) -> None:
        super().__init__(repo, store, cwd)
        self.watch_store = store
        self.http = HTTPClient()
        self.download_timeout = 12

    def _credential(self, endpoint: str) -> str:
        if not endpoint.startswith(self.prefix + "/"):
            raise ValueError("endpoint is outside the configured repository")
        try:
            _, credential = self.http.cache_key(endpoint)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise FetchError(endpoint, self.http.redact(str(exc))) from exc
        return str(credential)

    def _throttle(self, endpoint: str, credential: str, now: float) -> dict[str, Any]:
        throttle = self.watch_store.get("throttle", credential) or {}
        if now < throttle.get("resume_at", 0):
            raise FetchError(endpoint, f"rate limit until {throttle['resume_at']}")
        return throttle

    def download(self, endpoint: str) -> bytes:
        self._throttle(endpoint, self._credential(endpoint), time.time())
        return super().download(endpoint)

    def json(self, endpoint: str) -> tuple[Any, dict[str, str]]:
        store = self.watch_store
        now = time.time()
        credential = self._credential(endpoint)
        throttle = self._throttle(endpoint, credential, now)
        key = f"{credential}:{endpoint}"
        # Immutable attempt/job/commit pages are reused by their journal
        # entries. Revalidate the main ref and mutable feed across invocations.
        mutable = (
            endpoint.endswith("/git/ref/heads/main")
            or ("/actions/workflows/" in endpoint and "/runs?" in endpoint)
            or "/artifacts?" in endpoint
        )
        cached = store.get("etag", key) if mutable else None
        try:
            reply = self.http.request_response(
                "GET",
                endpoint,
                headers={"If-None-Match": cached["etag"]} if cached else {},
            )
            if reply.error:
                raise ValueError(reply.error)
            limit = rate_limit(
                reply,
                now=now,
                secondary_attempt=throttle.get("secondary_attempt", 0) + 1,
            )
            if limit is not None:
                with store.db:
                    store.put(
                        "throttle",
                        credential,
                        {
                            "resume_at": limit.resume_at,
                            "secondary_attempt": limit.secondary_attempt,
                        },
                    )
                raise ValueError(f"{limit.kind} rate limit until {limit.resume_at}")
            if reply.status == 304 and cached is not None:
                if throttle:
                    with store.db:
                        store.remove("throttle", credential)
                return json.loads(store.object(cached["source"]["object"])), cached[
                    "source"
                ]
            if reply.status != 200:
                raise ValueError(reply.http_error())
            body = self.http.redact_json(reply.body)
            value = json.loads(body)
            source = {"endpoint": endpoint, "object": store.put_object(body)}
            with store.db:
                etag = reply.headers.get("etag")
                if mutable and etag:
                    store.put("etag", key, {"etag": etag, "source": source})
                elif cached is not None:
                    store.remove("etag", key)
                if throttle:
                    store.remove("throttle", credential)
            return value, source
        except (ValueError, subprocess.TimeoutExpired) as exc:
            raise FetchError(endpoint, self.http.redact(str(exc))) from exc


def _attempt(
    api: GitHub,
    workflow: str,
    row: dict[str, Any],
    attempt: int,
    now: datetime,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    result: dict[str, Any] = {
        "workflow": workflow,
        "runs": [],
        "failures": [],
        "errors": [],
    }
    collect_attempt(api, row["head_sha"], result, row, attempt, completed_only=True)
    run = result["runs"][0]
    conclusion = run["conclusion"]
    failures = classify.occurrences(
        {"sha": row["head_sha"], "fact": {"workflows": [result]}}
    )
    log_errors = {
        error["endpoint"].split("/")[-2]: {**error, "checked_at": now.isoformat()}
        for error in result["errors"]
    }
    state = (
        "failure"
        if conclusion in FAILED
        else "success"
        if conclusion == "success"
        else "unknown"
    )
    reason = None
    if state == "unknown":
        reason = conclusion
        if conclusion == "cancelled" and not any(job["steps"] for job in run["jobs"]):
            reason = "cancelled_before_start"
    return {
        "sha": row["head_sha"],
        "workflow": workflow,
        "run_id": run["run_id"],
        "attempt": run["attempt"],
        "url": run["url"],
        "source": run["source"],
        "state": state,
        "reason": "job_logs_unavailable" if log_errors else reason,
        "completed_at": utc(run["updated_at"]).isoformat(),
        "observed_at": now.isoformat(),
        "jobs": [
            {
                key: job[key]
                for key in ("id", "name", "conclusion", "source", "steps", "url")
            }
            for job in run["jobs"]
        ],
        "failures": [
            failure
            for failure in failures
            if state == "failure" and str(failure["job_id"]) not in log_errors
        ],
        "log_errors": log_errors,
    }, result["errors"]


def _inspect_run(
    api: WatchGitHub,
    workflow: str,
    row: dict[str, Any],
    now: datetime,
    *,
    retry: bool = False,
) -> list[dict[str, str]]:
    store = api.watch_store
    errors: list[dict[str, str]] = []
    latest = positive_int(row["run_attempt"])
    for number in range(1, latest + 1):
        key = f"{row['id']}/{number}"
        if (existing := store.get("attempt", key)) is not None:
            if (existing["sha"], existing["workflow"]) != (row["head_sha"], workflow):
                raise ValueError("recorded run identity changed")
            continue
        pending = store.get("pending", key)
        if (
            not retry
            and pending
            and pending["reason"] == "attempt_evidence_unavailable"
        ):
            continue
        reason = row["status"]
        if number < latest or reason == "completed":
            endpoint = f"{api.prefix}/actions/runs/{row['id']}/attempts/{number}"
            try:
                fact, problems = _attempt(api, workflow, row, number, now)
            except FetchError as exc:
                errors.append(exc.record())
            except (ValueError, TypeError, KeyError) as exc:
                errors.append(FetchError(endpoint, str(exc)).record())
            else:
                errors.extend(problems)
                with store.db:
                    store.put("attempt", key, fact)
                    store.remove("pending", key)
                continue
            reason = "attempt_evidence_unavailable"
        with store.db:
            store.put(
                "pending",
                key,
                {
                    "workflow": workflow,
                    "listing": row,
                    "attempt": number,
                    "reason": reason,
                    "checked_at": now.isoformat(),
                },
            )
    return errors


def _eligible(row: dict[str, Any], workflow: str, positions: dict[str, int]) -> bool:
    required(row, "id", "head_sha", "head_branch", "event", "path", "run_attempt")
    if (
        row["head_branch"] != "main"
        or row["event"] != "push"
        or sha(row["head_sha"]) not in positions
    ):
        return False
    if row["path"].split("@", 1)[0] != f".github/workflows/{workflow}":
        raise ValueError("workflow path mismatch")
    required(row, "status", "conclusion", "created_at", "html_url")
    validate_status(row)
    positive_int(row["id"])
    positive_int(row["run_attempt"])
    return True


def scan(
    api: WatchGitHub,
    workflow: str,
    commits: list[dict[str, Any]],
    now: datetime,
) -> list[dict[str, str]]:
    store = api.watch_store
    positions = {commit["sha"]: index for index, commit in enumerate(commits)}
    path = f"actions/workflows/{workflow}/runs"
    errors: list[dict[str, str]] = []
    floor = (now - timedelta(days=1)).date()
    previous = store.get("scan", workflow)
    backfill = (
        date.fromisoformat(previous["backfill_day"])
        if previous and "backfill_day" in previous
        else min(utc(row["committed_at"]).date() for row in commits)
    )
    # Read the recent feed even when a historical query or a particular attempt
    # is broken. One bounded UTC day per poll fills in bootstrap and downtime.
    windows = [(f">={floor}", False)]
    if backfill < floor:
        windows.append((backfill.isoformat(), True))
    for created, historical in windows:
        try:
            rows, _ = api.pages(
                path, "workflow_runs", branch="main", event="push", created=created
            )
            visible = [row for row in rows if _eligible(row, workflow, positions)]
            for row in sorted(
                visible, key=lambda row: positions[row["head_sha"]], reverse=True
            ):
                errors.extend(_inspect_run(api, workflow, row, now))
        except FetchError as exc:
            errors.append(exc.record())
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(FetchError(f"{api.prefix}/{path}", str(exc)).record())
        else:
            if historical:
                backfill += timedelta(days=1)
    with store.db:
        store.put("scan", workflow, {"backfill_day": backfill.isoformat()})
    return errors


def retry_pending(
    api: WatchGitHub, commits: list[dict[str, Any]], now: datetime
) -> list[dict[str, str]]:
    store = api.watch_store
    errors: list[dict[str, str]] = []
    positions = {commit["sha"]: index for index, commit in enumerate(commits)}
    checked_at = now.isoformat()
    pending = sorted(
        store.rows("pending").items(), key=lambda item: item[1]["checked_at"]
    )
    retrying_runs: set[int] = set()
    for key, saved in pending:
        hint = saved["listing"]
        run_id = hint["id"]
        if saved["checked_at"] == checked_at or run_id in retrying_runs:
            continue
        retrying_runs.add(run_id)
        endpoint = f"{api.prefix}/actions/runs/{run_id}"
        try:
            row, _ = api.json(endpoint)
            if (
                row["id"] != run_id
                or row["head_sha"] != hint["head_sha"]
                or not _eligible(row, saved["workflow"], positions)
                or row["run_attempt"] < saved["attempt"]
            ):
                raise ValueError("pending run identity or attempt changed")
            errors.extend(_inspect_run(api, saved["workflow"], row, now, retry=True))
        except FetchError as exc:
            errors.append(exc.record())
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(FetchError(endpoint, str(exc)).record())
        still_pending = store.get("pending", key)
        if still_pending and still_pending["checked_at"] != checked_at:
            with store.db:
                store.put("pending", key, {**still_pending, "checked_at": checked_at})
        if len(retrying_runs) == 2:
            break

    attempts = store.rows("attempt")
    logs = sorted(
        (error["checked_at"], key, int(job_id))
        for key, attempt in attempts.items()
        for job_id, error in attempt.get("log_errors", {}).items()
        if error["checked_at"] != checked_at
    )
    for _, key, job_id in logs[:3]:
        attempt = attempts[key]
        job = next(job for job in attempt["jobs"] if job["id"] == job_id)
        try:
            log, source = job_log(api, job_id)
        except FetchError as exc:
            errors.append(exc.record())
            attempt["log_errors"][str(job_id)] = {
                **exc.record(),
                "checked_at": checked_at,
            }
        else:
            attempt["failures"].extend(
                {
                    **failure,
                    **{field: attempt[field] for field in ("sha", "run_id", "attempt")},
                    "job_id": job_id,
                    "job_url": job["url"],
                    "job_conclusion": job["conclusion"],
                }
                for failure in classify.signatures(
                    attempt["workflow"], job, log, source
                )
            )
            del attempt["log_errors"][str(job_id)]
            if not attempt["log_errors"]:
                attempt["reason"] = None
        with store.db:
            store.put("attempt", key, attempt)
    return errors
