"""Conditional Actions reads and bounded incremental collection for main push CI."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from issues.polling import rate_limit
from issues.transport import HTTPClient

from . import classify
from .collect import FAILED, collect_attempt, validate_status
from .github import FetchError, GitHub, positive_int, required, sha
from .incidents import utc
from .watch_store import WatchStore


class WatchGitHub(GitHub):
    """Share the HTTP transport and rate policy. Only the watch owns this cache."""

    def __init__(self, repo: str, store: WatchStore, cwd: Path) -> None:
        super().__init__(repo, store, cwd)
        self.watch_store = store
        self.http = HTTPClient()

    def json(self, endpoint: str) -> tuple[Any, dict[str, str]]:
        if not endpoint.startswith(self.prefix + "/"):
            raise ValueError("endpoint is outside the configured repository")
        try:
            _, credential = self.http.cache_key(endpoint)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise FetchError(endpoint, self.http.redact(str(exc))) from exc
        return self._json(endpoint, credential)

    def _json(self, endpoint: str, credential: str) -> tuple[Any, dict[str, str]]:
        store = self.watch_store
        now = time.time()
        throttle = store.get("throttle", credential) or {}
        if now < throttle.get("resume_at", 0):
            raise FetchError(endpoint, f"rate limit until {throttle['resume_at']}")
        key = f"{credential}:{endpoint}"
        # Immutable attempt/job/commit pages are reused by their journal
        # entries. Revalidate the main ref and mutable feed across invocations.
        mutable = endpoint.endswith("/git/ref/heads/main") or (
            "/actions/workflows/" in endpoint and "/runs?" in endpoint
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
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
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
    if result["errors"]:
        return None, result["errors"]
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
        "reason": reason,
        "completed_at": utc(run["updated_at"]).isoformat(),
        "observed_at": now.isoformat(),
        "jobs": [
            {key: job[key] for key in ("id", "name", "conclusion", "source", "steps")}
            for job in run["jobs"]
        ],
        "failures": failures if state == "failure" else [],
        "processed": False,
    }, []


def scan(
    api: GitHub,
    store: WatchStore,
    workflow: str,
    commits: list[dict[str, Any]],
    now: datetime,
) -> list[dict[str, str]]:
    positions = {commit["sha"]: index for index, commit in enumerate(commits)}
    endpoint = f"{api.prefix}/actions/workflows/{workflow}/runs"
    errors: list[dict[str, str]] = []
    # Use a day boundary so conditional requests can reuse the same URL.
    # The last successful scan (and oldest pending run) also protect downtime.
    floor = (now - timedelta(days=1)).date().isoformat()
    previous = store.get("scan", workflow)
    anchor = min(commit["committed_at"] for commit in commits)
    since = min(
        floor, previous["since"] if previous else utc(anchor).date().isoformat()
    )
    next_since = now.date().isoformat()
    pending: dict[str, dict[str, Any]] = {}
    try:
        rows, _ = api.pages(
            f"actions/workflows/{workflow}/runs",
            "workflow_runs",
            branch="main",
            event="push",
            created=f">={since}",
        )
        eligible = []
        for row in rows:
            required(
                row, "id", "head_sha", "head_branch", "event", "path", "run_attempt"
            )
            if row["head_branch"] != "main" or row["event"] != "push":
                continue
            if sha(row["head_sha"]) not in positions:
                continue
            if row["path"].split("@", 1)[0] != f".github/workflows/{workflow}":
                raise ValueError("workflow path mismatch")
            required(row, "status", "conclusion", "created_at", "html_url")
            validate_status(row)
            positive_int(row["run_attempt"])
            eligible.append(row)
        for row in sorted(eligible, key=lambda row: positions[row["head_sha"]]):
            latest = row["run_attempt"]
            if row["status"] != "completed":
                next_since = min(next_since, utc(row["created_at"]).date().isoformat())
                pending[str(row["id"])] = {
                    "sha": row["head_sha"],
                    "run_id": row["id"],
                    "attempt": latest,
                    "reason": row["status"],
                    "url": row["html_url"],
                }
                latest -= 1
            for number in range(1, latest + 1):
                key = f"{row['id']}/{number}"
                existing = store.get("attempt", key)
                if existing is not None:
                    if (existing["sha"], existing["workflow"]) != (
                        row["head_sha"],
                        workflow,
                    ):
                        raise ValueError("recorded run identity changed")
                    continue
                start_errors = len(errors)
                try:
                    fact, problems = _attempt(api, workflow, row, number, now)
                    errors.extend(problems)
                    if fact is not None:
                        with store.db:
                            store.put("attempt", key, fact)
                except FetchError as exc:
                    errors.append(exc.record())
                except (ValueError, KeyError, TypeError) as exc:
                    errors.append(
                        FetchError(
                            f"{api.prefix}/actions/runs/{row['id']}/attempts/{number}",
                            str(exc),
                        ).record()
                    )
                if (
                    len(errors) > start_errors
                    and number == latest
                    and row["status"] == "completed"
                ):
                    pending[str(row["id"])] = {
                        "sha": row["head_sha"],
                        "run_id": row["id"],
                        "attempt": latest,
                        "reason": "attempt_evidence_unavailable",
                        "url": row["html_url"],
                    }
    except FetchError as exc:
        return [exc.record()]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return [*errors, FetchError(endpoint, str(exc)).record()]
    with store.db:
        store.put(
            "scan",
            workflow,
            {"since": since if errors else next_since, "pending": pending},
        )
    return errors
