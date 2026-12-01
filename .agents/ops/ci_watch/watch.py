"""Main push observation, durable incident journal, and one-shot watch entry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from parent.policy import closing_issues

from . import incidents
from .collect import discover, job_log
from .github import FetchError, positive_int, required
from .notify import notify
from .watch_source import WatchGitHub, scan
from .watch_store import WatchStore

WORKFLOWS = ("ci.yml", "knowledge.yml")


def _candidates(
    api: WatchGitHub,
    store: WatchStore,
    repo: str,
    shas: list[str],
) -> list[dict[str, Any]]:
    candidates: dict[int, dict[str, Any]] = {}
    for sha in shas:
        lookup = store.get("merge", sha)
        if lookup is None:
            endpoint = f"{api.prefix}/commits/{sha}/pulls?per_page=100"
            rows, source = api.json(endpoint)
            if not isinstance(rows, list) or len(rows) >= 100:
                raise FetchError(
                    endpoint, "invalid or truncated commit PR associations"
                )
            prs = []
            for row in rows:
                required(row, "merged_at", "merge_commit_sha", "base")
                if (
                    row["merged_at"]
                    and row["merge_commit_sha"] == sha
                    and row["base"]["ref"] == "main"
                    and row["base"]["repo"]["full_name"].casefold() == repo.casefold()
                ):
                    prs.append(
                        {
                            "number": positive_int(row["number"]),
                            "sha": sha,
                            "issues": sorted(closing_issues(row["body"] or "", repo)),
                            "branch": row["head"]["ref"],
                            "source": source,
                        }
                    )
            lookup = {"prs": prs}
            with store.db:
                store.put("merge", sha, lookup)
        for pr in lookup["prs"]:
            candidates[pr["number"]] = pr
    return list(candidates.values())


def _pass_evidence(
    api: WatchGitHub,
    store: WatchStore,
    job: dict[str, Any],
) -> dict[str, Any]:
    key = str(job["id"])
    if (cached := store.get("pytest_passes", key)) is not None:
        return cached
    log, source = job_log(api, job["id"])
    result = {"nodes": incidents.pytest_passes(log), "source": source}
    with store.db:
        store.put("pytest_passes", key, result)
    return result


def _save_notice(
    api: WatchGitHub,
    store: WatchStore,
    repo: str,
    incident: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    if "notification_at" not in incident:
        try:
            candidates = _candidates(api, store, repo, incident["candidate_shas"])
        except FetchError as exc:
            errors.append(exc.record())
            return
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            errors.append(FetchError(f"{api.prefix}/commits", str(exc)).record())
            return
        incident.update(
            candidates=candidates,
            candidate_reason=(
                "no_prior_success"
                if incident["baseline_sha"] is None
                else "no_linked_merge_pr"
                if not candidates
                else None
            ),
            notification_at=datetime.now(UTC).isoformat(),
        )
        with store.db:
            store.put("incident", incident["id"], incident)


def _failure_record(
    failure: Mapping[str, Any], attempt: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        **{
            field: failure[field]
            for field in (
                "workflow",
                "signature",
                "test_id",
                "job",
                "job_id",
                "job_url",
                "failed_steps",
                "sha",
                "run_id",
                "attempt",
            )
        },
        "run_url": attempt["url"],
        "completed_at": attempt["completed_at"],
        "evidence": [
            {"source": row["source"], "line": row["line"], "kind": row["kind"]}
            for row in failure["evidence"]
        ],
    }


def _observations(
    api: WatchGitHub,
    store: WatchStore,
    commits: list[dict[str, Any]],
    repo: str,
    errors: list[dict[str, str]],
) -> list[str]:
    order = {commit["sha"]: index for index, commit in enumerate(commits)}
    records = store.rows("incident")
    opened = []
    by_signature: dict[str, list[str]] = defaultdict(list)
    for identifier, record in records.items():
        by_signature[record["signature"]].append(identifier)
    attempts = store.rows("attempt")
    timeline = sorted(
        attempts.items(),
        key=lambda pair: (
            order[pair[1]["sha"]],
            pair[1]["completed_at"],
            pair[1]["run_id"],
            pair[1]["attempt"],
        ),
    )
    latest: dict[int, int] = defaultdict(int)
    for _, row in timeline:
        latest[row["run_id"]] = max(latest[row["run_id"]], row["attempt"])
    for workflow in WORKFLOWS:
        scan_state = store.get("scan", workflow)
        if scan_state:
            for row in scan_state["pending"].values():
                latest[row["run_id"]] = max(latest[row["run_id"]], row["attempt"])
    checked = set()
    for key, attempt in timeline:
        if not attempt["processed"]:
            changed: dict[str, dict[str, Any]] = {}
            for occurrence in attempt["failures"]:
                failure = _failure_record(occurrence, attempt)
                signature = failure["signature"]
                baseline, candidate_shas = incidents.candidate_range(
                    commits,
                    order,
                    attempts.values(),
                    failure,
                )
                record = incidents.record_failure(
                    [records[i] for i in by_signature[signature]],
                    failure,
                    order,
                    baseline,
                    candidate_shas,
                    attempt["observed_at"],
                )
                identifier = record["id"]
                if identifier not in records:
                    by_signature[signature].append(identifier)
                    opened.append(identifier)
                records[identifier] = changed[identifier] = record
            with store.db:
                for identifier, record in changed.items():
                    store.put("incident", identifier, record)
                store.put("attempt", key, {**attempt, "processed": True})
            for record in changed.values():
                if record["id"] not in checked:
                    _save_notice(api, store, repo, record, errors)
                    checked.add(record["id"])
        if attempt["attempt"] != latest[attempt["run_id"]]:
            continue
        for identifier, record in records.items():
            if record["recovery"] is not None:
                continue
            passes = {}
            failure = record["occurrences"][0]
            if failure["test_id"] is not None:
                for job in incidents.recovery_jobs(record, attempt, order):
                    try:
                        passes[job["id"]] = _pass_evidence(api, store, job)
                    except FetchError as exc:
                        errors.append(exc.record())
            proof = incidents.recovery(record, attempt, order, passes)
            if proof is not None:
                record["recovery"] = {
                    **proof,
                    "recorded_at": datetime.now(UTC).isoformat(),
                }
                with store.db:
                    store.put("incident", identifier, record)
    for record in records.values():
        if record["id"] not in checked:
            _save_notice(api, store, repo, record, errors)
    return opened


def watch(
    api: WatchGitHub,
    config: dict[str, Any],
    now: datetime,
    env: Mapping[str, str],
    *,
    detect_only: bool,
) -> dict[str, Any]:
    store = api.watch_store
    errors: list[dict[str, str]] = []
    opened: list[str] = []
    head = None
    try:
        head, discovered = discover(api, config, store.commits())
        store.discover(discovered, now.isoformat())
        commits = store.commits()
        for workflow in WORKFLOWS:
            errors.extend(scan(api, store, workflow, commits, now))
        opened = _observations(api, store, commits, config["repository"], errors)
    except FetchError as exc:
        errors.append(exc.record())
    records = store.rows("incident")
    if not detect_only:
        for record in records.values():
            if "notification_at" in record:
                notify(env, store, config["repository"], record)
    result = {
        "schema_version": 1,
        "checked_at": now.isoformat(),
        "head_sha": head,
        "opened": opened,
        "active": sum(row["recovery"] is None for row in records.values()),
        "pending_delivery": [
            {
                "id": row["id"],
                "reason": row.get("delivery", {}).get("reason")
                or (
                    "candidate_lookup_pending"
                    if "notification_at" not in row
                    else "detect_only"
                    if "delivery" not in row
                    else None
                ),
                "targets": [
                    {"parent": target["parent"], "state": target["state"]}
                    for target in row.get("delivery", {}).get("targets", [])
                    if target["state"] not in {"notified", "awaiting_hook"}
                ],
            }
            for row in records.values()
            if not row.get("delivery", {}).get("targets")
            or any(
                target["state"] not in {"notified", "awaiting_hook"}
                for target in row["delivery"]["targets"]
            )
        ],
        "errors": list(
            {(row["endpoint"], row["reason"]): row for row in errors}.values()
        ),
    }
    with store.db:
        store.put("watch", "last_poll", result)
    return result


def status(
    store: WatchStore,
    sha: str | None,
    incident_id: str | None,
) -> dict[str, Any]:
    config = store.config()
    if config.get("mode") != "main-watch":
        raise ValueError("state is not configured for main watch")
    attempts = list(store.rows("attempt").values())
    records = store.rows("incident")
    if incident_id and incident_id not in records:
        raise ValueError("unknown main CI incident")
    commits = store.commits()
    if sha and sha not in {commit["sha"] for commit in commits}:
        raise ValueError("SHA is outside the recorded main range")
    by_commit: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in attempts:
        by_commit[row["sha"], row["workflow"]].append(
            {
                key: row[key]
                for key in (
                    "state",
                    "reason",
                    "run_id",
                    "attempt",
                    "url",
                    "completed_at",
                    "observed_at",
                )
            }
        )
    for workflow in WORKFLOWS:
        scan_state = store.get("scan", workflow)
        if scan_state:
            for row in scan_state["pending"].values():
                by_commit[row["sha"], workflow].append({**row, "state": "unknown"})
    return {
        "schema_version": 1,
        "config": config,
        "last_poll": store.get("watch", "last_poll"),
        "commits": []
        if incident_id
        else [
            {
                "sha": commit["sha"],
                "parent_sha": commit["parent_sha"],
                "workflows": {
                    workflow: sorted(
                        by_commit[commit["sha"], workflow],
                        key=lambda row: (row["run_id"], row["attempt"]),
                    )
                    or [{"state": "unknown", "reason": "no_push_run_observed"}]
                    for workflow in WORKFLOWS
                },
            }
            for commit in commits
            if sha is None or commit["sha"] == sha
        ],
        "incidents": [
            {
                **row,
                "delivery": {
                    **row.get("delivery", {}),
                    "targets": [
                        {key: value for key, value in target.items() if key != "owner"}
                        for target in row.get("delivery", {}).get("targets", [])
                    ],
                },
            }
            for identifier, row in records.items()
            if (incident_id is None or incident_id == identifier)
            and (sha is None or any(occ["sha"] == sha for occ in row["occurrences"]))
        ],
    }
