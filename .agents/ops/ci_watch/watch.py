"""Main push observation, durable incident journal, and one-shot watch entry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from itertools import groupby
from typing import Any

from parent.policy import closing_issues

from . import incidents
from .collect import discover
from .github import FetchError, positive_int, required
from .notify import SEND_KEY_VERSION, associated_notices, delivery_view, notify
from .watch_evidence import RecoveryEvidence
from .watch_source import WatchGitHub, retry_pending, scan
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
        "scope": incidents.failure_scope(failure),
        "run_url": attempt["url"],
        "completed_at": attempt["completed_at"],
        "evidence": [
            {"source": row["source"], "line": row["line"], "kind": row["kind"]}
            for row in failure["evidence"]
        ],
    }


def _project(
    api: WatchGitHub,
    commits: list[dict[str, Any]],
    now: datetime,
    errors: list[dict[str, str]],
) -> dict[str, dict[str, Any]]:
    store = api.watch_store
    order = {commit["sha"]: index for index, commit in enumerate(commits)}
    attempts = list(store.rows("attempt").values())
    timeline = sorted(
        attempts,
        key=lambda row: (
            order[row["sha"]],
            row["completed_at"],
            row["run_id"],
            row["attempt"],
        ),
    )
    latest: dict[int, int] = defaultdict(int)
    for run_id, number in [(row["run_id"], row["attempt"]) for row in timeline] + [
        (row["listing"]["id"], row["attempt"]) for row in store.rows("pending").values()
    ]:
        latest[run_id] = max(latest[run_id], number)
    evidence = RecoveryEvidence(api, now, errors)
    records: dict[str, dict[str, Any]] = {}
    active: dict[str, dict[str, Any]] = {}
    for _, by_sha in groupby(timeline, key=lambda attempt: attempt["sha"]):
        completed = list(by_sha)
        # A pass at this SHA only closes episodes whose failures are on earlier SHAs.
        for attempt in completed:
            for occurrence in sorted(attempt["failures"], key=incidents.occurrence_key):
                signature = incidents.signature(occurrence)
                failure = _failure_record(occurrence, attempt)
                record = active.get(signature)
                if record is None:
                    baseline, candidate_shas = incidents.candidate_range(
                        commits,
                        order,
                        attempts,
                        failure,
                    )
                    record = incidents.episode(
                        failure,
                        signature,
                        baseline,
                        candidate_shas,
                        attempt["observed_at"],
                    )
                    record["position"] = order[failure["sha"]]
                    active[signature] = records[record["id"]] = record
                else:
                    record["occurrences"].append(failure)
        for attempt in completed:
            if attempt["attempt"] != latest[attempt["run_id"]]:
                continue
            for signature, record in list(active.items()):
                proof = incidents.recovery(record, attempt, order, {})
                if proof is None and record["occurrences"][0]["test_id"] is not None:
                    for job in incidents.recovery_jobs(record, attempt, order):
                        if (observed := evidence.job(attempt, job)) is not None:
                            proof = incidents.recovery(
                                record, attempt, order, {job["id"]: observed}
                            )
                            if proof is not None:
                                break
                if proof is not None:
                    record["recovery"] = proof
                    del active[signature]
    return records


def _save_projection(
    api: WatchGitHub,
    repo: str,
    projected: dict[str, dict[str, Any]],
    now: datetime,
    errors: list[dict[str, str]],
) -> list[str]:
    store = api.watch_store
    previous = store.rows("incident")
    notices = store.rows("notice")
    recorded = set(notices)
    opened = []
    for identifier, row in previous.items():
        if (
            identifier not in notices
            and "notice_ids" not in row
            and "notification_at" in row
        ):
            # Early watch snapshots stored delivery alongside the incident.
            notices[identifier] = {
                key: row[key]
                for key in ("id", "notification_at", "delivery")
                if key in row
            }
    for identifier, record in projected.items():
        recovered = record["recovery"]
        earlier = previous.get(identifier, {}).get("recovery")
        if recovered:
            recovered["recorded_at"] = (
                earlier["recorded_at"]
                if earlier
                and all(earlier.get(key) == value for key, value in recovered.items())
                else now.isoformat()
            )

        # A notice is anchored to the failure it described. Late facts can
        # split an episode or move its first failure without replaying that notice.
        matching = sorted(
            (
                key
                for failure in record["occurrences"]
                if (key := incidents.occurrence_key(failure)) in notices
            ),
            key=lambda key: (notices[key]["notification_at"], key),
        )
        try:
            candidates = _candidates(api, store, repo, record["candidate_shas"])
        except FetchError as exc:
            errors.append(exc.record())
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            errors.append(FetchError(f"{api.prefix}/commits", str(exc)).record())
        else:
            record.update(
                candidates=candidates,
                candidate_reason=(
                    "no_prior_success"
                    if record["baseline_sha"] is None
                    else "no_linked_merge_pr"
                    if not candidates
                    else None
                ),
            )
            if not matching:
                opened.append(identifier)
                matching = [identifier]
                notices[identifier] = {
                    "id": identifier,
                    "notification_at": datetime.now(UTC).isoformat(),
                    "send_key_version": SEND_KEY_VERSION,
                }
        record["notice_ids"] = matching

    # Publish the complete refold and its new notification keys together.
    with store.db:
        for identifier, notice in notices.items():
            if identifier not in recorded:
                store.put("notice", identifier, notice)
        for identifier in previous.keys() - projected.keys():
            store.remove("incident", identifier)
        for identifier, record in projected.items():
            if previous.get(identifier) != record:
                store.put("incident", identifier, record)
    return opened


def _with_notices(store: WatchStore) -> list[dict[str, Any]]:
    notices = store.rows("notice")
    records = []
    rows = store.rows("incident").values()
    for row in sorted(rows, key=lambda item: (item.get("position", -1), item["id"])):
        linked = associated_notices(row, notices)
        view = dict(row)
        if linked:
            notice = linked[0]
            view["notification_at"] = notice["notification_at"]
            view["delivery"] = delivery_view(store, notice)
            if len(linked) > 1:
                view["earlier_deliveries"] = [
                    {"notice_id": notice["id"], **delivery_view(store, notice)}
                    for notice in linked[1:]
                ]
        else:
            view["delivery"] = {}
        records.append(view)
    return records


def _pending_delivery(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in records:
        delivery = row["delivery"]
        targets = delivery.get("targets", [])
        states = {
            (target["parent"], target["state"])
            for target in targets
            if target["state"] not in {"notified", "acknowledged"}
        }
        states.update(
            (target["parent"], target["state"])
            for earlier in row.get("earlier_deliveries", [])
            for target in earlier.get("targets", [])
            if target["state"] == "awaiting_hook"
        )
        pending = [
            {"parent": parent, "state": state}
            for parent, state in sorted(
                states, key=lambda pair: (pair[0] or 0, pair[1])
            )
        ]
        if pending or not targets or delivery.get("ambiguous_prs"):
            result.append(
                {
                    "id": row["id"],
                    "reason": delivery.get("reason")
                    or (
                        "candidate_lookup_pending"
                        if "candidates" not in row
                        else "delivery_pending"
                        if not delivery
                        else None
                    ),
                    "targets": pending,
                }
            )
    return result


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
    repo = config["repository"]
    try:
        head, discovered = discover(api, config, store.commits())
        store.discover(discovered, now.isoformat())
        commits = store.commits()
        for workflow in WORKFLOWS:
            errors.extend(scan(api, workflow, commits, now))
        errors.extend(retry_pending(api, commits, now))
        opened = _save_projection(
            api, repo, _project(api, commits, now, errors), now, errors
        )
    except FetchError as exc:
        errors.append(exc.record())
    if not detect_only:
        notices = store.rows("notice")
        for record in store.rows("incident").values():
            if record.get("notice_ids") and "candidates" in record:
                notify(env, store, repo, record, notices[record["notice_ids"][0]])
    records = _with_notices(store)
    result = {
        "schema_version": 1,
        "checked_at": now.isoformat(),
        "head_sha": head,
        "opened": opened,
        "active": sum(row["recovery"] is None for row in records),
        "pending_delivery": _pending_delivery(records),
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
    records = _with_notices(store)
    if incident_id and not any(
        row["id"] == incident_id or incident_id in row.get("notice_ids", [])
        for row in records
    ):
        raise ValueError("unknown main CI incident")
    commits = store.commits()
    if sha and sha not in {commit["sha"] for commit in commits}:
        raise ValueError("SHA is outside the recorded main range")
    by_commit: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in attempts:
        by_commit[row["sha"], row["workflow"]].append(
            {
                "log_errors": row.get("log_errors", {}),
                **{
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
                },
            }
        )
    for row in store.rows("pending").values():
        listing = row["listing"]
        by_commit[listing["head_sha"], row["workflow"]].append(
            {
                "state": "unknown",
                "reason": row["reason"],
                "run_id": listing["id"],
                "attempt": row["attempt"],
                "url": listing["html_url"],
            }
        )
    return {
        "schema_version": 1,
        "config": config,
        "last_poll": store.get("watch", "last_poll"),
        "pending_delivery": _pending_delivery(records),
        "recovery_evidence_errors": list(store.rows("pytest_evidence_retry").values()),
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
            for row in records
            if (
                incident_id is None
                or incident_id == row["id"]
                or incident_id in row.get("notice_ids", [])
            )
            and (sha is None or any(occ["sha"] == sha for occ in row["occurrences"]))
        ],
    }
