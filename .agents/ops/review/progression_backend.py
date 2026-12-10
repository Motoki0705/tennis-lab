"""GitHub, parent registry and creating-worker adapters for automatic progression."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from issues.cli import GitHubHTTPError
from lib import knowledge_ci
from lib.agent_settings import session_contract
from lib.d_capacity import CapacityError
from lib.git_environment import git_environment
from lib.ops_review import blocker_resolution, knowledge_evidence, knowledge_records
from lib.ops_review.merge_gate_policy import auto_merge
from lib.ops_review.progression import (
    KNOWLEDGE_MERGE,
    MERGEABILITY_UNKNOWN,
    REBOUND_COMPARISON_CHANGED,
    REBOUND_HEAD_CHANGED,
    REPAIR_NOT_RESERVED,
    MergeHold,
    RateWait,
    is_transient_read,
    progression_subject,
)
from lib.repair_turn import parse_blocker_report, parse_report
from lib.repair_turn import request as repair_request
from parent.execution import authorization, requirement_body
from parent.github import GitHub
from parent.policy import child_stopped, closing_issues, digest, object_value
from parent.session import ParentSession
from parent.session_records import dispatcher_owned
from parent.snapshot import comparison
from parent.state import RegistryConflict, Store
from parent.work_targets import stopped_self_work
from parent.worker_instruction import InstructionTooLarge
from parent.worker_prs import OpenPRConflict

ERROR_CHARS = 300


def failed(reason: str) -> dict[str, Any]:
    return {"outcome": "failed", "reason": reason}


class ProgressionGitHub(GitHub):
    """Conditional reads at every mutable endpoint, with caller-owned deadlines."""

    def __init__(
        self,
        repo: str,
        *,
        store: Store | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(repo, store=store)
        self.targeted_history = True
        self.clock = clock

    def get(self, endpoint: str, *, missing_parent: bool = False) -> object:
        if endpoint.partition("?")[0] in {
            f"repos/{self.repo}/issues",
            f"repos/{self.repo}/pulls",
        }:
            raise ValueError(
                "automatic progression cannot enumerate repository issues or PRs"
            )
        if missing_parent:
            # The ordinary reader distinguishes the documented "No parent
            # issue found" response from an inaccessible resource's 404.
            try:
                return super().get(endpoint, missing_parent=True)
            except GitHubHTTPError as exc:
                if exc.status not in {403, 429}:
                    raise
                # Reobserve throttling through #2174 to obtain its deadline.
        response = self.get_conditional(endpoint, clock=self.clock)
        if response.rate_limit is not None:
            raise RateWait(response.rate_limit.resume_at, response.rate_limit.reason)
        return response.body

    def has_sub_issues(self, parent: int) -> bool:
        rows = self.get(
            f"repos/{self.repo}/issues/{parent}/sub_issues?per_page=1&page=1"
        )
        if not isinstance(rows, list) or len(rows) > 1:
            raise ValueError("sub_issues response must be a page of at most one issue")
        return bool(rows and self.identity(rows[0]) != parent)


class LiveBackend:
    def __init__(
        self,
        state: dict[str, Any],
        store: Store,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.state, self.store, self.clock = state, store, clock
        self.repo, self.parent = progression_subject(state)
        self.key = f"{self.repo.casefold()}#{self.parent}"
        self.gh = ProgressionGitHub(self.repo, clock=clock)
        self.gh.evidence_directory = store.directory / "evidence-issues"
        self._repair_waits: dict[str, Callable[[], dict[str, Any] | None]] = {}
        self.allow_held_continuation = False

    def _owns(self, state: dict[str, Any]) -> bool:
        row = self.store.parents.get(self.key, {})
        return bool(
            progression_subject(state) == (self.repo, self.parent)
            and row.get("status") == "active"
            and row.get("session") == state["owner"]
            and row.get("generation") == state["generation"]
        )

    def local(self, state: dict[str, Any]) -> str | None:
        if state["request"].get("kind") != "post_merge_confirmation" and not auto_merge(
            os.environ.get("AGENT_AUTO_MERGE")
        ):
            return "auto_merge_disabled"
        with self.store.consistent_snapshot():
            if not self._owns(state):
                return "owner_changed"
            if not self.allow_held_continuation and state["id"] in self.store.parents[
                self.key
            ].get("progression_holds", {}):
                return "progression_held"
        return None

    def authorize(self) -> None:
        with self.store.consistent_snapshot():
            session = ParentSession(
                self.gh, self.store, self.parent, self.state["owner"]
            )
            if authorization(session) != self.state["request"]["authorization"]:
                raise ValueError("progression execution authority changed")

    @contextmanager
    def retry_launch(self, verify_heads: Callable[[], None]) -> Iterator[None]:
        # The parent CLI uses this same operation lock for basis-revoke. Pin
        # the owner through spawn, including changes made by the dispatcher.
        with self.store.operation(self.key):
            if reason := self.local(self.state):
                raise ValueError(reason)
            self.authorize()
            with self.store.locked():
                self.store.focus(self.key)
                if not self._owns(self.state):
                    raise ValueError("progression owner changed before review launch")
                with self.store.unlocked_read():
                    verify_heads()
                yield

    def review(self, state: dict[str, Any], directory: Path) -> dict[str, Any]:
        from lib.ops_review.parent_review_impl import run_review

        self.authorize()
        return run_review(state, directory, self.gh, retry_launch=self.retry_launch)

    def pr(self, number: int) -> dict[str, Any]:
        result = object_value(self.gh.get(f"repos/{self.repo}/pulls/{number}"))
        if result.get("number") != number:
            raise ValueError("PR identity differs from request")
        return result

    @staticmethod
    def rebind_pr(
        repo: str, pr: dict[str, Any], target: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        head, base = pr["head"], pr["base"]
        if (
            pr.get("number") != target["number"]
            or head["ref"] != target["branch"]
            or any(
                side["repo"]["full_name"].casefold() != repo.casefold()
                for side in (head, base)
            )
        ):
            raise ValueError(
                f"PR #{target['number']}: PR repository or head branch changed"
            )
        if (
            head["sha"] != expected["head_sha"]
            or base["sha"] != expected["base_sha"]
            or base["ref"] != expected["base_ref"]
        ):
            raise ValueError(
                f"PR #{target['number']}: current HEAD/base differs from rebind spec"
            )
        if not base["ref"] or base["ref"] != base["repo"].get("default_branch"):
            raise ValueError(
                f"PR #{target['number']}: rebind requires the repository default base"
            )

    def rebound_comparison_error(
        self, target: dict[str, Any], pr: dict[str, Any]
    ) -> str | None:
        head = target.get("rebound_head")
        if head is None:
            return None
        if (
            head != target.get("head_sha")
            or not target.get("merge_base_sha")
            or not target.get("base_sha")
            or pr["base"]["ref"] != target["base_ref"]
            or pr["head"]["ref"] != target["branch"]
        ):
            return REBOUND_COMPARISON_CHANGED
        if pr["head"]["sha"] != head:
            return REBOUND_HEAD_CHANGED
        if pr["base"]["sha"] != target["base_sha"]:
            try:
                actual = comparison(pr)["merge_base_sha"]
            except (OSError, ValueError, subprocess.SubprocessError):
                return REBOUND_COMPARISON_CHANGED
            if actual != target["merge_base_sha"]:
                return REBOUND_COMPARISON_CHANGED
        return None

    def rebound_snapshot(
        self, target: dict[str, Any], pr: dict[str, Any], *, head: str
    ) -> dict[str, Any]:
        """Accept a verified replacement HEAD against the still-bound comparison."""
        prior = {**pr, "head": {**pr["head"], "sha": target["rebound_head"]}}
        if reason := self.rebound_comparison_error(target, prior):
            raise MergeHold(reason)
        if pr["head"]["sha"] != head:
            raise MergeHold(REBOUND_HEAD_CHANGED)
        try:
            self.rebind_pr(
                self.repo,
                pr,
                target,
                {
                    "head_sha": head,
                    "base_ref": target["base_ref"],
                    "base_sha": pr["base"]["sha"],
                },
            )
            if pr.get("state") != "open" or pr.get("draft") is not False:
                raise ValueError("rebound PR is no longer open and ready")
            entry = comparison(pr)
            closing = knowledge_records.closing_targets(
                self.gh, Path(self.state["checkout"]), pr, head=head, base=entry["base_sha"]
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if is_transient_read(exc):
                raise
            raise MergeHold(f"{exc}. Use merge-rebind to confirm the comparison.") from exc
        if closing != set(target["issues"]):
            raise MergeHold(
                f"PR #{target['number']}: closing Issues changed; use merge-rebind"
            )
        return {**entry, "rebound_head": head}

    def shape(self, target: dict[str, Any], pr: dict[str, Any]) -> str | None:
        if pr.get("state") != "open" or pr.get("merged"):
            return "PR is no longer open"
        if pr.get("draft"):
            return "draft"
        if reason := self.rebound_comparison_error(target, pr):
            return reason
        if pr.get("mergeable") is not True:
            return "conflict" if pr.get("mergeable") is False else MERGEABILITY_UNKNOWN
        if (
            pr["head"]["ref"] != target["branch"]
            or pr["base"]["ref"] != target["base_ref"]
        ):
            return "PR branch or base changed"
        default_branch = pr["base"]["repo"].get("default_branch")
        if not isinstance(default_branch, str) or not default_branch:
            return "repository default branch is unknown"
        if pr["base"]["ref"] != default_branch:
            return "PR base is not the repository default branch"
        if any(
            pr[side]["repo"]["full_name"].casefold() != self.repo.casefold()
            for side in ("head", "base")
        ):
            return "PR repository changed"
        if set(target["issues"]) != closing_issues(pr.get("body") or "", self.repo):
            return "PR closing targets changed"
        return None

    def human(self, state: dict[str, Any], target: dict[str, Any]) -> str | None:
        bodies = {}
        issues = target.get("related_issues", target["issues"])
        for resource, n in [
            ("issues", self.parent),
            *[("issues", n) for n in issues if n != self.parent],
            ("pulls", target["number"]),
        ]:
            row = object_value(self.gh.get(f"repos/{self.repo}/{resource}/{n}"))
            if row.get("number") != n or not isinstance(row.get("labels"), list):
                raise ValueError("human-control target or labels are unavailable")
            if "needs-human" in {label["name"] for label in row["labels"]}:
                return f"needs-human: {resource}/{n}"
            if resource == "issues":
                bodies[n] = row.get("body") or ""
            elif target.get("rebound_head"):
                stage = target.get("resume_stage", target["stage"])
                if stage in {"gate_wait", "dependency_wait"}:
                    if reason := self.rebound_comparison_error(target, row):
                        return reason
                elif (
                    stage != "repair_pending"
                    and row["head"]["sha"] != target["rebound_head"]
                ):
                    return REBOUND_HEAD_CHANGED
        from parent.development import check_task_adoptions

        for body in bodies.values():
            check_task_adoptions(self.gh, body)
        requirements = target.get("requirements_sha256", {})
        if (target.get("rebound_head") or target.get("blocker_resolution")) and any(
            str(n) in requirements
            and digest(requirement_body(body)) != requirements[str(n)]
            for n, body in bodies.items()
        ):
            return "work requirements changed after rebind; use merge-rebind"
        with self.store.consistent_snapshot():
            row = self.store.parents.get(self.key, {})
            tasks = row.get("tasks", {})
            stopped_targets = set(issues)
            add_parent_stop = (
                state["request"].get("kind") == KNOWLEDGE_MERGE
                and self.parent not in stopped_targets
            )
            if add_parent_stop:
                stopped_targets.add(self.parent)
            for n in sorted(stopped_targets):
                task = tasks.get(str(n), {})
                if not child_stopped(bodies[n], task.get("stopped", False)):
                    continue
                if (
                    add_parent_stop
                    and n == self.parent
                    and stopped_self_work(task)
                    and self.gh.has_sub_issues(n)
                ):
                    continue
                return f"target_stopped: #{n}"
            worker = target.get("worker")
            if worker:
                task = tasks.get(str(worker["child"]), {})
                if task.get("delegation_id") != worker["delegation_id"]:
                    return "creating_worker_changed"
        self.authorize()
        return None

    def dependency(self, target: dict[str, Any]) -> bool:
        for dependency in target["dependencies"]:
            number = dependency["issue"]
            issue = self.gh.issue(number)
            with self.store.consistent_snapshot():
                task = (
                    self.store.parents.get(self.key, {})
                    .get("tasks", {})
                    .get(str(number), {})
                )
            if (
                issue["state"] != "closed"
                or issue.get("state_reason") != "completed"
                or child_stopped(issue.get("body") or "", task.get("stopped", False))
            ):
                return False
            # A later open PR must still hold its consumers. Discover only this
            # dependency's numbered timeline, and fetch referenced PRs by number.
            prs = self.gh.pulls({number})
            if any(pr.get("state") not in {"open", "closed"} for pr in prs):
                raise ValueError("dependency PR state is unavailable")
            if any(pr["state"] == "open" for pr in prs):
                return False
            if prs and not any(
                pr.get("merged") is True
                and pr.get("base", {}).get("ref")
                and pr["base"]["ref"]
                == pr["base"].get("repo", {}).get("default_branch")
                and pr["base"]["repo"].get("full_name", "").casefold()
                == self.repo.casefold()
                and number in closing_issues(pr.get("body") or "", self.repo)
                for pr in prs
            ):
                return False
        return True

    def run_directory(self, state: dict[str, Any]) -> Path:
        return self.store.directory / "progressions" / state["id"]

    def dispatcher(self) -> Any:
        from dispatcher.schedule import Schedule
        from dispatcher.state import DispatchStore
        from dispatcher.supervisor import Supervisor

        schedule = Schedule(Path(self.state["options"]["dispatcher_state_dir"]))
        store = DispatchStore(self.store.directory, schedule)
        gh = ProgressionGitHub(self.repo, store=store, clock=self.clock)
        return Supervisor(gh, store, schedule)

    def repair(
        self, state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any]:
        worker = target.get("worker")
        if not worker:
            return {
                "outcome": "needs_parent",
                "parent_request": "PR has no registered creating Codex worker",
                "not_started": True,
            }
        if attempt["details"].get("blockers") and not worker.get("source"):
            return {
                "outcome": "needs_parent",
                "parent_request": "creating worker session provenance is missing",
                "not_started": True,
            }
        details = json.dumps(attempt["details"], ensure_ascii=False, indent=2)
        try:
            if worker["kind"] == "dispatcher":
                self.dispatcher().start_repair(
                    self.parent, worker["progression_id"], attempt["id"], details
                )
                return {"outcome": "running"}
            from lib.ops_review.progression_workers import source
            from parent.manual_workers import run_worker

            def check_creator(session: ParentSession) -> None:
                if state["id"] in session.row.get("progression_holds", {}):
                    raise ValueError("progression_held")
                if authorization(session) != state["request"]["authorization"]:
                    raise ValueError(
                        "progression execution authority changed; use merge-rebind"
                    )
                if (
                    session.row["tasks"][str(worker["child"])]["delegation_id"]
                    != worker["delegation_id"]
                ):
                    raise ValueError("creating_worker_changed")
                if worker.get("source") and attempt["details"].get("blockers"):
                    actual = source(session, worker["child"], allow_failed=True)
                    if any(
                        actual[k] != worker["source"][k]
                        for k in ("session_id", "contract")
                    ):
                        raise ValueError("creating worker session or contract changed")

            prompt = self.run_directory(state) / ("repair-" + attempt["id"] + ".txt")
            prompt.write_text(details, encoding="utf-8")
            gh = ProgressionGitHub(self.repo, store=self.store, clock=self.clock)
            code, receipt = run_worker(
                gh,
                self.store,
                self.parent,
                state["owner"],
                child=worker["child"],
                worker="primary",
                prompt=prompt,
                resume=True,
                restart_evidence=None,
                repair=repair_request(attempt["id"], target["number"]),
                expected_generation=state["generation"],
                prepare_decision=check_creator,
                launch_guard=lambda row: (
                    state["id"] not in row.get("progression_holds", {})
                ),
            )
        except InstructionTooLarge as exc:
            # Raised before the turn is reserved; no runtime started.
            return {
                **failed(f"repair prompt rejected before launch: {exc}"),
                "not_started": True,
            }
        except OpenPRConflict as exc:
            return {
                "outcome": "needs_parent",
                "parent_request": str(exc),
                "next_actions": exc.next_actions,
                "not_started": True,
            }
        except RegistryConflict:
            raise  # The controller recovers the same attempt before retrying admission.
        except ValueError as exc:
            if not attempt["details"].get("blockers"):
                raise
            observed = self.recover_repair(state, target, attempt)
            if observed == failed(REPAIR_NOT_RESERVED):
                return {
                    "outcome": "needs_parent",
                    "parent_request": str(exc),
                    "not_started": True,
                }
            raise
        if code:
            if receipt.get("retryable_conflict"):
                raise RegistryConflict(receipt["reason"])
            if receipt.get("launch_state") == "capacity_deferred":
                raise CapacityError(receipt["reason"])
            if receipt.get("launch_state") == "rejected_before_start":
                return {
                    "outcome": "needs_parent",
                    "parent_request": receipt.get("reason")
                    or "Repair launch was rejected before starting; inspect the admission result",
                    "not_started": True,
                }
            if receipt.get("runner_summary") is None:
                raise ValueError(f"repair worker failed: {receipt}")
            # The runtime ended unsuccessfully; its record concludes the attempt.
        report = self.recover_repair(state, target, attempt)
        if report is None:
            raise ValueError("repair launch/termination is unconfirmed")
        return report

    def recover_repair(
        self, state: dict[str, Any], target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Conclude the attempt from durable launch evidence.

        ``None`` means the evidence cannot decide. An attempt that was never
        reserved, whose runtime ended without completing, or whose final report
        is unusable is ``failed``. Proven pre-start failures do not consume a
        repair or verification-resume slot.
        """
        from dispatcher.runtime import Runtime

        worker = target["worker"]
        with self.store.consistent_snapshot():
            row = self.store.parents.get(self.key, {})
            task = row.get("tasks", {}).get(str(worker["child"]), {})
            if worker["kind"] == "dispatcher":
                matches = [
                    j
                    for j in row.get("dispatch", {}).get("jobs", {}).values()
                    if j.get("repair", {}).get("repair_id") == attempt["id"]
                ]
                if not matches:
                    # reserve() saves the job before anything can launch it.
                    return failed(REPAIR_NOT_RESERVED)
                if len(matches) != 1:
                    return None
                # The dispatcher owns launching its durable job reservation.
                job = matches[0]
                if job["phase"] in {"reserved", "starting", "running"}:
                    return {"outcome": "running"}
                if job["phase"] != "ended":
                    return None
                if job.get("cancelled_before_start"):
                    return {
                        "outcome": "needs_parent",
                        "parent_request": job.get("diagnostic")
                        or "creating worker launch was refused",
                        "not_started": True,
                        **(
                            {"next_actions": actions}
                            if (actions := job.get("admission_next_actions"))
                            else {}
                        ),
                    }
                directory = Path(job["directory"]) / "runtime"
                runner = Path(job["runner"])
            else:
                from parent.manual_workers import RUNNER

                saved = task.get("repair_attempts", {}).get(attempt["id"])
                if not saved:
                    # run_worker saves the reservation before the runtime starts.
                    return failed(REPAIR_NOT_RESERVED)
                if saved["launch_state"] in {
                    "cancelled_unstarted",
                    "capacity_deferred",
                }:
                    return {"outcome": "reserved", "not_started": True}
                if saved["launch_state"] == "reserved":
                    return {"outcome": "reserved"}
                command = saved["command"]
                directory = Path(command[command.index("--run-dir") + 1])
                if not directory.is_absolute():
                    directory = self.store.directory / directory
                runner = RUNNER
        proof = Runtime(runner).inspect(directory)
        if not Runtime(runner).ended(proof):
            return (
                {"outcome": "running"}
                if proof["record"].get("result") == "running"
                and proof["summary"]["runner_alive"]
                else None
            )
        record = proof["record"]
        if record.get("result") != "completed":
            error = record.get("error")
            failure = failed(
                f"repair runtime ended with {record.get('turn_end_reason')}"
                + (f": {error[:ERROR_CHARS]}" if isinstance(error, str) else "")
            )
            if (
                record.get("turn_end_reason") == "startup_failed"
                and record.get("agent_spawned") is False
            ):
                failure["not_started"] = True
            return failure
        try:
            if blockers := attempt.get("details", {}).get("blockers"):
                expected = worker["source"]
                contract = record["contract"]
                if (
                    contract.get("repair")
                    != repair_request(attempt["id"], target["number"])
                    or session_contract(contract) != expected["contract"]
                    or record["runtime"].get("session_id") != expected["session_id"]
                ):
                    raise ValueError(
                        "blocker report differs from the creating worker session"
                    )
                report = parse_blocker_report(
                    (directory / "final.md").read_text(encoding="utf-8"),
                    repair_id=attempt["id"],
                    pr=target["number"],
                    finding_ids={row["id"] for row in blockers},
                )
            else:
                report = parse_report(
                    (directory / "final.md").read_text(encoding="utf-8"),
                    repair_id=attempt["id"],
                    pr=target["number"],
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return failed(f"repair final report is unusable: {exc}")
        if blockers:
            head = self.pr(target["number"])["head"]["sha"]
            base = attempt["details"]["head"]
            if report["wait"] is not None:
                if head != base:
                    return failed(
                        "PR HEAD changed while blocker verification was waiting"
                    )
                return {**report, "outcome": "reported"}
            original = {row["id"] for row in blockers if "previous_fix" in row}
            new_fix = any(
                row["status"] == "fixed" and row["id"] not in original
                for row in report["responses"]
            )
            if head != report["head_sha"] or (new_fix and head == base):
                return failed(
                    "blocker fixes require a new pushed PR HEAD matching the report"
                )
            return {**report, "outcome": "reported"}
        if report["outcome"] == "repaired":
            head = self.pr(target["number"])["head"]["sha"]
            if head != report["head_sha"]:
                return failed(
                    f"repair report head {report['head_sha']} differs from PR head {head}"
                )
        return report

    def repair_wait(
        self, target: dict[str, Any], attempt: dict[str, Any]
    ) -> dict[str, Any] | None:
        from parent.worker_monitor import wait_observer

        identifier = attempt["id"]
        if identifier not in self._repair_waits:
            with self.store.consistent_snapshot():
                task = self.store.parents[self.key]["tasks"][
                    str(target["worker"]["child"])
                ]
            self._repair_waits[identifier] = wait_observer(
                self.store, task, attempt["report"]["wait"]
            )
        return self._repair_waits[identifier]()

    @contextmanager
    def merge_slot(self) -> Iterator[None]:
        # Serializes merge submissions across the PR controllers sharing this
        # parent registry. Do not hold the registry lock during a remote write.
        path = self.store.directory / f"merge-{digest(self.repo.casefold())}.lock"
        with path.open("a") as lock:
            os.chmod(path, 0o600)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise MergeHold(
                    "another merge submission is active", retry=True
                ) from exc
            yield

    def merge(self, target: dict[str, Any], head: str) -> None:
        rebound = target.get("rebound_head") is not None
        with (
            self.merge_slot(),
            self.store.operation(self.key),
        ):
            if reason := self.local(self.state):
                raise MergeHold(reason)
            if reason := blocker_resolution.head_error(target, head):
                raise MergeHold(reason)
            if rebound:
                self.verify_bound_merge(target, head)
            result = subprocess.run(
                [
                    "gh",
                    "pr",
                    "merge",
                    str(target["number"]),
                    "--repo",
                    self.repo,
                    "--merge",
                    "--match-head-commit",
                    head,
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        if result.returncode:
            raise ValueError("gh pr merge failed: " + result.stderr.strip())

    def verify_bound_merge(self, target: dict[str, Any], head: str) -> None:
        try:
            pr = self.pr(target["number"])
            if pr["head"]["sha"] != head:
                raise ValueError("PR HEAD changed after rebind; use merge-rebind")
            if reason := self.shape(target, pr):
                raise MergeHold(reason, retry=reason == MERGEABILITY_UNKNOWN)
            if reason := self.local(self.state) or self.human(self.state, target):
                raise ValueError(reason)
            entry = comparison(pr)
            closing = knowledge_records.closing_targets(
                self.gh,
                Path(self.state["checkout"]),
                pr,
                head=head,
                base=entry["base_sha"],
            )
            if closing != set(target["issues"]):
                raise ValueError("GitHub closing targets changed; use merge-rebind")
        except MergeHold:
            raise
        except (OSError, ValueError, subprocess.SubprocessError, RateWait) as exc:
            raise MergeHold(str(exc), retry=is_transient_read(exc)) from exc

    def knowledge_verify(self, pr: dict[str, Any]) -> dict[str, Any]:
        root = Path(self.state["checkout"])
        scope, comparison = knowledge_records.assess(root, self.repo, pr)
        if comparison is None:
            return {
                "status": "failure",
                "head": pr["head"]["sha"],
                "reasons": [f"knowledge records scope unavailable: {scope.reason}"],
            }
        return knowledge_records.verify_local(self, pr, comparison, root=root)

    def merge_knowledge(
        self,
        state: dict[str, Any],
        target: dict[str, Any],
        verification: dict[str, Any],
        record_intent: Callable[[str, str], None],
    ) -> None:
        with self.merge_slot():
            pr = self.pr(target["number"])
            if reason := self.shape(target, pr):
                raise MergeHold(reason, retry=reason == MERGEABILITY_UNKNOWN)
            if pr["head"]["sha"] != verification["head"]:
                raise MergeHold("knowledge PR HEAD changed; confirm new evidence")
            if target.get("implementation_pr"):
                implementation = self.pr(target["implementation_pr"])
                linked = set(target["related_issues"])
                if not (
                    linked | {implementation["number"]}
                ) <= knowledge_records.references(
                    pr.get("body") or "", self.repo
                ) or not linked <= closing_issues(
                    implementation.get("body") or "", self.repo
                ):
                    raise MergeHold("knowledge PR references changed")
            if reason := self.local(state) or self.human(state, target):
                raise MergeHold(reason)
            current = self.pr(target["number"])
            if reason := self.shape(target, current):
                raise MergeHold(reason, retry=reason == MERGEABILITY_UNKNOWN)
            if "needs-human" in {label["name"] for label in current["labels"]}:
                raise MergeHold(f"needs-human: pulls/{target['number']}")
            if current["head"]["sha"] != verification["head"]:
                raise MergeHold("knowledge PR HEAD changed; confirm new evidence")
            if current.get("body") != pr.get("body"):
                raise MergeHold("knowledge PR changed while checking merge", retry=True)
            root = Path(state["checkout"])
            comparison = knowledge_records.Comparison.from_pr(current)
            if (comparison.base, comparison.merge) != (
                verification["base_sha"],
                verification["merge_sha"],
            ):
                # GitHub can regenerate the test merge on the same HEAD.
                scope, refreshed = knowledge_records.assess(root, self.repo, current)
                if refreshed is None:
                    raise MergeHold(
                        f"knowledge records scope unavailable: {scope.reason}"
                    )
                comparison = refreshed
            try:
                closing = knowledge_records.closing_targets(
                    self.gh, root, current, head=comparison.head, base=comparison.base
                )
                knowledge_evidence.require_current(
                    root, current, comparison, target.get("verified_evidence")
                )
            except ValueError as exc:
                if is_transient_read(exc):
                    raise
                raise MergeHold(str(exc)) from exc
            if closing != set(target["issues"]):
                raise MergeHold("GitHub closing targets changed")
            current_main = knowledge_records.base_tip(self.gh, "main")
            verified_base = verification.get(
                "verified_base_sha", verification["base_sha"]
            )
            try:
                knowledge_records.require_current_comparison(
                    root,
                    comparison,
                    checked_base=verified_base,
                    checked_merge=verification.get(
                        "verified_merge_sha", verification["merge_sha"]
                    ),
                    current_main=current_main,
                )
            except ValueError as exc:
                raise MergeHold(str(exc)) from exc
            with self.store.operation(self.key):
                # agree and basis-revoke may run during the earlier GitHub
                # reads. Recheck under their lock before recording any intent.
                try:
                    if reason := self.local(state) or self.human(state, target):
                        raise ValueError(reason)
                except ValueError as exc:
                    if is_transient_read(exc):
                        raise
                    raise MergeHold(str(exc)) from exc
                record_intent(current_main, verified_base)
                # A synchronous submit fixes HEAD and does not enqueue a merge.
                result = self.gh.write(
                    "PUT",
                    f"repos/{self.repo}/pulls/{target['number']}/merge",
                    {"sha": comparison.head, "merge_method": "merge"},
                )
                if result.get("merged") is not True:
                    raise ValueError(
                        "GitHub did not confirm the knowledge merge request"
                    )

    def confirm_knowledge(self, target: dict[str, Any], pr: dict[str, Any]) -> None:
        comparison = knowledge_records.merged_comparison(
            self.gh, pr, head=target["merge_head"]
        )
        if comparison.base != target["merge_base"]:
            # In older intents merge_base was also the base verified by CI.
            verified_base = target.get("verified_base", target["merge_base"])
            try:
                knowledge_ci.require_ancestor_base(
                    Path(self.state["checkout"]), verified_base, comparison.base
                )
            except ValueError as exc:
                raise ValueError(
                    "knowledge merge parents differ from the verified comparison"
                ) from exc

    def issue_states(self, issues: list[int]) -> dict[str, Any]:
        states = {}
        for n in issues:
            row = self.gh.issue(n)
            states[str(n)] = {
                "state": row["state"],
                "state_reason": row.get("state_reason"),
            }
        return states

    def issues_completed(self, target: dict[str, Any]) -> bool:
        for n in target["issues"]:
            row = self.gh.issue(n)
            if row["state"] != "closed" or row.get("state_reason") != "completed":
                return False
        return True

    def change_size(
        self, state: dict[str, Any], before: str, after: str
    ) -> dict[str, Any]:
        if before == after:
            return {
                "reviewed_head": before,
                "current_head": after,
                "files": 0,
                "additions": 0,
                "deletions": 0,
            }
        from parent.snapshot import git

        root = Path(state["checkout"])
        try:
            for sha in (before, after):
                present = subprocess.run(
                    ["git", "cat-file", "-e", sha + "^{commit}"],
                    env=git_environment(),
                    cwd=root,
                    capture_output=True,
                    check=False,
                    timeout=60,
                )
                if present.returncode:
                    git(
                        "fetch",
                        "--no-tags",
                        "--no-write-fetch-head",
                        "origin",
                        sha,
                        cwd=root,
                    )
            raw = git(
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--numstat",
                "-z",
                before,
                after,
                "--",
                cwd=root,
            )
            rows = [r.split(b"\t", 2) for r in raw.split(b"\0") if r]
            binary = sum(r[0] == b"-" for r in rows)
            return {
                "reviewed_head": before,
                "current_head": after,
                "files": len(rows),
                "additions": sum(int(r[0]) for r in rows if r[0] != b"-"),
                "deletions": sum(int(r[1]) for r in rows if r[1] != b"-"),
                "binary_files": binary,
            }
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {
                "reviewed_head": before,
                "current_head": after,
                "files": None,
                "additions": None,
                "deletions": None,
                "unavailable_reason": str(exc),
            }

    def changes(self, state: dict[str, Any]) -> dict[str, Any]:
        reviewed = state["review"].get("result", {}).get("reviewed_heads", {})
        return {
            str(t["number"]): self.change_size(
                state,
                reviewed.get(str(t["number"]), t["head_sha"]),
                self.pr(t["number"])["head"]["sha"],
            )
            for t in state["targets"].values()
        }

    def notification_changes(
        self, state: dict[str, Any], pr: int | None
    ) -> dict[str, Any]:
        """Use only heads already observed by this progression; no later GETs."""
        reviewed = state["review"].get("result", {}).get("reviewed_heads", {})
        result = {}
        for t in state["targets"].values():
            n = str(t["number"])
            if pr is not None and t["number"] != pr:
                continue
            after = t.get("merge_head") or t.get("observed_head")
            if n in reviewed and after:
                result[n] = self.change_size(state, reviewed[n], after)
            elif n in state["review"].get("changes", {}):
                result[n] = state["review"]["changes"][n]
            else:
                result[n] = {
                    "reviewed_head": reviewed.get(n),
                    "current_head": after,
                    "files": None,
                    "additions": None,
                    "deletions": None,
                    "unavailable_reason": "review or current head not yet observed",
                }
        return result

    def kick_runtime_update(self) -> dict[str, Any]:
        from runtime.update_kick import kick

        return kick()

    def notify(self, state: dict[str, Any], event: dict[str, Any]) -> None:
        from decision_logs.review_capture import progression_event
        from dispatcher.supervisor import event as dispatch_event
        from lib.ops_review import progression_notify

        progression_event(self.store.directory, state, event)
        if not progression_notify.handles_event(event):
            return
        with self.store.locked():
            if not self._owns(state):
                return  # The durable private event remains visible to the new owner.
            row = self.store.parents[self.key]
            autonomous = dispatcher_owned(row)
            delivered = row.setdefault("progression_notifications", {})
            token = f"{state['id']}:{event['id']}"
            if token in delivered:
                return
            if autonomous:
                dispatch = row.get("dispatch")
                if not isinstance(dispatch, dict):
                    raise ValueError(
                        "autonomous parent has no dispatcher state for wake"
                    )
                delivered[token] = dict(event)
                dispatch["wake_requested"] = True
                if dispatch["phase"] == "waiting":
                    dispatch.update(
                        phase="resume_pending",
                        reason="レビュー・merge自動進行からの通知",
                    )
                dispatch_event(
                    dispatch,
                    "merge_progression",
                    progression_id=state["id"],
                    notification_id=event["id"],
                    kind_detail=event["kind"],
                )
                self.store.save()
                return
            notice = progression_notify.record(state, event, self.clock())
            delivered[token] = notice
            self.store.save()

        outcome = progression_notify.deliver_bell(
            os.environ, self.store, notice, state["owner"]
        )
        with self.store.locked():
            saved = self.store.parents.get(self.key, {}).get(
                "progression_notifications", {}
            )
            if saved.get(token) == notice:
                saved[token]["delivery"] = progression_notify.delivery(
                    outcome, notice["delivery"]["engine"], self.clock()
                )
                self.store.save()
