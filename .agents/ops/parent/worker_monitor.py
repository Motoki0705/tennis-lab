"""Detached controller for manual worker CI, queue, and local job follow-ups."""

from __future__ import annotations

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

if __name__ == "__main__":  # Refuse a launch outside tl before any ops import.
    from runtime.entry import require

    require()

from dispatcher.runtime import process_identity  # noqa: E402
from lib.ops_review.progression import CI_TIMEOUT, RateWait  # noqa: E402
from lib.ops_review.progression_backend import LiveBackend  # noqa: E402
from lib.ops_review.review_locks import pr_lease  # noqa: E402
from runtime.context import (  # noqa: E402
    GENERATION_FD_ENV,
    HOME_ENV,
    child_command,
    current,
    detached_environment,
)

from . import worker_followup, worker_notifications, worker_slots  # noqa: E402
from .github import GitHub  # noqa: E402
from .local_jobs import LOCAL_JOB_ENV_VAR, notify_ready  # noqa: E402
from .policy import digest  # noqa: E402
from .snapshot import git  # noqa: E402
from .state import Store  # noqa: E402
from .worker_wait_sources import ci_result, local_result, queue_result  # noqa: E402

POLL_SECONDS = 10
FORWARDED_ENV = (
    "PATH",
    "CODEX_HOME",
    "GH_CONFIG_DIR",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
)


def _require_chain(chain: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", chain):
        raise ValueError("invalid worker follow-up ID")


def start(
    store: Store, repo: str, parent: int, child: int, worker: str, chain: str
) -> None:
    _require_chain(chain)
    context = current()
    directory = store.directory.resolve()
    setup = [f"--setenv={HOME_ENV}={context.runtime_home}"]
    command = child_command(
        "parent-worker-monitor",
        str(directory),
        repo,
        str(parent),
        str(child),
        worker,
        chain,
    )
    # systemd parses C-escaped words. The colon prefix disables environment
    # substitution and StopPost still runs if the monitor itself is killed.
    on_exit = " ".join(
        json.dumps(arg, ensure_ascii=False) for arg in [*command.argv, "--service-exit"]
    )
    # A transient service is forked by the user manager. setsid alone would
    # still leave a descendant of an agent runner subject to subreaper cleanup.
    options = [f"--setenv={name}" for name in FORWARDED_ENV if name in os.environ]
    for var in ("TRAINING_QUEUE_DIR", LOCAL_JOB_ENV_VAR):
        value = os.environ.get(var)
        options.append(f"--setenv={var}={Path(value).resolve() if value else ''}")
    result = subprocess.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            f"--unit=tennis-lab-worker-wait-{chain}",
            "--service-type=notify",
            "--property=TimeoutStartSec=30s",
            "--property=UMask=0077",
            f"--property=UnsetEnvironment={GENERATION_FD_ENV}",
            f"--property=WorkingDirectory=-{context.repo_root}",
            f"--property=ExecStopPost=:{on_exit}",
            *setup,
            *options,
            "--",
            *command.argv,
        ],
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
        env=detached_environment(),
    )
    if result.returncode:
        raise ValueError(
            "could not start the user service for worker follow-up: "
            + result.stderr.strip()[:600]
        )


_notify_ready = notify_ready


def _observe_jobs(
    kind: str,
    job_ids: list[str],
    poll: Callable[[str, float, dict[str, float]], dict[str, Any] | None],
) -> Callable[[], dict[str, Any] | None]:
    missing_completion_since: dict[str, float] = {}

    def observe() -> dict[str, Any] | None:
        now = time.monotonic()
        results = [poll(job, now, missing_completion_since) for job in job_ids]
        if any(result is None for result in results):
            return None
        return {"kind": kind, "jobs": results}

    return observe


@dataclass(frozen=True)
class Monitor:
    store: Store
    repo: str
    parent: int
    child: int
    worker: str
    chain: str

    @property
    def key(self) -> str:
        return f"{self.repo.casefold()}#{self.parent}"

    def bound(
        self, parents: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        row = parents.get(self.key)
        if not row or row.get("dispatch"):
            return None
        task = worker_slots.record(row, self.child, self.worker)
        record = worker_followup.current(task)
        if (
            record is None
            or record["id"] != self.chain
            or not worker_followup.same_owner(row, record)
            or record["state"] not in worker_followup.ACTIVE
        ):
            return None
        return task, record

    def claim(self) -> bool:
        with self.store.operation(self.key), self.store.locked():
            target = self.bound(self.store.parents)
            if target is None:
                return False
            _, record = target
            if record["state"] != "waiting" or record["monitor_started"]:
                return False
            invocation = os.environ.get("INVOCATION_ID")
            record.update(
                monitor_started=True,
                process=process_identity(os.getpid()),
                monitor_invocation=digest(invocation) if invocation else None,
            )
            self.store.save()
            return True

    def pending(self) -> tuple[dict[str, Any], dict[str, Any]] | None:
        with self.store.consistent_snapshot():
            target = self.bound(self.store.parents)
            if target is None:
                return None
            task, record = target
            if record["state"] != "waiting":
                return None
            if task.get("stopped") or self.store.parents[self.key]["tasks"][
                str(self.child)
            ].get("stopped"):
                raise ValueError("worker follow-up was stopped")
            return target

    def observe(
        self, task: dict[str, Any], record: dict[str, Any]
    ) -> dict[str, Any] | None:
        request = record["wait"]
        observe: Callable[[], dict[str, Any] | None]
        lease: AbstractContextManager[object]
        deadline: float | None
        if request["kind"] == "ci":
            backend = LiveBackend(
                {"request": {"repo": self.repo, "parent_issue": self.parent}},
                self.store,
            )
            lease = pr_lease(self.store.directory, self.repo, request["pr"])
            observe = partial(
                ci_result, backend, request, task["branch"], root=Path(task["worktree"])
            )
            deadline = time.monotonic() + CI_TIMEOUT
        elif request["kind"] == "queue":
            configured = os.environ.get("TRAINING_QUEUE_DIR")
            root = (
                Path(configured)
                if configured
                else Path(
                    git(
                        "rev-parse",
                        "--path-format=absolute",
                        "--git-common-dir",
                        cwd=Path(task["worktree"]),
                    )
                    .decode()
                    .strip()
                ).parent
                / ".training_queue"
            )
            lease = nullcontext()
            observe = _observe_jobs(
                "queue",
                request["job_ids"],
                lambda job, now, missing: queue_result(
                    root, job, now=now, missing_completion_since=missing
                ),
            )
            deadline = None
        elif request["kind"] == "local":
            configured = os.environ.get(LOCAL_JOB_ENV_VAR)
            if configured:
                root = Path(configured)
                if not root.is_absolute():
                    raise ValueError(f"{LOCAL_JOB_ENV_VAR} must be absolute")
            else:
                root = self.store.directory / "local-jobs"
            lease = nullcontext()
            observe = _observe_jobs(
                "local",
                request["job_ids"],
                lambda job, now, missing: local_result(
                    root, job, now=now, missing_completion_since=missing
                ),
            )
            deadline = None
        else:
            raise ValueError(f"unknown wait kind: {request['kind']}")

        next_check = time.monotonic()
        with lease:
            while self.pending() is not None:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise ValueError("CI follow-up timed out on the reserved HEAD")
                if now >= next_check:
                    try:
                        result = observe()
                    except RateWait as exc:
                        next_check = now + max(
                            POLL_SECONDS, exc.resume_at - time.time()
                        )
                    else:
                        if result is not None:
                            return result
                        next_check = now + POLL_SECONDS
                time.sleep(min(POLL_SECONDS, max(0.0, next_check - time.monotonic())))
        return None

    def accept(
        self, observed: dict[str, Any], source: dict[str, Any]
    ) -> dict[str, Any] | None:
        with self.store.operation(self.key), self.store.locked():
            target = self.bound(self.store.parents)
            if target is None:
                return None
            task, record = target
            if record != source or record["state"] != "waiting":
                raise ValueError("worker wait changed while observing the result")
            request = record["wait"]
            record["observation"] = observed
            if task.get("stopped") or self.store.parents[self.key]["tasks"][
                str(self.child)
            ].get("stopped"):
                record.update(state="needs_parent", reason="worker_stopped")
            elif (
                request["kind"] == "ci"
                and observed["status"] == "success"
                and not request["resume_on_success"]
            ):
                record["state"] = "done"
            else:
                if request["kind"] == "ci" and observed["status"] not in {
                    "success",
                    "failure",
                    "conflict",
                }:
                    raise ValueError(
                        f"unknown CI observation status: {observed['status']!r}"
                    )
                event = worker_followup.event_key(request)
                if event in record["resumptions"]:
                    record.update(state="needs_parent", reason="event_already_consumed")
                elif (
                    worker_followup.automatic_resume_count(record)
                    >= worker_followup.RESUME_LIMIT
                ):
                    record.update(state="needs_parent", reason="automatic_resume_limit")
                else:
                    record["state"] = "resuming"
            notice = worker_followup.terminal_notice(
                self.store.parents[self.key], record, self.child, self.worker
            )
            self.store.save()
        self.publish(record, notice)
        return record if record["state"] == "resuming" else None

    def fail(
        self,
        reason: str,
        *,
        state: Literal["error", "needs_parent"] = "error",
        unclaimed_only: bool = False,
    ) -> bool:
        with self.store.operation(self.key), self.store.locked():
            target = self.bound(self.store.parents)
            if target is None:
                return False
            _, record = target
            if unclaimed_only and record["monitor_started"]:
                return False
            record.update(state=state, reason=reason)
            notice = worker_followup.terminal_notice(
                self.store.parents[self.key], record, self.child, self.worker
            )
            self.store.save()
        self.publish(record, notice)
        return True

    def service_exit(self, invocation: str) -> None:
        from .manual_workers import recover_followup

        row = self.store.read_record(self.key) or {}
        target = self.bound({self.key: row})
        if target is None or target[1].get("monitor_invocation") != invocation:
            return
        # A service exit proves controller loss. Runner cleanup and the saved
        # turn still determine which terminal transition can be committed.
        recovered = recover_followup(self.store, self.key, row, self.child, self.worker)
        if recovered is not None:
            self.publish(recovered.followup, recovered.notice)

    def publish(self, record: dict[str, Any], notice: dict[str, Any] | None) -> None:
        worker_notifications.publish(
            os.environ, self.store, self.repo, self.parent, record["owner"], notice
        )

    def resume(self, record: dict[str, Any], result: dict[str, Any]) -> bool:
        from .manual_workers import WorkerCapacityUnavailable, run_worker

        path = Path(record["run_dir"]) / "followup.md"
        with path.open("x", encoding="utf-8") as output:
            output.write(resume_prompt(record["wait"], result))
        gh = GitHub(self.repo, store=self.store)
        while True:
            try:
                status, response = run_worker(
                    gh,
                    self.store,
                    self.parent,
                    record["owner"],
                    child=self.child,
                    prompt=path,
                    resume=True,
                    restart_evidence=None,
                    planning=record["phase"] == "planning",
                    worker=self.worker,
                    automatic=self.chain,
                )
            except WorkerCapacityUnavailable:
                time.sleep(POLL_SECONDS)
                continue
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.fail(f"automatic_resume_refused: {exc}", state="needs_parent")
                return False
            if status:
                if response.get("launch_state") != "capacity_deferred":
                    self.fail(
                        str(response.get("launch_state", "worker_runtime_failed"))
                    )
                return False
            return True

    def run(self) -> None:
        while target := self.pending():
            result = self.observe(*target)
            if result is None:
                return
            record = self.accept(result, target[1])
            if record is None or not self.resume(record, result):
                return


def resume_prompt(wait: dict[str, Any], result: dict[str, Any]) -> str:
    workflow = result.get("workflow", "Python")
    if wait["kind"] == "queue":
        action = (
            "全jobが終端した。成果物を検証し、指定された記録を更新する。"
            "失敗・取消は実行結果と残件を確認する。再投入した場合は新しいjob IDを宣言する。"
        )
    elif wait["kind"] == "local":
        action = (
            "全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。"
            "失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。"
            "後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。"
        )
    elif result["status"] == "conflict":
        base = result.get("base_ref")
        target = (
            f"最新の{base.strip()}"
            if isinstance(base, str) and base.strip()
            else "最新のbase branch"
        )
        action = (
            f"対象HEADのPR #{wait['pr']} にmerge conflictがあり、CIが起動していない。"
            "委任の範囲内で対応できる場合は、"
            f"同じbranchとPRで{target}を取り込んでコンフリクトを解消し、"
            "検証してpushしたらPARENT_RESULTで新HEADを宣言する。"
        )
    elif result["status"] == "failure":
        action = (
            f"対象HEADの{workflow} CIが失敗した。失敗job・step・ログ要点を参照する。"
            "委任の範囲内で修正できる場合は同じbranchとPRで対応する。修正をpushしたら新HEADを宣言する。"
        )
    elif result["status"] == "success":
        action = (
            f"対象HEADの{workflow} CIが成功した。宣言した後続作業を行う。\n"
            + wait["next_step"]
        )
    else:
        raise ValueError(f"unknown CI observation status: {result.get('status')!r}")
    return (
        "## parent CLI が確認した待機結果\n\n"
        "委任時に宣言された分岐・再試行上限・停止条件を優先する。"
        "上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、"
        "`needs_parent` で理由と必要な判断を返す。\n\n"
        + action
        + "\n\n"
        + json.dumps(result, ensure_ascii=False, indent=2)
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_dir", type=Path)
    parser.add_argument("repo")
    parser.add_argument("parent", type=int)
    parser.add_argument("child", type=int)
    parser.add_argument("worker")
    parser.add_argument("chain")
    parser.add_argument("--service-exit", action="store_true")
    args = parser.parse_args()
    store = Store(args.state_dir)
    try:
        _require_chain(args.chain)
        context = current()
        invocation = os.environ.get("INVOCATION_ID", "")
        service_result = os.environ.get("SERVICE_RESULT", "")
        if args.service_exit:
            if not re.fullmatch(r"[0-9a-f]{32}", invocation) or not re.fullmatch(
                r"[a-z][a-z-]*", service_result
            ):
                raise ValueError(
                    "worker follow-up exit requires the systemd invocation and result"
                )
        elif (
            not os.environ.get("NOTIFY_SOCKET")
            or Path.cwd() != context.repo_root.resolve()
        ):
            raise ValueError(
                "worker follow-up requires its configured repository and service socket"
            )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"worker follow-up checkout refused: {exc}", file=sys.stderr)
        return 75
    monitor = Monitor(
        store,
        args.repo,
        args.parent,
        args.child,
        args.worker,
        args.chain,
    )
    if args.service_exit:
        monitor.service_exit(digest(invocation))
        return 0
    if not monitor.claim():
        return 0
    try:
        _notify_ready()
        monitor.run()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        monitor.fail(str(exc))
        print(f"worker follow-up: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
