"""Exercise watch and status through fake Actions, real local state and fake bells."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import ExitStack, closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlsplit

import pytest

from tests.e2e.agents_ops.fake_ci_gh import response
from tests.e2e.agents_ops.test_agy_parent import _agy_env, _value
from tests.e2e.agents_ops.test_board_doorbell import THREAD, Bells
from tests.e2e.agents_ops.test_board_doorbell import bells as bells
from tests.e2e.agents_ops.test_board_messages import board as board
from tests.e2e.agents_ops.test_board_messages import labels as labels
from tests.e2e.agents_ops.test_board_messages import world as world
from tests.e2e.agents_ops.test_ci_watch import CIEnv, sha
from tests.e2e.agents_ops.test_ci_watch import ci as ci
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.agy_tui import ROOT, foreground

NODE = "tests/test_scene.py::test_tracks"
PASS_LOG = f"2026-12-01T00:05:00.0000000Z ===== short test summary info =====\n2026-12-01T00:05:00.0000000Z PASSED {NODE}\n"


def notice_fixture(
    env: dict[str, str], parent: int, owner: str, status: str
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    storage = importlib.import_module("board.storage")
    notify = importlib.import_module("ci_watch.notify")
    directory = storage.directory(env).with_name("ci-watch") / "main"
    directory.mkdir(parents=True)
    store = notify.WatchStore(directory)
    store.configure({"repository": "o/r", "start_sha": sha(1)})
    identifier = "a" * 64
    incident = {
        "id": identifier,
        "notice_ids": [identifier],
        "candidates": [],
        "recovery": None,
        "occurrences": [
            {
                "test_id": NODE,
                "workflow": "ci.yml",
                "sha": sha(2),
                "run_id": 200,
                "attempt": 1,
            }
        ],
    }
    notice = {
        "id": identifier,
        "send_key_version": 2,
        "delivery": {
            "mode": "assigned",
            "targets": [
                {
                    "parent": parent,
                    "state": status,
                    "generation": 1,
                    "owner": hashlib.sha256(owner.encode()).hexdigest(),
                    "engine": owner.partition(":")[0],
                    "retryable": status == "pending",
                }
            ],
        },
    }
    with store.db:
        store.put("incident", identifier, incident)
        store.put("notice", identifier, notice)
    return store, incident, notice


class Watch:
    def __init__(
        self,
        ci: CIEnv,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self.ci = ci
        self.main = importlib.import_module("ci_watch.cli").main
        notifiers = importlib.import_module("board.notifiers")
        self.result = importlib.import_module("board.delivery").NotificationResult
        transport = importlib.import_module("issues.transport")
        self.response = transport.HTTPResponse
        self.capsys = capsys
        self.now = datetime.now(UTC)
        self.requests: list[tuple[str, int]] = []
        self.bells: list[Any] = []
        self.archives: dict[str, bytes] = {}
        self.artifact_reads: list[str] = []
        self.http_errors: dict[str, tuple[int, dict[str, str], str]] = {}
        self.delivery = self.result(True)
        for key in ("PATH", "XDG_STATE_HOME", "FAKE_CI_STATE", "FAKE_CI_CALLS"):
            monkeypatch.setenv(key, ci.env[key])
        self.ci.state["commits"][sha(1)]["commit"]["committer"]["date"] = (
            self.now - timedelta(minutes=12)
        ).isoformat()
        monkeypatch.setattr(
            transport.HTTPClient,
            "cache_key",
            lambda self, endpoint: (endpoint, "test-credential"),
        )
        monkeypatch.setattr(
            transport.HTTPClient,
            "request_response",
            lambda _, *args, **kw: self.request(*args, **kw),
        )
        monkeypatch.setattr(
            notifiers, "claude", lambda env, bell: self.send("claude", env, bell)
        )
        monkeypatch.setattr(
            notifiers, "codex", lambda env, bell: self.send("codex", env, bell)
        )
        github = importlib.import_module("ci_watch.watch_source").WatchGitHub
        download = github.download

        def receive(client: Any, endpoint: str) -> bytes:
            if endpoint not in self.archives:
                return cast(bytes, download(client, endpoint))
            self.artifact_reads.append(endpoint)
            return self.archives[endpoint]

        monkeypatch.setattr(github, "download", receive)

    def request(self, method: str, endpoint: str, *, headers: dict[str, str]) -> Any:
        assert method == "GET"
        if error := self.http_errors.get(urlsplit(endpoint).path):
            status, returned_headers, body = error
        else:
            body = json.dumps(response(endpoint, self.ci.state))
            etag = hashlib.sha256(body.encode()).hexdigest()
            status = 304 if headers.get("If-None-Match") == etag else 200
            returned_headers = {"etag": etag}
        self.requests.append((endpoint, status))
        return self.response(status, returned_headers, "" if status == 304 else body)

    def send(self, engine: str, env: dict[str, str], bell: Any) -> Any:
        assert env["XDG_STATE_HOME"] == self.ci.env["XDG_STATE_HOME"]
        assert bell.engine == engine
        lock_path = self.ci.local.parent / "parent-sessions/ownership.lock"
        with lock_path.open() as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.bells.append(bell)
        if isinstance(self.delivery, Exception):
            raise self.delivery
        return self.delivery

    def run(
        self,
        number: int,
        conclusion: str | None = "success",
        *,
        workflow: str = "ci.yml",
        attempt: int = 1,
        log: str | None = None,
        job: str = "CPU tests (0)",
        event: str = "push",
    ) -> dict[str, Any]:
        if sha(number) not in self.ci.state["commits"]:
            self.ci.commit(number, number - 1)
            self.ci.state["commits"][sha(number)]["commit"]["committer"]["date"] = (
                self.now - timedelta(minutes=5)
            ).isoformat()
        extra = {} if log is None else {"log": log}
        run: dict[str, Any] = self.ci.run_fixture(
            number,
            conclusion,
            attempt=attempt,
            workflow=workflow,
            run_id=number * 100
            + (10 if workflow == "knowledge.yml" else 0)
            + (20 if event != "push" else 0),
            **extra,
        )
        times = {
            "created_at": (self.now - timedelta(minutes=9)).isoformat(),
            "updated_at": (
                self.now - timedelta(seconds=140 - 3 * number - attempt)
            ).isoformat(),
            "event": event,
        }
        run.update(times)
        self.ci.state["runs"][sha(number)][workflow][-1].update(times)
        self.ci.state["jobs"][f"{run['id']}/{attempt}"][0]["name"] = job
        return run

    def artifact(
        self,
        commit: int,
        outcomes: dict[str, str],
        *,
        shard: int = 0,
        attempt: int = 1,
        evidence_attempt: int | None = None,
        system: bool = False,
    ) -> None:
        run_id, identifier = commit * 100, commit * 10_000 + shard
        results = []
        for nodeid, status in outcomes.items():
            phases = dict.fromkeys(("setup", "call", "teardown"), "passed")
            if status == "skipped":
                phases = {"setup": "skipped", "teardown": "passed"}
            results.append(
                {"nodeid": nodeid, "status": status, "phase_outcomes": phases}
            )
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("tests/results.json", json.dumps(results))
            archive.writestr(
                "tests/environment.json",
                json.dumps(
                    {
                        "source": {"commit": sha(commit), "status": ""},
                        "environment": {
                            "GITHUB_SHA": sha(commit),
                            "GITHUB_RUN_ID": str(run_id),
                            "GITHUB_RUN_ATTEMPT": str(evidence_attempt or attempt),
                            "GITHUB_JOB": "system-deps" if system else "tests",
                        },
                        "shard": {"index": shard, "count": 10},
                    }
                ),
            )
        body = payload.getvalue()
        artifacts = self.ci.state.setdefault("artifacts", {}).setdefault(
            str(run_id), []
        )
        artifacts.append(
            {
                "id": identifier,
                "name": f"cpu-test-measurements-{run_id}-shard-{shard}",
                "expired": False,
                "size_in_bytes": len(body),
            }
        )
        self.archives[f"repos/o/r/actions/artifacts/{identifier}/zip"] = body

    def pull(
        self, commit: int, number: int, *, child: int, branch: str = "branch"
    ) -> None:
        self.ci.state.setdefault("pulls", {}).setdefault(sha(commit), []).append(
            {
                "number": number,
                "body": f"Closes #{child}",
                "head": {"ref": branch},
                "base": {"ref": "main", "repo": {"full_name": "o/r"}},
                "merge_commit_sha": sha(commit),
                "merged_at": self.now.isoformat(),
            }
        )

    def owners(
        self,
        *,
        generation: int = 1,
        claude_owner: str = "claude:fake-owner-one",
        agy: bool = False,
        agy_generation: int = 1,
    ) -> Path:
        ensure_name = importlib.import_module("board.names").ensure_name
        storage = importlib.import_module("board.storage")
        root: Path = storage.directory(self.ci.env)
        registry = root.parent / "parent-sessions/registry.json"
        registry.parent.mkdir(parents=True, exist_ok=True)
        parents = {
            "o/r#10": {
                "session": claude_owner,
                "status": "active",
                "generation": generation,
                "tasks": {"501": {"branch": "feature"}},
                "reviews": [],
            },
            "o/r#20": {
                "session": "codex:fake-owner-two",
                "status": "active",
                "generation": 1,
                "tasks": {},
                "reviews": [],
            },
            "another/r#30": {
                "session": "codex:fake-owner-other",
                "status": "active",
                "generation": 1,
                "tasks": {},
                "reviews": [],
            },
        }
        if agy:
            parents["o/r#40"] = {
                "session": "agy:fake-owner-agy",
                "status": "active",
                "generation": agy_generation,
                "tasks": {},
                "reviews": [],
            }
        registry.write_text(json.dumps({"version": 1, "parents": parents}))
        with storage.Store(root).transaction() as connection:
            for parent in (10, 20, 40) if agy else (10, 20):
                ensure_name(connection, "o/r", parent, str(parent), now=self.now)
        return registry

    def command(self, *args: str, code: int = 0) -> dict[str, Any]:
        self.ci.remote.write_text(json.dumps(self.ci.state))
        umask = os.umask(0o077)
        try:
            rc = self.main(list(args))
        finally:
            os.umask(umask)
        captured = self.capsys.readouterr()
        assert rc == code, (captured.out, captured.err)
        assert not captured.err, captured.err
        return cast(dict[str, Any], json.loads(captured.out))

    def poll(self, *opts: str, start: bool = False, code: int = 0) -> dict[str, Any]:
        args = ("--start-sha", sha(1)) if start else ()
        return self.command("watch", "--repo", "o/r", *args, *opts, code=code)

    def status(self, *args: str) -> dict[str, Any]:
        return self.command("main-status", *args)


@pytest.fixture
def watch(
    ci: CIEnv, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Watch:
    return Watch(ci, monkeypatch, capsys)


@pytest.mark.parametrize("assigned", [True, False])
def test_main_watch_notifies_on_first_parent_candidates_within_five_minutes(
    watch: Watch,
    assigned: bool,
) -> None:
    hook_notice = importlib.import_module("ci_watch.notify").hook_notice

    watch.owners(agy=True)
    watch.run(1)
    watch.run(2, "cancelled")
    watch.ci.state["jobs"]["200/1"] = []
    watch.pull(2, 102, child=601)
    watch.run(3, "failure", event="workflow_dispatch")
    watch.run(3, "failure")
    watch.pull(3, 103, child=501 if assigned else 602)
    watch.ci.state["commits"][sha(3)]["parents"].append({"sha": sha(90)})
    watch.pull(90, 190, child=501)
    summary = watch.poll(start=True)
    detail = watch.status("--incident", summary["opened"][0])
    (notice,) = detail["incidents"]
    (failure,) = notice["occurrences"]
    assert notice["baseline_sha"] == sha(1)
    assert notice["candidate_shas"] == [sha(2), sha(3)]
    assert [record["number"] for record in notice["candidates"]] == [102, 103]
    assert (failure["test_id"], failure["sha"], failure["run_id"]) == (
        NODE,
        sha(3),
        300,
    )
    latency = datetime.fromisoformat(
        notice["notification_at"]
    ) - datetime.fromisoformat(failure["completed_at"])
    assert timedelta(minutes=2) <= latency < timedelta(minutes=5)
    assert notice["delivery"]["mode"] == (
        "assigned" if assigned else "all_active_parents"
    )
    assert [bell.parent for bell in watch.bells] == ([10] if assigned else [10, 20])
    assert all(
        bell.source == "tennis-main-ci"
        and NODE in bell.bell
        and "run 300" in bell.bell
        and "#102, #103" in bell.bell
        for bell in watch.bells
    )
    assert bool(hook_notice(watch.ci.env, "agy:fake-owner-agy")) is not assigned
    assert not any(
        "/320/" in endpoint or sha(90) in endpoint for endpoint, _ in watch.requests
    )
    unknown = watch.status("--sha", sha(2))["commits"][0]["workflows"]
    assert unknown["ci.yml"][0]["reason"] == "cancelled_before_start"
    assert unknown["knowledge.yml"] == [
        {"state": "unknown", "reason": "no_push_run_observed"}
    ]


@pytest.mark.parametrize(
    ("transition", "reason"),
    [
        ("handoff_pending", "target_handoff_pending"),
        ("released", "target_released"),
        ("reservation", "target_not_accepted"),
        ("ambiguous", "candidate_parent_ambiguous"),
        ("handed_off", None),
    ],
)
def test_main_ci_waits_for_the_matched_parent(
    watch: Watch, transition: str, reason: str | None
) -> None:
    registry = watch.owners()
    storage = importlib.import_module("board.storage")
    access = importlib.import_module("board.access")
    storage.Store(storage.directory(watch.ci.env)).migrate_sessions(
        access.registry(watch.ci.env), now=watch.now
    )
    state = importlib.import_module("parent.state")
    store = state.Store(registry.parent)
    with store.locked():
        first, target = store.parents["o/r#10"], store.parents["o/r#20"]
        if transition in {"handoff_pending", "released"}:
            target.update(session=first["session"], status=transition)
        elif transition == "reservation":
            target["session"] = "dispatcher-reservation:test-reservation"
        else:
            target.update(generation=2, assignment_origin="handoff")
        if transition == "ambiguous":
            first["tasks"]["20"] = {"branch": "other-branch"}
        state.confirm_owner_mode(first, "manual")
        state.confirm_owner_mode(target, "manual")
        store.save()
        store.migrate()

    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=20)
    result = watch.poll(start=True)
    if reason is not None:
        assert not watch.bells
        (pending,) = result["pending_delivery"]
        assert pending["reason"] == reason
        with store.locked():
            first, target = store.parents["o/r#10"], store.parents["o/r#20"]
            first["tasks"].pop("20", None)
            target.update(session="codex:fake-owner-two", status="active", generation=3)
            state.confirm_owner_mode(target, "manual")
            store.save()
        assert watch.poll()["pending_delivery"] == []
    assert [(bell.parent, bell.owner_session) for bell in watch.bells] == [
        (20, "codex:fake-owner-two")
    ]
    assert watch.poll()["pending_delivery"] == []
    assert len(watch.bells) == 1


def test_main_watch_deduplicates_until_the_same_test_passes_on_a_later_sha(
    watch: Watch,
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    (identifier,) = watch.poll(start=True)["opened"]
    watch.run(2, attempt=2, log=PASS_LOG)
    watch.run(3, "failure", job="CPU tests (3)")
    watch.run(4)
    watch.artifact(4, {NODE + "[different]": "passed", NODE: "skipped"})
    assert watch.poll()["opened"] == []
    (record,) = watch.status()["incidents"]
    assert record["id"] == identifier
    assert [failure["sha"] for failure in record["occurrences"]] == [sha(2), sha(3)]
    assert [failure["job"] for failure in record["occurrences"]] == [
        "CPU tests (0)",
        "CPU tests (3)",
    ]
    assert len(watch.bells) == 1
    assert record["recovery"] is None
    watch.run(5, job="CPU tests (7)")
    watch.artifact(5, {NODE: "passed"}, shard=7)
    watch.run(6, "failure")
    (new,) = watch.poll()["opened"]
    first, recurring = watch.status()["incidents"]
    assert (first["id"], recurring["id"]) == (identifier, new)
    assert first["recovery"]["test_id"] == NODE
    assert first["recovery"]["sha"] == sha(5)
    assert first["recovery"]["artifact_id"] == 50007
    assert recurring["recovery"] is None
    calls = len(watch.bells)
    watch.poll()
    assert len(watch.bells) == calls
    assert watch.artifact_reads.count("repos/o/r/actions/artifacts/50007/zip") == 1


def test_main_watch_observes_knowledge_push_with_its_own_baseline(watch: Watch) -> None:
    watch.run(1, workflow="knowledge.yml", job="knowledge")
    watch.run(2)
    watch.run(3, "failure", workflow="knowledge.yml", job="knowledge")
    watch.pull(2, 102, child=501)
    (identifier,) = watch.poll("--detect-only", start=True)["opened"]
    (notice,) = watch.status("--incident", identifier)["incidents"]
    assert notice["baseline_sha"] == sha(1)
    assert notice["occurrences"][0]["workflow"] == "knowledge.yml"
    assert notice["candidates"][0]["number"] == 102
    watch.run(4, log=PASS_LOG)
    watch.poll("--detect-only")
    assert watch.status("--incident", identifier)["incidents"][0]["recovery"] is None
    watch.run(5, workflow="knowledge.yml", job="knowledge", log=PASS_LOG)
    watch.poll("--detect-only")
    assert watch.status("--incident", identifier)["incidents"][0]["recovery"][
        "sha"
    ] == sha(5)


def test_main_watch_records_an_unavailable_log_and_resumes(watch: Watch) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    other = "tests/test_other.py::test_other"
    watch.ci.state["jobs"]["200/1"].append(
        watch.ci.job(200, 2, 1, 200002, "CPU tests (1)", "failure", "Test")
    )
    watch.ci.state["logs"]["200002"] = (
        f"FAILED {other} - AssertionError: expected shape"
    )
    path = "repos/o/r/actions/jobs/200002/logs"
    watch.ci.state["errors"][path] = "HTTP 404: job log unavailable"
    assert watch.poll(start=True, code=1)["errors"] == [
        {"endpoint": path, "reason": "HTTP 404: job log unavailable"}
    ]
    snapshot = watch.status("--sha", sha(2))
    (notice,) = snapshot["incidents"]
    assert notice["occurrences"][0]["test_id"] == NODE
    assert notice["candidates"][0]["number"] == 102
    assert len(watch.bells) == 1
    run = snapshot["commits"][0]["workflows"]["ci.yml"][0]
    assert (run["state"], run["reason"]) == ("failure", "job_logs_unavailable")
    assert run["log_errors"]["200002"]["endpoint"] == path
    watch.requests.clear()
    del watch.ci.state["errors"][path]
    overview = watch.poll()
    assert overview["errors"] == [] and len(overview["opened"]) == 1
    assert sorted(
        row["occurrences"][0]["test_id"] for row in watch.status()["incidents"]
    ) == [other, NODE]
    assert (
        watch.status("--sha", sha(2))["commits"][0]["workflows"]["ci.yml"][0][
            "log_errors"
        ]
        == {}
    )
    assert len(watch.bells) == 2
    assert not any("/attempts/" in endpoint for endpoint, _ in watch.requests)


def test_main_watch_gets_new_runs_while_retrying_old_missing_logs(
    watch: Watch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch.run(1)
    watch.run(2, "failure")
    old_day = watch.ci.state["commits"][sha(1)]["commit"]["committer"]["date"][:10]
    old_log = "repos/o/r/actions/jobs/200001/logs"
    watch.ci.state["errors"][old_log] = "HTTP 404"
    watch.poll("--detect-only", start=True, code=1)
    original_calls = watch.ci.endpoints().count(old_log)
    watch.now += timedelta(days=4)
    monkeypatch.setattr(
        importlib.import_module("ci_watch.cli"),
        "datetime",
        SimpleNamespace(now=lambda zone: watch.now),
    )
    watch.run(3, "failure")
    historical = (
        "repos/o/r/actions/workflows/ci.yml/runs?branch=main&event=push"
        f"&created={old_day}&per_page=100&page=1"
    )
    # The older scan can hit the search cap while the recent feed remains usable.
    watch.ci.state["overrides"][historical] = {"total_count": 1000, "workflow_runs": []}
    result = watch.poll("--detect-only", code=1)
    assert any("1000-result cap" in row["reason"] for row in result["errors"])
    (identifier,) = result["opened"]
    assert watch.status("--incident", identifier)["incidents"][0]["occurrences"][0][
        "sha"
    ] == sha(3)
    assert watch.ci.endpoints().count(old_log) == original_calls + 1


def test_main_watch_refolds_late_pass_and_recurrence_like_one_poll(
    watch: Watch,
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    watch.run(3, None)
    watch.run(4, "failure")
    watch.pull(4, 104, child=501)
    (first,) = watch.poll(start=True)["opened"]
    assert len(watch.bells) == 1
    assert len(watch.status()["incidents"][0]["occurrences"]) == 2
    watch.run(3)
    watch.artifact(3, {NODE: "passed"})
    (recurrence,) = watch.poll()["opened"]
    assert recurrence != first
    assert len(watch.bells) == 2 and "run 400" in watch.bells[1].bell

    path = str(watch.ci.tmp / "single-poll")
    watch.command(
        "--state-dir",
        path,
        "watch",
        "--repo",
        "o/r",
        "--start-sha",
        sha(1),
        "--detect-only",
    )
    late = watch.status()["incidents"]
    together = watch.command("--state-dir", path, "main-status")["incidents"]

    def evidence(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [
            (
                row["id"],
                [item["sha"] for item in row["occurrences"]],
                row["recovery"]["sha"] if row["recovery"] else None,
            )
            for row in rows
        ]

    assert (
        evidence(late)
        == evidence(together)
        == [
            (first, [sha(2)], sha(3)),
            (recurrence, [sha(4)], None),
        ]
    )
    assert watch.poll()["opened"] == []
    assert len(watch.bells) == 2


def test_main_watch_keeps_notice_when_earlier_failure_arrives(watch: Watch) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, None)
    watch.run(3, "failure")
    watch.pull(3, 103, child=501)
    (sent,) = watch.poll(start=True)["opened"]
    watch.run(2, "failure")
    assert watch.poll()["opened"] == []
    (record,) = watch.status("--incident", sent)["incidents"]
    assert [failure["sha"] for failure in record["occurrences"]] == [sha(2), sha(3)]
    assert record["notice_ids"] == [sent] and len(watch.bells) == 1


def test_main_watch_recovers_collection_only_from_the_affected_file(
    watch: Watch,
) -> None:
    watch.run(1)
    path = NODE.split("::")[0]
    watch.run(2, "failure", log=f"ERROR {path} - ImportError: unavailable module")
    (identifier,) = watch.poll("--detect-only", start=True)["opened"]
    watch.run(3)
    watch.artifact(3, {"tests/test_scene_extra.py::test_passed": "passed"})
    watch.poll("--detect-only")
    assert watch.status("--incident", identifier)["incidents"][0]["recovery"] is None
    watch.run(4, job="CPU tests (7)")
    watch.artifact(4, {NODE: "passed"}, shard=7)
    watch.poll("--detect-only")
    (record,) = watch.status("--incident", identifier)["incidents"]
    assert record["occurrences"][0]["scope"] == "pytest_collection"
    proof = record["recovery"]
    assert (proof["scope"], proof["test_id"], proof["nodeid"], proof["sha"]) == (
        "pytest_collection",
        path,
        NODE,
        sha(4),
    )


def test_main_watch_rejects_measurement_from_different_attempt(watch: Watch) -> None:
    watch.run(1)
    watch.run(2, "failure")
    (identifier,) = watch.poll("--detect-only", start=True)["opened"]
    watch.run(3, attempt=2)
    watch.ci.state["attempts"]["300/1"] = {
        **watch.ci.state["attempts"]["300/2"],
        "run_attempt": 1,
        "conclusion": "cancelled",
    }
    watch.ci.state["jobs"]["300/1"] = []
    watch.artifact(3, {NODE: "passed"}, attempt=2, evidence_attempt=1)
    poll = watch.poll("--detect-only", code=1)
    assert (
        "CPU measurement SHA/run/attempt/job/shard mismatch"
        in poll["errors"][0]["reason"]
    )
    state = watch.status("--incident", identifier)
    assert state["incidents"][0]["recovery"] is None
    assert state["recovery_evidence_errors"][0]["job_id"] == 300002


def test_main_watch_reads_existing_postgres_verbose_outcome(watch: Watch) -> None:
    postgres = "PostgreSQL analytics integration tests"
    watch.run(1, job=postgres)
    watch.run(2, "failure", job=postgres)
    (identifier,) = watch.poll("--detect-only", start=True)["opened"]
    watch.run(
        3, job=postgres, log=f"2026-12-01T00:05:00.0000000Z {NODE} PASSED [ 20%]\n"
    )
    watch.poll("--detect-only")
    proof = watch.status("--incident", identifier)["incidents"][0]["recovery"]
    assert (proof["evidence_kind"], proof["line"], proof["nodeid"]) == (
        "job_log",
        1,
        NODE,
    )


def test_main_watch_uses_system_dependency_measurement_only(watch: Watch) -> None:
    system = "System dependency tests"
    watch.run(1, job=system)
    watch.run(2, "failure", job=system)
    (identifier,) = watch.poll("--detect-only", start=True)["opened"]
    watch.run(3, job=system)
    watch.ci.state["jobs"]["300/1"].append(
        watch.ci.job(300, 3, 1, 300002, "CPU tests (0)", "success", "Test")
    )
    watch.artifact(3, {NODE: "skipped"})
    watch.artifact(3, {NODE: "passed"}, shard=10, system=True)
    watch.poll("--detect-only")
    proof = watch.status("--incident", identifier)["incidents"][0]["recovery"]
    assert (proof["artifact_id"], proof["job_id"], proof["nodeid"]) == (
        30010,
        300001,
        NODE,
    )
    assert watch.artifact_reads == ["repos/o/r/actions/artifacts/30010/zip"]


def test_main_watch_agy_lists_and_acknowledges_each_pinned_notice(
    watch: Watch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notify = importlib.import_module("ci_watch.notify")
    identity = "agy:fake-owner-agy"
    monkeypatch.setattr(notify, "session_identity", lambda env: identity)
    watch.owners(agy=True)
    watch.run(1)
    other = "tests/test_other.py::test_other"
    watch.run(
        2,
        "failure",
        log=f"FAILED {NODE} - AssertionError: one\nFAILED {other} - AssertionError: two",
    )
    assert len(watch.poll(start=True)["pending_delivery"]) == 2
    watch.run(3)
    watch.artifact(3, {NODE: "passed", other: "skipped"})
    watch.poll()
    received = notify.hook_notice(watch.ci.env, identity)
    assert NODE in received and other in received and "回復記録あり" in received
    assert received.count("[main-ci:") == 2
    status = watch.status()
    recovered = next(row["id"] for row in status["incidents"] if row["recovery"])
    assert watch.command("main-ack", "--incident", recovered)["acknowledged"] == 1
    assert NODE not in notify.hook_notice(watch.ci.env, identity)
    assert other in notify.hook_notice(watch.ci.env, identity)
    assert len(watch.status()["pending_delivery"]) == 1
    watch.owners(agy=True, agy_generation=2)
    assert notify.hook_notice(watch.ci.env, identity) == ""


def test_handoff_preserves_only_the_target_parents_pending_main_ci_receipt(
    watch: Watch, monkeypatch: pytest.MonkeyPatch
) -> None:
    notify = importlib.import_module("ci_watch.notify")
    ownership = importlib.import_module("parent.notification_owners")
    state = importlib.import_module("parent.state")
    outgoing, incoming = "agy:fake-owner-agy", "codex:fake-owner-two"
    registry = state.Store(watch.owners(agy=True).parent)
    storage = importlib.import_module("board.storage")
    with registry.ownership(), registry.locked():
        storage.Store(storage.directory(watch.ci.env)).migrate_sessions(
            registry.ownership_index()
        )
        for parent in (10, 40):
            row = registry.parents[f"o/r#{parent}"]
            row["session"] = outgoing
            state.confirm_owner_mode(row, "manual")
        state.confirm_owner_mode(registry.parents["o/r#20"], "manual")
        registry.save()
    watch.run(1)
    watch.run(2, "failure")
    (incident,) = watch.poll(start=True)["opened"]
    assert [bell.parent for bell in watch.bells] == [20]
    assert all(
        f"担当親 #{n}" in notify.hook_notice(watch.ci.env, outgoing) for n in (10, 40)
    )
    with registry.ownership(), registry.locked():
        row = registry.parents["o/r#40"]
        saved = registry.parents["o/r#10"].copy()
        ownership.transfer(row, incoming, 2)
        row.update(session=incoming, generation=2, assignment_origin="handoff")
        state.set_assignment_status(row, "active", mode="manual")
        registry.save()

    assert notify.status(watch.ci.env, incoming, "o/r", 20) == {}
    assert notify.status(watch.ci.env, incoming, "o/r", 40) == {
        "main_ci_pending": [{"id": incident, "parent": 40, "generation": 2}]
    }
    assert notify.status(watch.ci.env, outgoing, "o/r", 40) == {}
    context = notify.hook_notice(watch.ci.env, incoming)
    assert "担当親 #40" in context and "担当親 #10" not in context
    assert (
        incoming.partition(":")[2] not in context
        and str(registry.directory) not in context
    )

    monkeypatch.setattr(notify, "session_identity", lambda _env: outgoing)
    with (
        closing(notify.WatchStore(watch.ci.local / "main")) as outbox,
        pytest.raises(ValueError, match="no unacknowledged"),
    ):
        notify.acknowledge(watch.ci.env, outbox, incident, parent=40)
    monkeypatch.setattr(notify, "session_identity", lambda _env: incoming)
    assert (
        watch.command("main-ack", "--incident", incident, "--parent", "40")[
            "acknowledged"
        ]
        == 1
    )
    assert notify.hook_notice(watch.ci.env, incoming) == ""
    assert "担当親 #10" in notify.hook_notice(watch.ci.env, outgoing)
    result = watch.status("--incident", incident)
    targets = {r["parent"]: r for r in result["incidents"][0]["delivery"]["targets"]}
    assert (
        targets[40]["state"] == "acknowledged"
        and targets[40]["acknowledged_generation"] == 2
    )
    assert targets[10]["state"] == "awaiting_hook" and len(watch.bells) == 1
    assert registry.read_record("o/r#10") == saved


@pytest.mark.parametrize("engine", ["claude", "codex", "agy"])
def test_parent_status_reports_inherited_main_ci_for_the_verified_engine(
    parent_env: ParentEnv, engine: str
) -> None:
    p = parent_env
    p.cli("register")
    p.migrate_board()
    outgoing = f"claude:{p.env['CLAUDE_CODE_SESSION_ID']}"
    store, incident, _ = notice_fixture(p.env, 1, outgoing, "notification_uncertain")
    store.close()
    note = p.note("CIの確認を次の担当に渡す。")
    p.cli("handoff", "--note-file", note)
    with ExitStack() as stack:
        tui = None
        if engine == "agy":
            tui = stack.enter_context(foreground(p.root / "agy-home"))
            assert tui.lock(ROOT)
            tui.metadata(ROOT)
        receiver = (
            {"CLAUDE_CODE_SESSION_ID": "receiving-claude"}
            if engine == "claude"
            else {
                "CLAUDE_CODE_SESSION_ID": "",
                "CODEX_SESSION_ID": "receiving-codex",
            }
        )

        def cli(parent: str, *args: str) -> dict[str, Any]:
            if tui is None:
                result = p.cli(*args, parent=parent, extra=receiver)
            else:
                result = tui.run(
                    "-m:parent",
                    "--repo",
                    "o/r",
                    "--parent",
                    parent,
                    *args,
                    env=_agy_env(p.env),
                    cwd=p.repo,
                )
            return cast(dict[str, Any], _value(result))

        cli("2", "register", "--summary", "後任の作業")
        cli("1", "handoff", "--accept", "--note-file", note)
        sibling, current = cli("2", "status"), cli("1", "status")
        assert sibling["current_session_is_owner"] is True
        assert current["current_session_is_owner"] is True
        assert "main_ci_pending" not in sibling
        assert current.get("main_ci_pending") == [
            {"id": incident["id"], "parent": 1, "generation": 2}
        ]
    assert "main_ci_pending" not in _value(p.cli("status"))


@pytest.mark.parametrize(
    ("generation", "claude_owner"),
    [(2, "claude:fake-owner-one"), (1, "claude:fake-owner-replacement")],
    ids=["new-generation", "new-session"],
)
def test_main_watch_does_not_redeliver_to_a_replaced_parent(
    watch: Watch,
    generation: int,
    claude_owner: str,
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    watch.delivery = watch.result(False, "route_unavailable", True)
    (notice,) = watch.poll(start=True)["pending_delivery"]
    assert notice["targets"] == [{"parent": 10, "state": "route_unavailable"}]
    watch.owners(generation=generation, claude_owner=claude_owner)
    watch.delivery = watch.result(True)
    (notice,) = watch.poll()["pending_delivery"]
    assert notice["targets"] == [{"parent": 10, "state": "owner_changed"}]
    assert len(watch.bells) == 1


def test_main_watch_retries_known_unsent_with_the_same_key(watch: Watch) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    watch.delivery = watch.result(False, "receiver_not_accepting", True)
    assert watch.poll(start=True)["pending_delivery"]
    watch.delivery = watch.result(True)
    assert watch.poll()["pending_delivery"] == []
    watch.poll()
    before, after = watch.bells
    assert before.idempotency_key == after.idempotency_key


@pytest.mark.parametrize("pinned", [False, True], ids=["new-notice", "saved-target"])
def test_main_watch_keeps_polling_when_parent_registry_path_is_invalid(
    watch: Watch, monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    watch.delivery = watch.result(False, "receiver_not_accepting", True)
    options = () if pinned else ("--detect-only",)
    before = watch.poll(*options, start=True)
    (identifier,) = before["opened"]
    watch.run(3, None)

    state = ("--state-dir", str(watch.ci.local))
    with monkeypatch.context() as patch:
        patch.setenv("XDG_STATE_HOME", "relative-state")
        result = watch.command(*state, "watch", "--repo", "o/r")
        detail = watch.command(*state, "main-status", "--incident", identifier)

    assert result["head_sha"] == sha(3) != before["head_sha"]
    assert result["errors"] == []
    assert detail["last_poll"] == result
    delivery = detail["incidents"][0]["delivery"]
    if pinned:
        (target,) = delivery["targets"]
        assert (target["state"], target["retryable"]) == ("route_unavailable", True)
    else:
        assert delivery["mode"] == delivery["reason"] == "parent_registry_unavailable"
        assert delivery["targets"] == []
    assert len(watch.bells) == int(pinned)

    watch.delivery = watch.result(True)
    assert watch.poll()["pending_delivery"] == []
    assert [bell.parent for bell in watch.bells] == ([10, 10] if pinned else [10])
    if pinned:
        first, retry = watch.bells
        assert first.idempotency_key == retry.idempotency_key


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("generation", None, id="missing-generation"),
        pytest.param("generation", True, id="boolean-generation"),
        pytest.param("parent", None, id="missing-parent"),
        pytest.param("parent", [10], id="noninteger-parent"),
        pytest.param("owner", [], id="nontext-owner"),
        pytest.param("engine", 1, id="nontext-engine"),
    ],
)
def test_main_watch_keeps_invalid_saved_targets_retryable(
    watch: Watch, field: str, value: object
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.delivery = watch.result(False, "receiver_not_accepting", True)
    before = watch.poll(start=True)
    (identifier,) = before["opened"]
    watch_store = importlib.import_module("ci_watch.watch_store").WatchStore
    with closing(watch_store(watch.ci.local / "main")) as store, store.db:
        notice = store.get("notice", identifier)
        invalid, _ = notice["delivery"]["targets"]
        assert invalid["parent"] == 10
        if value is None:
            del invalid[field]
        else:
            invalid[field] = value
        store.put("notice", identifier, notice)

    if field == "parent":
        (pending,) = watch.status("--incident", identifier)["pending_delivery"]
        assert pending["targets"] == [
            {"parent": None, "state": "receiver_not_accepting"},
            {"parent": 20, "state": "receiver_not_accepting"},
        ]

    watch.run(3, None)
    watch.delivery = watch.result(True)
    result = watch.poll()
    detail = watch.status("--incident", identifier)
    assert result["head_sha"] == sha(3) != before["head_sha"]
    assert result["errors"] == []
    assert detail["last_poll"] == result
    invalid, delivered = detail["incidents"][0]["delivery"]["targets"]
    parent = None if field == "parent" else 10
    assert (invalid["parent"], invalid["state"], invalid["retryable"]) == (
        parent,
        "route_unavailable",
        True,
    )
    (pending,) = result["pending_delivery"]
    assert pending["targets"] == [{"parent": parent, "state": "route_unavailable"}]
    assert (delivered["parent"], delivered["state"]) == (20, "notified")
    assert [bell.parent for bell in watch.bells] == [10, 20, 20]


@pytest.mark.parametrize("raised", [True, False], ids=["exception", "not-retryable"])
def test_main_watch_does_not_retry_without_proof_of_non_delivery(
    watch: Watch, raised: bool
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    private_detail = "private transport failure /private/fixture"
    if raised:
        watch.delivery = RuntimeError(private_detail)
    else:
        watch.delivery = watch.result(False, "route_unavailable")

    identifier = watch.poll(start=True)["opened"][0]
    watch.delivery = watch.result(True)
    watch.poll()
    detail = watch.status("--incident", identifier)
    (target,) = detail["incidents"][0]["delivery"]["targets"]
    assert target["state"] == (
        "notification_uncertain" if raised else "route_unavailable"
    )
    assert not target["retryable"]
    assert len(watch.bells) == 1
    assert private_detail not in json.dumps(detail)


def test_main_watch_rejects_private_notice_before_delivery(watch: Watch) -> None:
    watch.owners()
    watch.run(1)
    watch.run(
        2, "failure", log=f"FAILED /private/fixture/{NODE} - AssertionError: fail"
    )
    watch.pull(2, 102, child=501)

    identifier = watch.poll(start=True)["opened"][0]
    (target,) = watch.status("--incident", identifier)["incidents"][0]["delivery"][
        "targets"
    ]
    assert target["state"] == "notice_contains_private_text"
    assert not target["retryable"]
    assert not watch.bells


def test_main_watch_does_not_borrow_a_receiver_for_a_separate_registry(
    watch: Watch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = watch.owners()
    other = tmp_path / "separate-parents"
    other.mkdir(mode=0o700)
    (other / registry.name).write_bytes(registry.read_bytes())
    notify = importlib.import_module("ci_watch.notify")
    parent_store = importlib.import_module("parent.state").Store
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)

    with monkeypatch.context() as patch:
        patch.setattr(notify, "registry_store", lambda env: parent_store(other))
        (notice,) = watch.poll(start=True)["pending_delivery"]

    assert notice["targets"] == [{"parent": 10, "state": "route_unavailable"}]
    assert not watch.bells
    assert watch.poll()["pending_delivery"] == []
    assert [bell.parent for bell in watch.bells] == [10]


def test_main_watch_resumes_notices_saved_before_shared_delivery(
    watch: Watch, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch.owners(agy=True)
    watch.run(1)
    watch.run(2, "failure")
    identifier = watch.poll("--detect-only", start=True)["opened"][0]
    owners = {
        10: "claude:fake-owner-one",
        20: "codex:fake-owner-two",
        40: "agy:fake-owner-agy",
    }
    states = {10: "pending", 20: "receiver_not_accepting", 40: "awaiting_hook"}
    at = watch.now.isoformat()
    # Store the old notice JSON directly, without using the new delivery path.
    targets = [
        {
            "parent": parent,
            "owner": hashlib.sha256(identity.encode()).hexdigest(),
            "engine": identity.split(":")[0],
            "generation": 1,
            "state": states[parent],
            "retryable": parent != 40,
            **({"attempted_at": at} if parent != 10 else {}),
        }
        for parent, identity in owners.items()
    ]
    saved = {
        "id": identifier,
        "notification_at": at,
        "delivery": {
            "mode": "all_active_parents",
            "unresolved_prs": [],
            "targets": targets,
            "reason": None,
        },
    }
    database = watch.ci.local / "main/observations.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        with db:
            updated = db.execute(
                "UPDATE main_watch SET value=? WHERE kind='notice' AND key=?",
                (json.dumps(saved), identifier),
            )
            assert updated.rowcount == 1

        (pending,) = watch.status("--incident", identifier)["pending_delivery"]
        assert {row["parent"]: row["state"] for row in pending["targets"]} == states
        (pending,) = watch.poll()["pending_delivery"]
        assert pending["targets"] == [{"parent": 40, "state": "awaiting_hook"}]
        (payload,) = db.execute(
            "SELECT value FROM main_watch WHERE kind='notice' AND key=?", (identifier,)
        ).fetchone()

    assert [bell.parent for bell in watch.bells] == [10, 20]
    for bell in watch.bells:
        identity = owners[bell.parent]
        legacy_key = f'["main-ci","{identifier}","{identity}",1]'
        assert bell.idempotency_key == hashlib.sha256(legacy_key.encode()).hexdigest()
        assert bell.bell.startswith(f"[main-ci:{identifier}] ")
    assert all(identity not in payload for identity in owners.values())
    notify = importlib.import_module("ci_watch.notify")
    monkeypatch.setattr(notify, "session_identity", lambda env: owners[40])
    assert identifier in notify.hook_notice(watch.ci.env, owners[40])
    assert watch.command("main-ack", "--incident", identifier)["acknowledged"] == 1
    assert watch.poll()["pending_delivery"] == []
    assert len(watch.bells) == 2


@pytest.mark.parametrize("engine", ["codex", "agy"])
def test_main_ci_targets_same_session_parents_independently(
    watch: Watch, monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    registry = watch.owners(agy=engine == "agy")
    storage = importlib.import_module("board.storage")
    access = importlib.import_module("board.access")
    root = storage.directory(watch.ci.env)
    storage.Store(root).migrate_sessions(access.registry(watch.ci.env), now=watch.now)
    data = json.loads(registry.read_text())
    secondary = 40 if engine == "agy" else 20
    owners = data["parents"]
    first, second = owners["o/r#10"], owners[f"o/r#{secondary}"]
    identity = second["session"]
    first["session"] = identity
    confirm = importlib.import_module("parent.state").confirm_owner_mode
    for row in (first, second):
        confirm(row, "manual")
    registry.write_text(json.dumps(data))
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    watch.pull(2, 103, child=secondary)
    watch.delivery = watch.result(False, "route_unavailable", True)

    (identifier,) = watch.poll(start=True)["opened"]
    if engine == "codex":
        assert [bell.parent for bell in watch.bells] == [10, secondary]
        assert len({bell.idempotency_key for bell in watch.bells}) == 2
        assert [bell.bell.split()[0] for bell in watch.bells] == [
            f"[main-ci:o/r#{parent}:{identifier}]" for parent in (10, secondary)
        ]
        watch.delivery = watch.result(True)
        assert watch.poll()["pending_delivery"] == []
        assert [bell.idempotency_key for bell in watch.bells[:2]] == [
            bell.idempotency_key for bell in watch.bells[2:]
        ]
        assert watch.poll()["pending_delivery"] == []
        assert len(watch.bells) == 4
    else:
        notify = importlib.import_module("ci_watch.notify")
        monkeypatch.setattr(notify, "session_identity", lambda _env: identity)
        context = notify.hook_notice(watch.ci.env, identity)
        assert "担当親 #10" in context and "担当親 #40" in context
        assert identity.partition(":")[2] not in context
        with closing(notify.WatchStore(watch.ci.local / "main")) as store:
            with pytest.raises(ValueError, match="--parent"):
                notify.acknowledge(watch.ci.env, store, identifier)
            assert store.rows("agy_receipt") == {}
        assert (
            watch.command("main-ack", "--incident", identifier, "--parent", "10")[
                "acknowledged"
            ]
            == 1
        )
        context = notify.hook_notice(watch.ci.env, identity)
        assert "担当親 #10" not in context and "担当親 #40" in context
        (pending,) = watch.status()["pending_delivery"]
        assert pending["targets"] == [{"parent": 40, "state": "awaiting_hook"}]
        assert watch.command("main-ack", "--incident", identifier)["acknowledged"] == 1
        assert watch.status()["pending_delivery"] == []


def test_legacy_main_ci_retry_reconciles_existing_codex_receipt(bells: Bells) -> None:
    env, _, calls = bells.codex("completed")
    bells.w.migrate_sessions()
    bells.w.share_session(8, 2)
    bells.w.change(8, generation=1)
    assert bells.modules.receivers.bind_receiver(env) == {"status": "bound"}
    config = Path(env["CODEX_HOME"]) / "fake.json"
    data = json.loads(config.read_text())
    queue = bells.modules.receivers.root(env) / "progression-queue"
    data["private"] = str(queue)
    config.write_text(json.dumps(data))

    owner = f"codex:{THREAD}"
    notice = {"id": "a" * 32}
    incident = {
        "id": "b" * 32,
        "candidates": [],
        "recovery": None,
        "occurrences": [
            {
                "test_id": NODE,
                "workflow": "ci.yml",
                "sha": sha(2),
                "run_id": 200,
                "attempt": 1,
            }
        ],
    }
    key = hashlib.sha256(
        f'["main-ci","{notice["id"]}","{owner}",1]'.encode()
    ).hexdigest()
    marker = f"[main-ci:{incident['id']}]"
    access = importlib.import_module("board.access")
    old_bell = bells.modules.receivers.ReceiverBell(
        repo="o/r",
        parent=2,
        assignment_id=bells.w.assignments[2].id,
        engine="codex",
        owner_session=owner,
        owner_generation=1,
        idempotency_key=key,
        bell=f"{marker} Legacy notification",
        source="tennis-main-ci",
    )
    with access.ownership_fence(env):
        assert bells.modules.notifiers.codex(env, old_bell).accepted
    path = queue / key / "task.json"
    receipt = json.loads(path.read_text())
    assert receipt["deliveries"][0]["marker"] == marker

    notify = importlib.import_module("ci_watch.notify")
    target = {
        "parent": 2,
        "engine": "codex",
        "generation": 1,
        "owner": hashlib.sha256(owner.encode()).hexdigest(),
    }
    assert notify._deliver(env, "o/r", incident, target, notice) == ("notified", False)
    assert list(queue.glob("*/task.json")) == [path]
    assert len(calls.read_text().splitlines()) == 1
    receipt = json.loads(path.read_text())
    assert receipt["deliveries"][0]["phase"] == "completed"
    assert receipt["deliveries"][0]["marker"] == marker

    fresh = {"id": "c" * 32, "send_key_version": 2}
    for parent in (2, 8):
        destination = {**target, "parent": parent}
        assert notify._deliver(env, "o/r", incident, destination, fresh) == (
            "notified",
            False,
        )
    assert notify._deliver(env, "o/r", incident, target, notice) == ("notified", False)
    assert len(calls.read_text().splitlines()) == 3
    receipts = [json.loads(entry.read_text()) for entry in queue.glob("*/task.json")]
    assert {entry["deliveries"][0]["marker"] for entry in receipts} == {
        marker,
        f"[main-ci:o/r#2:{fresh['id']}]",
        f"[main-ci:o/r#8:{fresh['id']}]",
    }


@pytest.mark.parametrize(
    "ack_before_handoff", [False, True], ids=["queued", "receipted"]
)
def test_handoff_preserves_unreceived_main_ci_after_codex_enqueues(
    bells: Bells, ack_before_handoff: bool
) -> None:
    env, _, calls = bells.codex()
    bells.w.migrate_sessions()
    bells.w.share_session(8, 2)
    assert bells.modules.receivers.bind_receiver(env) == {"status": "bound"}
    queue = bells.modules.receivers.root(env) / "progression-queue"
    config = Path(env["CODEX_HOME"]) / "fake.json"
    data = json.loads(config.read_text())
    data["private"] = str(queue)
    config.write_text(json.dumps(data))
    owner, incoming = f"codex:{THREAD}", "claude:board-owner-1"
    notify = importlib.import_module("ci_watch.notify")
    state = importlib.import_module("parent.state")
    owner_history = importlib.import_module("parent.notification_owners")
    registry = state.Store(bells.w.labels.registry.parent)
    outbox, incident, notice = notice_fixture(env, 2, owner, "pending")

    def acknowledge(env: dict[str, str]) -> None:
        response = subprocess.run(
            [
                sys.executable,
                "-m",
                "ci_watch",
                "main-ack",
                "--incident",
                incident["id"],
                "--parent",
                "2",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert _value(response)["acknowledged"] == 1

    with closing(outbox):
        notify.notify(env, outbox, "o/r", incident, notice)
        initial = outbox.get("notice", notice["id"])
        assert initial["delivery"]["targets"][0]["state"] == "notified"
        key = hashlib.sha256(
            json.dumps(
                ["main-ci", "o/r", 2, notice["id"], owner, 1], separators=(",", ":")
            ).encode()
        ).hexdigest()
        task_path = queue / key / "task.json"
        task = task_path.read_bytes()
        (delivery,) = json.loads(task)["deliveries"]
        assert (
            delivery["phase"] == "queued"
            and delivery["queue_id"]
            and not delivery.get("turn_id")
        )
        before = calls.read_bytes()
        if ack_before_handoff:
            acknowledge(env)

        with registry.ownership(), registry.locked():
            row = registry.parents["o/r#2"]
            state.confirm_owner_mode(registry.parents["o/r#1"], "manual")
            owner_history.transfer(row, incoming, 2)
            row.update(session=incoming, generation=2, assignment_origin="handoff")
            state.set_assignment_status(row, "active", mode="manual")
            registry.save()
        recipient = bells.w.env(1)
        assert notify.status(recipient, incoming, "o/r", 1) == {}
        assert notify.status(env, owner, "o/r", 2) == {}
        pending = notify.status(recipient, incoming, "o/r", 2)
        assert pending == (
            {}
            if ack_before_handoff
            else {
                "main_ci_pending": [
                    {"id": incident["id"], "parent": 2, "generation": 2}
                ]
            }
        )
        if not ack_before_handoff:
            assert "担当親 #2" in notify.hook_notice(recipient, incoming)
            notify.notify(recipient, outbox, "o/r", incident, notice)
            assert outbox.get("notice", notice["id"]) == initial
            assert calls.read_bytes() == before and task_path.read_bytes() == task
            acknowledge(recipient)
        assert notify.status(recipient, incoming, "o/r", 2) == {}
        notify.notify(env, outbox, "o/r", incident, notice)
        assert list(queue.glob("*/task.json")) == [task_path]
        assert calls.read_bytes() == before and task_path.read_bytes() == task
        assert outbox.get("notice", notice["id"]) == initial
        view = notify.delivery_view(outbox, initial)["targets"][0]
        assert view["state"] == "acknowledged"
        assert view["generation"] == 1
        assert view["acknowledged_generation"] == (1 if ack_before_handoff else 2)


def test_main_watch_revalidates_only_mutable_feeds_and_persists_rate_limit(
    watch: Watch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch_source = importlib.import_module("ci_watch.watch_source")

    fake_time = watch.now.timestamp()
    monkeypatch.setattr(watch_source, "time", SimpleNamespace(time=lambda: fake_time))
    watch.run(1)
    watch.poll("--detect-only", start=True)
    watch.requests.clear()
    watch.poll("--detect-only")
    assert [code for _, code in watch.requests] == [304, 304, 304]
    ref = "repos/o/r/git/ref/heads/main"
    watch.http_errors[ref] = (429, {"retry-after": "180"}, "{}")
    assert (
        "secondary rate limit"
        in watch.poll("--detect-only", code=1)["errors"][0]["reason"]
    )
    watch.requests.clear()
    watch.http_errors.clear()
    assert (
        "rate limit until" in watch.poll("--detect-only", code=1)["errors"][0]["reason"]
    )
    assert watch.requests == []
    fake_time += 181
    assert watch.poll("--detect-only")["errors"] == []
