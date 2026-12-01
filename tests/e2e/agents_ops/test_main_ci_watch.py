"""Exercise watch and status through fake Actions, real local state and fake bells."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlsplit

import pytest

from tests.e2e.agents_ops.fake_ci_gh import response
from tests.e2e.agents_ops.test_ci_watch import CIEnv, sha
from tests.e2e.agents_ops.test_ci_watch import ci as ci

NODE = "tests/test_scene.py::test_tracks"
PASS_LOG = f"2026-12-01T00:05:00.0000000Z ===== short test summary info =====\n2026-12-01T00:05:00.0000000Z PASSED {NODE}\n"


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
        monkeypatch.setattr(notifiers, "claude", self.send)
        monkeypatch.setattr(notifiers, "codex", self.send)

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

    def send(self, env: dict[str, str], bell: Any) -> Any:
        assert env["XDG_STATE_HOME"] == self.ci.env["XDG_STATE_HOME"]
        self.bells.append(bell)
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

    def owners(self, *, generation: int = 1, agy: bool = False) -> None:
        ensure_name = importlib.import_module("board.names").ensure_name
        storage = importlib.import_module("board.storage")
        root = storage.directory(self.ci.env)
        registry = root.parent / "parent-sessions/registry.json"
        registry.parent.mkdir(parents=True, exist_ok=True)
        parents = {
            "o/r#10": {
                "session": "claude:fake-owner-one",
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
                "generation": 1,
                "tasks": {},
                "reviews": [],
            }
        registry.write_text(json.dumps({"version": 1, "parents": parents}))
        with storage.Store(root).transaction() as connection:
            for parent in (10, 20, 40) if agy else (10, 20):
                ensure_name(connection, "o/r", parent, str(parent), now=self.now)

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
    agy_notice = importlib.import_module("ci_watch.notify").agy_notice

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
        NODE in bell.bell and "run 300" in bell.bell and "#102, #103" in bell.bell
        for bell in watch.bells
    )
    assert bool(agy_notice(watch.ci.env, "agy:fake-owner-agy")) is not assigned
    assert not any(
        "/320/" in endpoint or sha(90) in endpoint for endpoint, _ in watch.requests
    )
    unknown = watch.status("--sha", sha(2))["commits"][0]["workflows"]
    assert unknown["ci.yml"][0]["reason"] == "cancelled_before_start"
    assert unknown["knowledge.yml"] == [
        {"state": "unknown", "reason": "no_push_run_observed"}
    ]


def test_main_watch_deduplicates_until_the_same_test_passes_on_a_later_sha(
    watch: Watch,
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    (identifier,) = watch.poll(start=True)["opened"]
    watch.run(2, attempt=2, log=PASS_LOG)
    watch.run(3, "failure")
    watch.run(4, log=PASS_LOG.replace(NODE, NODE + "[different]") + f"SKIPPED {NODE}\n")
    assert watch.poll()["opened"] == []
    (record,) = watch.status()["incidents"]
    assert record["id"] == identifier
    assert [failure["sha"] for failure in record["occurrences"]] == [sha(2), sha(3)]
    assert len(watch.bells) == 1
    assert record["recovery"] is None
    watch.run(5, log=PASS_LOG, job="CPU tests (7)")
    watch.run(6, "failure")
    (new,) = watch.poll()["opened"]
    first, recurring = watch.status()["incidents"]
    assert (first["id"], recurring["id"]) == (identifier, new)
    assert first["recovery"]["test_id"] == NODE
    assert first["recovery"]["sha"] == sha(5)
    assert first["recovery"]["line"] == 2
    assert recurring["recovery"] is None
    calls = len(watch.bells)
    watch.poll()
    assert len(watch.bells) == calls
    assert watch.ci.endpoints().count("repos/o/r/actions/jobs/500001/logs") == 1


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
    watch.run(1)
    watch.run(2, "failure")
    path = "repos/o/r/actions/jobs/200001/logs"
    watch.ci.state["errors"][path] = "job log unavailable"
    assert watch.poll("--detect-only", start=True, code=1)["errors"] == [
        {"endpoint": path, "reason": "job log unavailable"}
    ]
    snapshot = watch.status("--sha", sha(2))
    assert snapshot["incidents"] == []
    assert (
        snapshot["commits"][0]["workflows"]["ci.yml"][0]["reason"]
        == "attempt_evidence_unavailable"
    )
    del watch.ci.state["errors"][path]
    overview = watch.poll("--detect-only")
    assert overview["errors"] == [] and len(overview["opened"]) == 1
    assert (
        watch.status("--sha", sha(2))["commits"][0]["workflows"]["ci.yml"][0]["state"]
        == "failure"
    )


def test_main_watch_does_not_redeliver_to_a_replaced_parent_generation(
    watch: Watch,
) -> None:
    watch.owners()
    watch.run(1)
    watch.run(2, "failure")
    watch.pull(2, 102, child=501)
    watch.delivery = watch.result(False, "route_unavailable", True)
    (notice,) = watch.poll(start=True)["pending_delivery"]
    assert notice["targets"] == [{"parent": 10, "state": "route_unavailable"}]
    watch.owners(generation=2)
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
