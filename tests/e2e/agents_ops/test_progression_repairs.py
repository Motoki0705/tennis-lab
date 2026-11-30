"""The progression consumes #2175's actual manual resume and dispatcher notices."""

from __future__ import annotations

import fcntl
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e.agents_ops.test_manual_worker_runs import latest, store, task
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_repair_workers import creating_worker
from tests.support.agents_ops.runtime_dev import use_repository


def live_adapter(p: ParentEnv, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A progression state whose PR 42 is owned by p's creating manual worker."""
    authorization = importlib.import_module("parent.execution").authorization
    GitHub = importlib.import_module("parent.github").GitHub
    ParentSession = importlib.import_module("parent.session").ParentSession
    progression = importlib.import_module("lib.ops_review.progression")
    new_state, save = progression.new_state, progression.save
    LiveBackend = importlib.import_module(
        "lib.ops_review.progression_backend"
    ).LiveBackend

    first = creating_worker(p)
    before = json.loads((first / "result.json").read_text())
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    api = importlib.import_module("parent.manual_workers")
    monkeypatch.setattr(api, "RUNNER", p.root / "fake-runner")
    registry = store(p)
    monkeypatch.setenv("MANUAL_STATE_DIR", str(registry.directory))
    monkeypatch.setenv("MANUAL_RUNNER_CALLS", str(p.root / "runner-calls.jsonl"))
    monkeypatch.setenv("MANUAL_RUNNER_PROMPTS", str(p.root / "runner-prompts.jsonl"))
    identity = "claude:" + p.env["CLAUDE_CODE_SESSION_ID"]
    with registry.locked():
        session = ParentSession(GitHub("o/r", store=registry), registry, 1, identity)
        auth = authorization(session)
    request = {
        "schema_version": 4,
        "review_run_id": "parent-1-" + "1" * 32,
        "repo": "o/r",
        "parent_issue": 1,
        "authorization": auth,
        "prs": [
            {
                "number": 42,
                "issues": [10],
                "worker": {
                    "kind": "manual",
                    "child": 10,
                    "delegation_id": task(p)["delegation_id"],
                },
            }
        ],
    }
    state = new_state(request, owner=identity, generation=auth["generation"])
    state.update(checkout=str(p.repo), options={})
    path = registry.directory / "progressions" / state["id"] / "state.json"
    path.parent.mkdir(parents=True)
    save(path, state)
    return SimpleNamespace(
        api=api,
        backend=LiveBackend(state, registry),
        before=before,
        state=state,
        target=state["targets"]["42"],
    )


@pytest.mark.parametrize("outcome", ["repaired", "needs_parent", "launcher_timeout"])
def test_live_adapter_resumes_creating_session_and_consumes_strict_report(
    reserved: ParentEnv, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    p = reserved
    live = live_adapter(p, monkeypatch)
    api, backend, before, state = live.api, live.backend, live.before, live.state
    head = p.state()["prs"][0]["head"]["sha"]
    report = {
        "schema_version": 1,
        "repair_id": "repair-1",
        "pr": 42,
        "outcome": outcome,
        "head_sha": head,
        "summary": "Fixed test import" if outcome == "repaired" else "Needs a decision",
        "verification": ["pytest passed"],
        "parent_request": None
        if outcome == "repaired"
        else "Which behavior is intended?",
    }
    monkeypatch.setenv("MANUAL_PLANNING_FINAL", json.dumps(report))
    attempt = {
        "id": "repair-1",
        "details": {"reason": "ci_failure", "job": "tests", "log": "import failed"},
    }
    before_reads = len(p.calls())
    if outcome == "launcher_timeout":
        runtime = importlib.import_module("parent.improvement_runtime")
        monkeypatch.setattr(api, "MANUAL_REPAIR_TIMEOUT", 0.6)
        monkeypatch.setattr(runtime, "REPAIR_LAUNCHER_OVERHEAD", 0.4)
        monkeypatch.setattr(runtime, "REPAIR_TERMINATE_GRACE", 0.2)
        # The runner holds this lock until it is killed: SIGTERM is ignored.
        lock = p.root / "repair-runner.lock"
        ready = p.root / "held-repair-lock"
        original = api.RUNNER.with_name("ordinary-runner")
        api.RUNNER.rename(original)
        api.RUNNER.write_text(
            f"#!{sys.executable}\n"
            "import fcntl, os, pathlib, signal, sys\n"
            "if '--repair-id' not in sys.argv:\n"
            f"    os.execv({str(original)!r}, [{str(original)!r}, *sys.argv[1:]])\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"with open({str(lock)!r}, 'a') as handle:\n"
            "    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)\n"
            f"    pathlib.Path({str(ready)!r}).touch()\n"
            "    signal.pause()\n"
        )
        api.RUNNER.chmod(0o700)
        with pytest.raises(ValueError, match="manual repair launcher exceeded 1.0s"):
            backend.repair(state, state["targets"]["42"], attempt)
        assert ready.is_file()
        with lock.open("a") as updater:
            fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = task(p)
        assert current["repair_attempts"]["repair-1"]["launch_state"] == "starting"
        assert "worker_ended" not in current
        runtime_api = importlib.import_module("dispatcher.runtime")
        monkeypatch.setattr(
            runtime_api.Runtime,
            "inspect",
            lambda *_, **__: {
                "record": {"result": "running"},
                "summary": {"runner_alive": False},
            },
        )
        assert backend.recover_repair(state, state["targets"]["42"], attempt) is None
        return

    returned = backend.repair(state, state["targets"]["42"], attempt)
    assert returned == report
    assert backend.recover_repair(state, state["targets"]["42"], attempt) == report
    after = json.loads((latest(p) / "result.json").read_text())
    assert after["runtime"]["session_id"] == before["runtime"]["session_id"]
    assert (
        after["contract"]["settings"]["selected"]["model"]
        == before["contract"]["settings"]["selected"]["model"]
    )
    assert after["contract"]["settings"]["selected"]["effort"] == "high"
    first_call, repair_call = [
        json.loads(line)
        for line in (p.root / "runner-calls.jsonl").read_text().splitlines()
    ]
    assert "--timeout" not in first_call
    assert repair_call[repair_call.index("--timeout") + 1] == "1800"
    assert not any(
        arg.partition("?")[0] in {"repos/o/r/issues", "repos/o/r/pulls"}
        for call in p.calls()[before_reads:]
        for arg in call
    )


@pytest.mark.parametrize("failure", ["runtime_failed", "prompt_too_large"])
def test_live_adapter_concludes_a_repair_turn_that_did_not_complete(
    reserved: ParentEnv, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # #2875: the turn failed (e.g. Codex input_too_large) or would fail. Both
    # end the attempt with an explicit outcome instead of a recovery loop.
    p = reserved
    live = live_adapter(p, monkeypatch)
    limit = importlib.import_module("parent.worker_instruction").CODEX_INPUT_LIMIT
    details = {"reason": "ci_failure"}
    if failure == "runtime_failed":
        monkeypatch.setenv("MANUAL_RUNNER_EXIT", "7")
    else:
        details["log"] = "x" * limit
    attempt = {"id": "repair-1", "details": details}
    calls = p.root / "runner-calls.jsonl"
    launched = len(calls.read_text().splitlines())

    report = live.backend.repair(live.state, live.target, attempt)

    assert report["outcome"] == "failed"
    saved = task(p).get("repair_attempts", {}).get("repair-1")
    if failure == "runtime_failed":
        assert report["reason"] == "repair runtime ended with cli_error"
        assert saved["launch_state"] == "ended"
        assert len(calls.read_text().splitlines()) == launched + 1
    else:
        assert report["reason"].startswith(
            "repair prompt rejected before launch: worker instruction has"
        )
        assert str(limit) in report["reason"]
        assert saved is None
        assert len(calls.read_text().splitlines()) == launched
    # Recovering the same attempt reaches the same conclusion without raising.
    recovered = live.backend.recover_repair(live.state, live.target, attempt)
    assert recovered["outcome"] == "failed"
    if failure == "runtime_failed":
        assert recovered == report
    else:
        assert recovered["reason"] == (
            "repair launch failed before its reservation; no runtime started"
        )


def failure_backend(tmp_path: Path, logs: dict[int, str | None]) -> tuple[Any, Any]:
    """A live backend whose Python check suite failed the jobs in ``logs``."""
    Store = importlib.import_module("parent.state").Store
    LiveBackend = importlib.import_module(
        "lib.ops_review.progression_backend"
    ).LiveBackend
    JobLog = importlib.import_module("issues.polling").JobLog
    state = {
        "id": "parent-1-" + "2" * 32,
        "request": {"repo": "o/r", "parent_issue": 1},
    }
    backend = LiveBackend(state, Store(tmp_path))

    class Fake:
        def __init__(self) -> None:
            self.endpoints: list[str] = []

        def get(self, endpoint: str) -> dict:
            self.endpoints.append(endpoint)
            if "/actions/runs?" in endpoint:
                return {
                    "total_count": 1,
                    "workflow_runs": [
                        {"id": 50, "check_suite_id": 2, "run_attempt": 3}
                    ],
                }
            assert "/runs/50/attempts/3/jobs?" in endpoint
            jobs = [
                {
                    "id": job,
                    "name": f"CPU tests ({job})",
                    "conclusion": "failure",
                    "html_url": f"https://github.com/o/r/actions/runs/50/job/{job}",
                    "steps": [
                        {"name": "setup", "conclusion": "success"},
                        {"name": "test", "conclusion": "failure"},
                    ],
                }
                for job in logs
            ]
            jobs.append({"id": 99, "name": "lint", "conclusion": "success"})
            return {"total_count": len(jobs), "jobs": jobs}

        def job_log(self, job_id: int, **kwargs: Any) -> Any:
            body = logs[job_id]
            return JobLog(200, body) if body else JobLog(404, None, "log unavailable")

    backend.gh = Fake()
    ci = {
        "status": "failure",
        "head": "a" * 40,
        "reasons": ["ci_python_failure"],
        "checks": [
            {
                "name": "Python",
                "status": "completed",
                "conclusion": "failure",
                "html_url": "https://github.com/o/r/runs/1",
                "check_suite": {"id": 2},
                "output": {"text": "large check output " * 1000},
            }
        ],
    }
    return backend, ci


def pytest_log(shard: int, passed: int) -> str:
    stamp = "2026-11-29T06:42:30.0720219Z "
    lines = [
        f"[gw0] PASSED tests/unit/test_{shard}.py::test_ok_{i}" for i in range(passed)
    ]
    lines += [
        "=" * 30 + " FAILURES " + "=" * 30,
        "_" * 10 + f" test_bad_{shard} " + "_" * 10,
        f"    def test_bad_{shard}() -> None:",
        ">       assert compute() == 2",
        "E       assert 1 == 2",
        f"tests/unit/test_{shard}.py:9: AssertionError",
        "=" * 20 + " slowest 50 durations " + "=" * 20,
        "31.74s call     tests/unit/slow.py::test_slow",
        "=" * 20 + " short test summary info " + "=" * 20,
        f"FAILED tests/unit/test_{shard}.py::test_bad_{shard} - assert 1 == 2",
        "=" * 10 + f" 1 failed, {passed} passed in 300.00s " + "=" * 10,
        "##[error]Process completed with exit code 1.",
    ]
    return "".join(stamp + line + "\n" for line in lines)


def test_repair_failure_details_stay_bounded_and_keep_full_logs_in_files(
    tmp_path: Path,
) -> None:
    # #2875: four failed shards with ~300k-character logs made a 1.23M-character
    # prompt. The details now carry excerpts; each full log is a private file.
    logs: dict[int, str | None] = {60 + i: pytest_log(i, 4000) for i in range(4)}
    assert all(log is not None and len(log) > 280_000 for log in logs.values())
    backend, ci = failure_backend(tmp_path, logs)

    details = backend.failure({"number": 11}, ci)

    prompt = json.dumps(details, ensure_ascii=False, indent=2)
    assert len(prompt) < 150_000
    assert details["ci"]["checks"] == [
        {
            "name": "Python",
            "status": "completed",
            "conclusion": "failure",
            "html_url": "https://github.com/o/r/runs/1",
        }
    ]
    assert [job["id"] for job in details["failed_jobs"]] == [60, 61, 62, 63]
    for shard, job in enumerate(details["failed_jobs"]):
        assert job["failed_steps"] == ["test"]
        assert job["failed_tests"] == [f"tests/unit/test_{shard}.py::test_bad_{shard}"]
        assert job["excerpt_kind"] == "pytest"
        assert job["excerpt"].startswith("=" * 20 + " short test summary info")
        assert "E       assert 1 == 2" in job["excerpt"]
        assert "PASSED" not in job["excerpt"] and "slowest" not in job["excerpt"]
        path = Path(job["log_file"])
        assert (
            path.parent == tmp_path / "progressions" / backend.state["id"] / "ci-logs"
        )
        log = logs[job["id"]]
        assert log is not None and path.read_text(encoding="utf-8") == log
        assert job["log_chars"] == len(log)
        assert path.stat().st_mode & 0o777 == 0o600


def test_repair_failure_details_share_one_excerpt_budget(tmp_path: Path) -> None:
    budget = importlib.import_module("lib.ops_review.progression_backend")
    huge = "\n".join(f"E   line {i} " + "y" * 200 for i in range(5000))
    logs: dict[int, str | None] = {
        60 + i: "=" * 5 + " FAILURES " + "=" * 5 + "\n" + huge for i in range(20)
    }
    backend, ci = failure_backend(tmp_path, logs)

    details = backend.failure({"number": 11}, ci)

    excerpts = [job["excerpt"] for job in details["failed_jobs"]]
    assert all(job["excerpt_truncated"] for job in details["failed_jobs"])
    assert max(map(len, excerpts)) == budget.REPAIR_EXCERPT_CHARS // 20
    assert sum(map(len, excerpts)) <= budget.REPAIR_EXCERPT_CHARS


def test_failed_jobs_of_records_only_ci_come_from_its_named_run(
    tmp_path: Path,
) -> None:
    # Records-only CI names its workflow run; the worker follow-up reports it.
    backend, _ = failure_backend(tmp_path, {60: "E   assert 1 == 2\n", 61: None})
    ci = {
        "status": "failure",
        "head": "a" * 40,
        "reasons": ["knowledge_ci_failure"],
        "checks": [],
        "workflow": "Knowledge library",
        "run": {"id": 50, "run_attempt": 3},
    }
    found = backend.failed_job_logs(ci)
    assert [(run["id"], job["id"], log.body) for run, job, log in found] == [
        (50, 60, "E   assert 1 == 2\n"),
        (50, 61, None),
    ]
    assert backend.missing_failure_details(ci, found) is None
    assert not any("/actions/runs?" in e for e in backend.gh.endpoints)
    assert backend.missing_failure_details(ci, []) == (
        "No failed jobs found for the observed Knowledge library CI"
    )


def test_repair_failure_details_include_attempt_and_unavailable_log_reason(
    tmp_path: Path,
) -> None:
    backend, ci = failure_backend(tmp_path, {60: None})
    details = backend.failure({"number": 11}, ci)
    (job,) = details["failed_jobs"]
    assert job["attempt"] == 3 and job["failed_steps"] == ["test"]
    assert (
        job["log_file"] is None and job["log_unavailable_reason"] == "log unavailable"
    )
    assert "excerpt" not in job
    assert not (tmp_path / "progressions").exists()
