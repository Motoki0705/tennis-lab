"""Schedule, reservation crashes and managed capacity without real agents/state."""

from __future__ import annotations

import copy
import errno
import hashlib
import importlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from tests.e2e.agents_ops.test_dispatcher_judgement import (
    FakeGitHub,
    Harness,
    decision,
    issue,
)
from tests.support.agents_ops.capacity_admission import late_capacity_runner
from tests.support.agents_ops.locks import available
from tests.support.agents_ops.model_pins import (
    OLD_SOL,
    WORKER_DEFAULT_MODEL,
    previous_config,
)
from tests.support.agents_ops.runtime_dev import dev_command
from tests.support.d_capacity import GIB, set_available

ROOT = Path(__file__).resolve().parents[3]


class DispatchGitHub(FakeGitHub):
    def write(
        self, method: str, endpoint: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if (
            method == "PATCH"
            and endpoint.startswith("repos/o/r/issues/")
            and "/comments/" not in endpoint
        ):
            self.writes.append(
                {"method": method, "endpoint": endpoint, "payload": payload}
            )
            row = self.issues[int(endpoint.rsplit("/", 1)[1])]
            row.update(payload)
            return copy.deepcopy(row)
        return dict(super().write(method, endpoint, payload))


class DispatchHarness:
    def __init__(
        self,
        tmp: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        registry_directory: Path | None = None,
    ) -> None:
        self.h = Harness(tmp, monkeypatch)
        # Workers start in a user scope; keep them off the host's systemd.
        scope = self.h.root / "bin/systemd-run"
        shutil.copyfile(Path(__file__).with_name("fake_systemd_scope.py"), scope)
        scope.chmod(0o700)
        monkeypatch.setenv("FAKE_SYSTEMD_SCOPES", str(tmp / "systemd-scopes"))
        self.h.gh = DispatchGitHub()
        self.mod = importlib.import_module("dispatcher.supervisor")
        self.service = importlib.import_module("dispatcher.service")
        self.clock = importlib.import_module("dispatcher.schedule")
        self.schedule = self.clock.Schedule(tmp / "dispatcher")
        self.h.store = importlib.import_module("dispatcher.state").DispatchStore(
            registry_directory or self.h.store.directory, self.schedule
        )
        self.h.gh._store = self.h.store
        with self.h.store.locked():
            self.h.store.save()
            self.schedule.initialize(
                {
                    "repo": "o/r",
                    "cwd": str(self.h.work),
                    "runner": str(self.h.mod.standard_runner()),
                    "max_parents": 1,
                    "max_children": 2,
                    "judgement_timeout": 10,
                },
                self.now("2026-10-22T07:00:00+09:00"),
            )
            state = self.schedule.read()
            state["enabled"] = True
            self.schedule.write(state)
        self.control = self.mod.Supervisor(self.h.gh, self.h.store, self.schedule)

    def publish_github(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = self.h.root / "bin/gh"
        shutil.copyfile(Path(__file__).with_name("fake_dispatch_github.py"), fake)
        fake.chmod(0o700)
        state = self.h.root / "github.json"
        state.write_text(
            json.dumps(
                {
                    "issues": self.h.gh.issues,
                    "parents": self.h.gh.parents,
                    "dependencies": self.h.gh.dependencies,
                    "comments": self.h.gh.comment_rows,
                    "prs": self.h.gh.prs,
                }
            )
        )
        monkeypatch.setenv("FAKE_DISPATCH_GITHUB", str(state))

    def prepare_family(
        self, *children: int, dependencies: dict[int, list[int]] | None = None
    ) -> None:
        formats = importlib.import_module("issues")
        render = importlib.import_module("issues.cli").render_spec
        self.h.gh.issues = {}
        for n in children:
            sections = {
                heading: heading + "を検証する。" for heading in formats.CHILD_REQUIRED
            }
            sections["依存関係"] = (
                "\n".join(f"- #{dep}" for dep in (dependencies or {}).get(n, []))
                or "なし。"
            )
            sections["Acceptance checklist"] = (
                "- [ ] 動作する\n  文脈: 起動予約。\n  下流への影響: 停止維持。\n  検証方法・証拠: fake。"
            )
            rendered = render(
                {
                    "role": "child",
                    "summary": f"子 {n}",
                    "parent": {"number": 1, "identifier": "開発"},
                    "sections": sections,
                }
            )
            self.h.gh.issues[n] = {
                **issue(n),
                **{k: rendered[k] for k in ("title", "body")},
                "labels": [{"name": x} for x in rendered["labels"]],
            }
            self.h.gh.parents[n] = 1
        sections = {
            heading: heading + "を検証する。"
            for heading in formats.PARENT_REQUIRED
            if heading != formats.TASKS_HEADING
        }
        rendered = render(
            {
                "role": "parent",
                "identifier": "開発",
                "summary": "親の起動",
                "sections": sections,
                "children": [
                    {"number": n, "title": self.h.gh.issues[n]["title"]}
                    for n in children
                ],
            }
        )
        self.h.gh.issues[1] = {
            **issue(1),
            **{k: rendered[k] for k in ("title", "body")},
            "labels": [{"name": x} for x in rendered["labels"]],
        }
        self.h.response(
            decision(1),
            *(
                decision(
                    n,
                    "existing_parent",
                    target=1,
                    deps=tuple((dependencies or {}).get(n, [])),
                )
                for n in children
            ),
        )
        assert self.run()["result"] == "recorded"

    def child_task(self, child: int, delegation_id: str) -> dict[str, Any]:
        policy = importlib.import_module("parent.policy")
        execution = importlib.import_module("parent.execution")
        return {
            "delegated": True,
            "delegation_id": delegation_id,
            "agent": "codex",
            "authorization": self.row()["dispatch"]["authorization"],
            "worktree": str(self.h.work),
            "branch": "test",
            "dependencies": [],
            "requirements_sha256": policy.digest(
                execution.requirement_body(self.h.gh.issues[child]["body"])
            ),
            "preflight": importlib.import_module("parent.worker_preflight").new(
                delegation_id
            ),
        }

    def now(self, value: str) -> Any:
        return self.clock.local_time(value)

    def run(
        self, value: str = "2026-10-22T08:00:00+09:00", *, explicit: bool = False
    ) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            self.service.run_due(
                self.h.gh,
                self.h.store,
                self.schedule,
                self.now(value),
                explicit=explicit,
            ),
        )

    def state(self) -> dict[str, Any]:
        with self.h.store.locked():
            return copy.deepcopy(self.schedule.read())

    def row(self, n: int = 1) -> dict[str, Any]:
        with self.h.store.locked():
            return copy.deepcopy(self.h.store.parents[f"o/r#{n}"])

    def update(self, row: dict[str, Any], n: int = 1) -> None:
        with self.h.store.locked():
            self.h.store.parents[f"o/r#{n}"] = row
            self.h.store.save()

    def prepare(self, *numbers: int) -> None:
        self.h.gh.issues = {n: issue(n) for n in (numbers or (1,))}
        self.h.response(*(decision(n) for n in self.h.gh.issues))
        result = self.run()
        assert result["result"] == "recorded", result

    def job(self, row: dict[str, Any] | None = None) -> dict[str, Any]:
        dispatch = (row or self.row())["dispatch"]
        return cast(dict[str, Any], dispatch["jobs"][dispatch["active_job"]])

    def runtime(
        self, job: dict[str, Any], *, live: bool = False, state: str = "waiting"
    ) -> None:
        directory = Path(job["directory"]) / "runtime"
        directory.mkdir(exist_ok=True)
        record: dict[str, Any] = {
            "schema_version": 1,
            "run_id": job["id"],
            "result": "running" if live else "completed",
            "turn_end_reason": None if live else "completed",
            "exit_code": None if live else 0,
            "cleanup_complete": not live,
            "_alive": live,
            "runtime": {"session_id": "fixture-session"},
            "contract": {
                "cwd": job["cwd"],
                "task_id": job["task_id"],
                "mode": "write",
                "settings": {
                    "role": job["role"],
                    "agent": "claude" if job["role"] == "parent" else "codex",
                    "profile": None,
                },
            },
        }
        if job["role"] == "implementation":
            model = job.get("model")
            record["contract"]["settings"].update(
                selected={"model": model or WORKER_DEFAULT_MODEL, "effort": "max"},
                overrides={"model": model} if model is not None else {},
            )
        (directory / "result.json").write_text(json.dumps(record))
        (directory / "final.md").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "state": state,
                    "reason": "CI待ち",
                    "resume_condition": "CI完了",
                }
            )
        )

    def accepted(self) -> dict[str, Any]:
        row = self.row()
        job = self.job(row)
        job["phase"] = "starting"
        self.update(row)
        self.runtime(job, live=True)
        env = {
            "CLAUDE_CODE_SESSION_ID": "fixture-session",
            "AGENT_RUNTIME_RUN_DIR": str(Path(job["directory"]) / "runtime"),
            "AGENT_RUNTIME_TASK_ID": job["task_id"],
        }
        self.control.accept(
            json.loads((Path(job["directory"]) / "input.json").read_text()), env
        )
        return env


@pytest.fixture
def d(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DispatchHarness:
    return DispatchHarness(tmp_path, monkeypatch)


class FixtureRuntime:
    def __init__(self, runner: Path) -> None:
        pass

    def inspect(self, directory: Path, *, stop: bool = False) -> dict[str, Any]:
        record = json.loads((directory / "result.json").read_text())
        if stop:
            record.update(
                _alive=False,
                result="failed",
                cleanup_complete=True,
                turn_end_reason="stopped",
            )
            (directory / "result.json").write_text(json.dumps(record))
        return {
            "record": record,
            "summary": {
                "runner_alive": record["_alive"],
                "agent_alive": record["_alive"],
                "agent_group_alive": record["_alive"],
            },
        }

    def ended(self, evidence: dict[str, Any]) -> bool:
        return (
            not evidence["record"]["_alive"] and evidence["record"]["cleanup_complete"]
        )


def fixture_runtime(d: DispatchHarness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(d.mod, "Runtime", FixtureRuntime)


def fenced_owner_writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Probe actual owner changes, including a newly constructed worker Store."""
    state = importlib.import_module("parent.state")
    original = state.Store.save
    changed = []

    def owners(parents: dict[str, Any]) -> dict[str, Any]:
        return {
            key: tuple(row[field] for field in ("session", "status", "generation"))
            for key, row in parents.items()
        }

    def save(store: Any) -> None:
        if owners(store.read_data()["parents"]) != owners(store.parents):
            assert not available(store.directory / "ownership.lock"), (
                "dispatcher changed an owner without the ownership fence"
            )
            changed.append(str(store.directory))
        original(store)

    monkeypatch.setattr(state.Store, "save", save)
    return changed


def test_slots_always_in_tokyo_and_catch_up_only_latest(d: DispatchHarness) -> None:
    cases = {
        "2026-10-21T22:59:59+00:00": "2026-10-21T20:00:00+09:00",
        "2026-10-21T23:00:00+00:00": "2026-10-22T08:00:00+09:00",
        "2026-10-22T11:00:00+00:00": "2026-10-22T20:00:00+09:00",
    }
    for now, expected in cases.items():
        assert d.clock.latest_slot(d.now(now)).isoformat() == expected
    d.h.response(decision(1))
    assert d.run("2026-10-25T21:00:00+09:00")["result"] == "recorded"
    assert len(d.h.calls.read_text().splitlines()) == 1
    assert d.state()["cursor"] == "2026-10-25T20:00:00+09:00"
    assert d.run("2026-10-25T21:01:00+09:00")["result"] == "not_due"


def test_unchanged_slots_run_once_and_updates_never_trigger_extra_turns(
    d: DispatchHarness,
) -> None:
    d.prepare()
    for i in range(3):
        d.h.gh.issues[1]["body"] += f"\nupdate {i}"
        assert d.run()["result"] == "not_due"
    assert len(d.h.calls.read_text().splitlines()) == 1
    assert d.run("2026-10-22T20:00:00+09:00")["result"] == "recorded"
    assert len(d.h.calls.read_text().splitlines()) == 2
    assert d.run("2026-10-23T08:00:00+09:00")["result"] == "recorded"
    assert len(d.h.calls.read_text().splitlines()) == 3
    assert d.run("2026-10-23T08:01:00+09:00", explicit=True)["result"] == "recorded"
    assert len(d.h.calls.read_text().splitlines()) == 4


def test_duplicate_notification_and_previous_lifetime_lock_block_judgment(
    d: DispatchHarness,
) -> None:
    gate = importlib.import_module("dispatcher.runtime").gate
    with gate(d.schedule.directory / "judgement.lock"):
        assert d.run()["result"] == "busy"
    assert not d.h.calls.exists()
    d.prepare()
    assert d.run()["result"] == "not_due"


@pytest.mark.parametrize("outcome", ["recorded", "deferred", "preview", "failed"])
def test_v2_results_and_recovered_results_reserve_only_recorded_candidates(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    d.h.response(decision(1))
    if outcome == "preview":
        original = d.h.mod.run

        def preview(*args: Any, **kwargs: Any) -> Any:
            return original(*args, **{**kwargs, "apply": False})

        monkeypatch.setattr(d.h.mod, "run", preview)
    elif outcome == "failed":
        monkeypatch.setenv("FAKE_JUDGEMENT_SCENARIO", "cli_error")
    elif outcome == "deferred":

        def edit_after_judgement(endpoint: str) -> None:
            if d.h.calls.exists():
                d.h.gh.on_get = None
                d.h.gh.issues[1]["body"] += "\n要件変更"

        d.h.gh.on_get = edit_after_judgement
    result = d.run()
    assert result["result"] == outcome, result
    run = d.state()["runs"][0]
    saved = json.loads((Path(run["directory"]) / "result.json").read_text())
    assert saved["schema_version"] == 2
    assert result["deferred"] == saved["deferred"]
    assert (
        d.control.status(d.now("2026-10-22T09:00:00+09:00"))["judgements"][0][
            "deferred"
        ]
        == saved["deferred"]
    )
    if outcome != "recorded":
        assert d.control.assign() == []
        assert d.h.store.read_data()["parents"] == {}
    # A lost controller response must recognize every terminal v2 outcome
    # without another judgement turn or turning a deferral into a reservation.
    with d.h.store.locked():
        state = d.schedule.read()
        state["active"] = run["id"]
        state["runs"][0].update(phase="running", controller=None)
        d.schedule.write(state)
    assert d.run()["result"] == "not_due"
    assert d.state()["active"] is None
    assert d.state()["runs"][0]["phase"] == outcome
    assert d.control.assign() == ([1] if outcome == "recorded" else [])
    with d.h.store.locked():
        assert list(d.h.store.read_data()["parents"]) == (
            ["o/r#1"] if outcome == "recorded" else []
        )
    assert len(d.h.calls.read_text().splitlines()) == 1


def test_scheduled_judgement_uses_split_read_directory_and_output_schema(
    d: DispatchHarness,
) -> None:
    d.prepare()
    directory = Path(d.state()["runs"][0]["directory"])
    contract = json.loads((directory / "agent-runtime/result.json").read_text())[
        "contract"
    ]
    assert contract["read_dirs"] == [str(directory / "agent-input")]
    assert (
        contract["json_schema_sha256"]
        == hashlib.sha256(
            (ROOT / ".agents/ops/dispatcher/judgement.schema.json").read_bytes()
        ).hexdigest()
    )
    args = json.loads(d.h.calls.read_text())["args"]
    assert args[args.index("--model") + 1] == "gpt-6.1-sol"
    assert args[args.index("--sandbox") + 1] == "read-only"
    assert Path(args[args.index("--output-schema") + 1]) == (
        directory / "agent-runtime/transport-schema.json"
    )


@pytest.mark.parametrize("stage", ["preflight", "publication", "final_check"])
def test_mixed_deferral_reserves_fresh_subject_and_defers_changed_subject_to_next_slot(
    d: DispatchHarness, stage: str
) -> None:
    d.h.gh.issues[2] = issue(2)
    d.h.response(decision(1), decision(2))

    def edit_after_judgement(endpoint: str) -> None:
        if d.h.calls.exists():
            d.h.gh.on_get = None
            d.h.gh.issues[1]["body"] += "\n要件変更"

    def edit_during_publication() -> None:
        if stage == "publication" or len(d.h.gh.record_writes) == 2:
            d.h.gh.on_write = None
            d.h.gh.issues[1]["body"] += "\n要件変更"

    if stage == "preflight":
        d.h.gh.on_get = edit_after_judgement
    else:
        d.h.gh.on_write = edit_during_publication
    result = d.run()
    assert result["result"] == "recorded", result
    assert [(x["issue"], x["stage"]) for x in result["deferred"]] == [(1, stage)]
    saved = json.loads(
        (Path(d.state()["runs"][0]["directory"]) / "result.json").read_text()
    )
    assert [c["priority"] for c in saved["candidates"]] == [2]  # Keep the gap.
    assert d.control.assign() == [2]
    assert "o/r#1" not in d.h.store.read_data()["parents"]
    assert d.run("2026-10-22T19:59:59+09:00")["result"] == "not_due"
    assert len(d.h.calls.read_text().splitlines()) == 1
    # Free only the runtime slot; the existing owner remains assigned.
    d.control.reconcile(stop=True, parent=2)
    d.h.response(decision(1), decision(2, "existing_owner"))
    next_result = d.run("2026-10-22T20:00:00+09:00")
    assert next_result["result"] == "recorded", next_result
    assert next_result["deferred"] == []
    assert d.control.assign() == [1]
    assert len(d.h.calls.read_text().splitlines()) == 2


@pytest.mark.parametrize("outcome", ["deferred", "preview", "failed"])
def test_nonrecorded_result_cannot_be_promoted_by_journal_or_injected_candidates(
    d: DispatchHarness, outcome: str
) -> None:
    d.prepare()
    path = Path(d.state()["runs"][0]["directory"]) / "result.json"
    saved = json.loads(path.read_text())
    saved["result"] = outcome
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="only recorded"):
        d.control.assign()
    assert d.h.store.read_data()["parents"] == {}


@pytest.mark.parametrize("version", [1, True, 999])
def test_unknown_judgement_result_versions_cannot_reserve(
    d: DispatchHarness, version: int | bool
) -> None:
    d.prepare()
    path = Path(d.state()["runs"][0]["directory"]) / "result.json"
    saved = json.loads(path.read_text())
    saved["schema_version"] = version
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="result contract"):
        d.control.assign()
    assert d.h.store.read_data()["parents"] == {}


def test_fresh_validate_reserve_order_and_manual_registration_share_lock(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    owner_changes = fenced_owner_writes(monkeypatch)
    order = []
    original_fresh = d.mod.judgement.assert_candidate_fresh
    original_validate = d.mod.validate_candidate

    def fresh(*args: Any) -> None:
        order.append("fresh")
        # The same flock remains held through both validations and reservation.
        with importlib.import_module("dispatcher.runtime").gate(
            d.h.store.directory / "registry.lock"
        ) as fd:
            assert fd is None
        original_fresh(*args)

    def validate(*args: Any) -> Any:
        order.append("validate")
        assert d.h.store.read_data()["parents"] == {}
        return original_validate(*args)

    monkeypatch.setattr(d.mod.judgement, "assert_candidate_fresh", fresh)
    monkeypatch.setattr(d.mod, "validate_candidate", validate)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: d.control.assign(), range(2)))
    assert sum(len(x) for x in results) == 1
    assert order == ["fresh", "validate"]
    assert len(owner_changes) == 1
    with d.h.store.locked(), pytest.raises(ValueError, match="別セッション"):
        session = importlib.import_module("parent.session").ParentSession(
            d.h.gh, d.h.store, 1, "claude:manual"
        )
        session.register("手動担当の表示")


@pytest.mark.parametrize("change", ["body", "comment", "code", "owner", "basis"])
def test_changed_candidate_never_starts(d: DispatchHarness, change: str) -> None:
    d.prepare()
    if change == "body":
        d.h.gh.issues[1]["body"] += "\nrequirement changed"
    elif change == "comment":
        d.h.gh.comment_rows.setdefault(1, []).append(
            {"id": 999, "user": {"login": "human"}, "body": "stop"}
        )
    elif change == "code":
        (d.h.work / "README.md").write_text("different code")
    elif change == "owner":
        d.update(
            {
                "session": "claude:manual",
                "status": "active",
                "generation": 1,
                "tasks": {},
                "reviews": [],
            }
        )
    else:
        marker = next(
            c for c in d.h.gh.record_rows(1) if '"execution_basis"' in c["body"]
        )
        first, rest = marker["body"].split("\n", 1)
        event = json.loads(first[len("<!-- parent-session:v1 ") : -4])
        event["basis_sha256"] = "f" * 64
        marker["body"] = "<!-- parent-session:v1 " + json.dumps(event) + " -->\n" + rest
    assert d.control.assign() == []
    assert d.state()["runs"][0]["candidates"]["1"]["state"] in {
        "stale",
        "existing_owner",
    }


def test_freshness_failure_skips_authorization_and_all_reservations(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.h.gh.issues[1]["body"] += "\n要件変更"

    def unexpected_authorization(*args: Any) -> None:
        pytest.fail("validate_candidate must not run after failed freshness")

    monkeypatch.setattr(d.mod, "validate_candidate", unexpected_authorization)
    assert d.control.assign() == []
    assert d.h.store.read_data()["parents"] == {}
    assert "次の予定回" in d.state()["runs"][0]["candidates"]["1"]["reason"]
    assert len(d.h.calls.read_text().splitlines()) == 1


def test_current_authorization_is_required_after_external_freshness_check(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    checked = []
    original = d.mod.judgement.assert_candidate_fresh

    def fresh(*args: Any) -> None:
        original(*args)
        checked.append("fresh")

    def revoked(*args: Any) -> None:
        checked.append("authorization")
        raise ValueError("execution basis revoked")

    monkeypatch.setattr(d.mod.judgement, "assert_candidate_fresh", fresh)
    monkeypatch.setattr(d.mod, "validate_candidate", revoked)
    assert d.control.assign() == []
    assert checked == ["fresh", "authorization"]
    assert d.h.store.read_data()["parents"] == {}
    assert not (d.schedule.directory / "workers").exists()


def invoke_worker(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, job_id: str
) -> list[dict[str, Any]]:
    worker = importlib.import_module("dispatcher.worker_impl")
    calls: list[dict[str, Any]] = []

    class RecordingRuntime:
        def __init__(self, runner: Path) -> None:
            pass

        def execute(self, job: dict[str, Any], fd: int) -> int:
            calls.append(copy.deepcopy(job))
            return 0

    monkeypatch.setattr(worker, "Runtime", RecordingRuntime)

    def github(repo: str, *, store: Any) -> Any:
        client = copy.copy(d.h.gh)
        client._store = store
        return client

    monkeypatch.setattr(worker, "GitHub", github)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--store",
            str(d.h.store.directory),
            "--state-dir",
            str(d.schedule.directory),
            "--key",
            "o/r#1",
            "--job",
            job_id,
        ],
    )
    assert worker.main() == 0
    return calls


@pytest.mark.parametrize(
    "change",
    ["stopped", "basis", "generation", "delegation", "authorization", "requirements"],
)
def test_worker_rechecks_child_stop_and_authorization_after_reservation(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare_family(10, 11)
    d.control.assign()
    env = d.accepted()
    row = d.row()
    row["tasks"]["10"] = d.child_task(10, "d1")
    d.update(row)
    child_id = d.control.start_child(1, 10, "d1", "task", env)
    child_job = d.row()["dispatch"]["jobs"][child_id]
    assert "PARENT_RESULT" in (Path(child_job["directory"]) / "prompt.md").read_text()
    if change in {"stopped", "basis"}:
        with d.control.store.locked():
            session = d.control._session("o/r#1", d.control.store.parents["o/r#1"])
            if change == "stopped":
                session.stop_or_resume(
                    10,
                    {
                        k: "判断待ちのため停止する"
                        for k in (
                            "reason",
                            "facts",
                            "impact",
                            "resume_condition",
                            "next_action",
                        )
                    },
                    False,
                )
            else:
                session.revoke_basis("実行根拠を取り消す")
    elif change == "requirements":
        d.h.gh.issues[10]["body"] += "\n既存の受入条件を説明する補足。"
    else:
        row = d.row()
        if change == "generation":
            row["generation"] += 1
        elif change == "delegation":
            row["tasks"]["10"]["delegation_id"] = "d2"
        else:
            row["tasks"]["10"]["authorization"] = {
                **row["dispatch"]["authorization"],
                "execution_basis_sha256": "f" * 64,
            }
        d.update(row)
    calls = invoke_worker(d, monkeypatch, child_id)
    if change in {"requirements", "generation"}:
        assert len(calls) == 1
        assert not d.row()["dispatch"]["jobs"][child_id].get("cancelled_before_start")
        return
    assert calls == []
    row = d.row()
    child = row["dispatch"]["jobs"][child_id]
    assert child["phase"] == "ended" and child["cancelled_before_start"] is True
    assert "次の予定回または明示実行" in child["diagnostic"]
    assert not (Path(child["directory"]) / "runtime").exists()
    if change == "delegation":
        assert "worker_ended" not in row["tasks"]["10"]
    else:
        assert row["tasks"]["10"]["worker_ended"]["delegation_id"] == "d1"
    if change == "stopped":
        assert row["tasks"]["10"]["stopped"] is True
        assert row["dispatch"]["phase"] == "running"
        row["tasks"]["11"] = d.child_task(11, "independent")
        d.update(row)
        independent = d.control.start_child(
            1, 11, "independent", "independent task", env
        )
        calls = invoke_worker(d, monkeypatch, independent)
        assert len(calls) == 1 and calls[0]["child"] == 11


@pytest.mark.parametrize("change", ["body", "comment", "code", "closed", "snapshot"])
def test_worker_rechecks_initial_parent_inputs_after_reservation(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    d.prepare()
    d.control.assign()
    job = d.job()
    if change == "body":
        d.h.gh.issues[1]["body"] += "\n実行根拠を変更する。"
    elif change == "comment":
        d.h.gh.comment_rows.setdefault(1, []).append(
            {"id": 999, "user": {"login": "human"}, "body": "明示停止"}
        )
    elif change == "code":
        (d.h.work / "README.md").write_text("changed after reservation")
    elif change == "closed":
        d.h.gh.issues[1]["state"] = "closed"
    else:
        path = Path(job["directory"]) / "start-input.json"
        data = json.loads(path.read_text())
        data["issues"]["1"]["body"] += "\n保存入力の改変。"
        path.write_text(json.dumps(data))
    assert invoke_worker(d, monkeypatch, job["id"]) == []
    row = d.row()
    assert d.job(row)["phase"] == "ended"
    assert row["status"] == "released"
    assert "次の予定回または明示実行" in d.job(row)["diagnostic"]
    assert not (Path(job["directory"]) / "runtime").exists()


def test_worker_rechecks_cited_external_inputs_after_reservation(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.h.gh.issues[2] = issue(2)
    first = decision(1)
    first["sources"].append("issue:2")
    d.h.response(first, decision(2))
    assert d.run()["result"] == "recorded"
    assert d.control.assign() == [1]
    job = d.job()
    d.h.gh.issues[2]["body"] += "\n引用資料の変更。"
    assert invoke_worker(d, monkeypatch, job["id"]) == []
    assert "judgement inputs changed" in d.job()["diagnostic"]
    assert d.state()["runs"][0]["candidates"]["2"]["state"] == "capacity_wait"


@pytest.mark.parametrize("turn", ["initial", "continuation", "changed-source"])
def test_evidence_comment_citation_survives_runtime_reservations(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, turn: str
) -> None:
    policy = importlib.import_module("parent.policy")
    d.h.gh.evidence_directory = d.h.store.directory / "evidence-issues"
    with d.h.store.locked(), monkeypatch.context() as creation:
        creation.setattr(d.h.gh, "_store", d.h.store)
        d.h.store.save()
        evidence = d.h.gh.evidence_issues().ensure(1, "operator", store=d.h.store)
    note = d.h.gh.write(
        "POST",
        f"repos/o/r/issues/{evidence.number}/comments",
        {
            "body": policy.marker(
                {
                    "parent": 1,
                    "event": "note",
                    "generation": 1,
                    "body_sha256": policy.digest("根拠"),
                }
            )
            + "\n\n根拠"
        },
    )
    first = decision(1)
    first["sources"].append(f"comment:1:{note['id']}")
    d.h.response(first)
    result = d.run()
    assert result["result"] == "recorded", result
    assert d.control.assign() == [1]
    original = d.job()
    citation = (
        f"https://github.com/o/r/issues/{evidence.number}#issuecomment-{note['id']}"
    )
    assert citation in d.row()["dispatch"]["candidate"]["sources"]
    if turn == "continuation":
        fixture_runtime(d, monkeypatch)
        d.accepted()
        d.runtime(original)
        d.control.reconcile()
        d.control.resume(1, "同じ証拠を参照して続ける。")
        d.control.reconcile()
        assert d.job()["resume_from"] == str(Path(original["directory"]) / "runtime")
    elif turn == "changed-source":
        changed = "引用した根拠の変更。"
        d.h.gh.comment_rows[evidence.number][0]["body"] = (
            policy.marker(
                {
                    "parent": 1,
                    "event": "note",
                    "generation": 1,
                    "body_sha256": policy.digest(changed),
                }
            )
            + "\n\n"
            + changed
        )
    calls = invoke_worker(d, monkeypatch, d.job()["id"])
    if turn == "changed-source":
        assert calls == []
        assert "judgement inputs changed" in d.job()["diagnostic"]
    else:
        assert len(calls) == 1 and calls[0]["phase"] == "starting"
        assert d.row()["status"] == "active"


def test_worker_claim_validates_inside_registry_lock_and_starts_only_once(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    job = d.job()

    def locked_validation(endpoint: str) -> None:
        with importlib.import_module("dispatcher.runtime").gate(
            d.h.store.directory / "registry.lock"
        ) as fd:
            assert fd is None

    d.h.gh.on_get = locked_validation
    calls = invoke_worker(d, monkeypatch, job["id"])
    assert len(calls) == 1 and calls[0]["phase"] == "starting"
    assert invoke_worker(d, monkeypatch, job["id"]) == []


def test_dispatcher_refuses_before_spawn_and_before_runner_popen(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, fake_d_drive: Path
) -> None:
    d.prepare()
    d.control.assign()
    job_id = d.job()["id"]
    spawned = MagicMock()
    monkeypatch.setattr(d.mod.Runtime, "spawn", spawned)

    low = 20 * GIB - 1
    set_available(fake_d_drive, low)
    with pytest.raises(d.mod.CapacityError, match="21474836479 bytes available"):
        d.control.launch_reserved()
    spawned.assert_not_called()
    assert d.job()["phase"] == "reserved"

    set_available(fake_d_drive, 20 * GIB)
    d.control.launch_reserved()
    spawned.assert_called_once()
    assert d.control.claim("o/r#1", job_id)

    set_available(fake_d_drive, low)
    with (
        pytest.raises(d.mod.CapacityError, match="21474836479 bytes available"),
        d.control.launch_admission("o/r#1", job_id),
    ):
        pytest.fail("low physical D: reached Popen admission")
    assert d.job()["phase"] == "reserved" and d.job()["worker"] is None
    assert not (Path(d.job()["directory"]) / "runtime").exists()
    set_available(fake_d_drive, 20 * GIB)
    assert d.control.claim("o/r#1", job_id)
    with d.control.launch_admission("o/r#1", job_id):
        pass
    assert d.job()["phase"] == "starting"


def test_dispatcher_retries_same_reservation_after_runner_refusal(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare_family(11)
    runner, low = late_capacity_runner(d.h.root)
    with d.h.store.locked():
        state = d.schedule.read()
        state["config"]["runner"] = str(runner)
        d.schedule.write(state)
    with monkeypatch.context() as patch:
        fixture_runtime(d, patch)
        d.control.assign()
        env = d.accepted()
        row = d.row()
        row["tasks"]["11"] = d.child_task(11, "delegation-11")
        d.update(row)
        identifier = d.control.start_child(1, 11, "delegation-11", "task", env)
        d.runtime(d.job())
        d.control.reconcile()
    job = d.row()["dispatch"]["jobs"][identifier]
    directory = Path(job["directory"])
    d.publish_github(monkeypatch)
    fake = d.h.root / "bin/codex"
    shutil.copyfile(Path(__file__).with_name("fake_dispatch_cli.py"), fake)
    fake.chmod(0o700)
    calls = d.h.root / "runtime-calls.jsonl"
    monkeypatch.setenv("FAKE_DISPATCH_CALLS", str(calls))
    command = dev_command(
        "dispatcher-worker",
        "--store",
        str(d.h.store.directory),
        "--state-dir",
        str(d.schedule.directory),
        "--key",
        "o/r#1",
        "--job",
        job["id"],
    )
    subprocess.run(command, check=True, timeout=20)
    result_path = directory / "runtime/result.json"
    refused = json.loads(result_path.read_text())
    assert refused["turn_end_reason"] == "capacity_blocked"
    assert refused["agent_spawned"] is False
    assert d.row()["dispatch"]["jobs"][identifier]["runner_exit"] == 75
    assert not calls.exists()
    d.control.reconcile()
    row = d.row()
    assert row["dispatch"]["jobs"][identifier]["phase"] == "reserved"
    assert row["dispatch"]["jobs"][identifier]["delegation_id"] == "delegation-11"
    assert "worker_ended" not in row["tasks"]["11"]

    low.unlink()
    subprocess.run(command, check=True, timeout=20)
    accepted = json.loads(result_path.read_text())
    assert accepted["result"] == "completed"
    assert accepted["run_id"] != refused["run_id"]
    d.control.reconcile()
    assert d.row()["dispatch"]["jobs"][identifier]["phase"] == "ended"
    assert d.row()["tasks"]["11"]["worker_ended"]["delegation_id"] == "delegation-11"
    assert len(calls.read_text().splitlines()) == 1
    assert any(
        json.loads(path.read_text())["run_id"] == refused["run_id"]
        for path in directory.glob("capacity-refusals/*/runtime/result.json")
    )


def test_worker_claim_preserves_explicit_parent_stop(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    row = d.row()
    row["dispatch"]["phase"] = "stopped"
    d.update(row)
    assert invoke_worker(d, monkeypatch, d.job()["id"]) == []
    assert d.row()["dispatch"]["phase"] == "stopped"
    assert d.row()["status"] == "active"


def test_worker_claim_with_launch_evidence_requires_recovery_and_holds_capacity(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare(1, 2)
    d.control.assign()
    job = d.job()
    (Path(job["directory"]) / "runner.stdout").touch()
    assert invoke_worker(d, monkeypatch, job["id"]) == []
    assert d.row()["dispatch"]["phase"] == "recovery_required"
    assert d.job()["phase"] == "recovery_required"
    assert d.control.assign() == []


def test_rejected_parent_reservation_can_be_rejudged_with_history_preserved(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    owner_changes = fenced_owner_writes(monkeypatch)
    previous = d.row()["dispatch"]
    d.h.gh.issues[1]["body"] += "\n要件を変更する。"
    assert invoke_worker(d, monkeypatch, d.job()["id"]) == []
    assert len(owner_changes) == 1  # Failed admission releases the initial owner.
    assert d.control.assign() == []
    assert len(d.h.calls.read_text().splitlines()) == 1
    assert d.run(explicit=True)["result"] == "recorded"
    assert d.control.assign() == [1]
    row = d.row()
    assert row["generation"] == 2
    assert row["dispatch"]["assignment_id"] != previous["assignment_id"]
    assert row["dispatch_history"][0]["assignment_id"] == previous["assignment_id"]
    assert (
        row["dispatch_history"][0]["jobs"][previous["active_job"]][
            "cancelled_before_start"
        ]
        is True
    )
    assert len(invoke_worker(d, monkeypatch, d.job()["id"])) == 1


def test_slot_waiting_and_sequential_candidates_keep_owner(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare(1, 2)
    assert d.control.assign() == [1]
    owner_changes = fenced_owner_writes(monkeypatch)
    env = d.accepted()
    assert len(owner_changes) == 1
    assert env["CLAUDE_CODE_SESSION_ID"] == "fixture-session"
    assert d.control.assign() == []
    job = d.job()
    d.runtime(job)
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "waiting"
    assert d.row()["status"] == "active"
    assert d.control.assign() == [2]
    assert (
        d.control.status(d.now("2026-10-22T09:00:00+09:00"))["used_parent_slots"] == 1
    )
    d.control.resume(1, "CI完了")
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "resume_pending"
    assert len(d.row()["dispatch"]["jobs"]) == 1


def test_crash_after_reservation_before_schedule_save_reuses_same_claim(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    original = d.schedule.write
    monkeypatch.setattr(
        d.schedule, "write", lambda _: (_ for _ in ()).throw(OSError("crash"))
    )
    with pytest.raises(OSError):
        d.control.assign()
    first = d.row()
    monkeypatch.setattr(d.schedule, "write", original)
    assert d.control.assign() == []
    assert d.row() == first
    assert d.state()["runs"][0]["candidates"]["1"]["state"] == "assigned"


def test_startup_without_result_holds_slot_and_never_invents_session(
    d: DispatchHarness,
) -> None:
    d.prepare(1, 2)
    assert d.control.assign() == [1]
    row = d.row()
    d.job(row)["phase"] = "starting"
    d.update(row)
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "recovery_required"
    assert d.control.assign() == []
    with pytest.raises(ValueError):
        d.control.resume(1, "unknown outcome")


def test_inherited_launcher_lock_prevents_startup_recovery(d: DispatchHarness) -> None:
    d.prepare()
    d.control.assign()
    row = d.row()
    job = d.job(row)
    job["phase"] = "starting"
    d.update(row)
    with importlib.import_module("dispatcher.runtime").gate(
        Path(job["directory"]) / "lifetime.lock"
    ):
        d.control.reconcile()
        assert d.row()["dispatch"]["phase"] == "reserved"


def test_children_redelegation_cannot_hide_live_workers(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare_family(10, 11, 12)
    d.control.assign()
    env = d.accepted()
    row = d.row()
    for n in (10, 11, 12):
        row["tasks"][str(n)] = d.child_task(n, str(n))
    # Reservation policy normally prevents the third; the runtime entry refuses
    # even if another caller changes that policy directly.
    d.update(row)
    with pytest.raises(ValueError, match="reservation limit"):
        d.control.start_child(1, 10, "10", "task", env)
    row["tasks"].pop("12")
    d.update(row)
    first = d.control.start_child(1, 10, "10", "task", env)
    d.control.start_child(1, 11, "11", "task", env, WORKER_DEFAULT_MODEL)
    row = d.row()
    row["tasks"]["10"]["delegation_id"] = "new-delegation"
    row["tasks"]["10"]["worker_ended"] = {
        "delegation_id": "new-delegation",
        "evidence": "claimed elsewhere",
    }
    d.update(row)
    with pytest.raises(ValueError):
        d.control.start_child(1, 10, "new-delegation", "task", env)
    row = d.row()
    assert row["dispatch"]["jobs"][first]["phase"] == "reserved"
    d.runtime(d.job(row))
    d.control.reconcile()
    assert (
        d.control.status(d.now("2026-10-22T09:00:00+09:00"))["used_parent_slots"] == 1
    )
    assert d.mod.children_pending(d.row()) == [10, 11]


def test_child_end_event_releases_only_matching_delegation_and_resumes_same_parent(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare_family(10)
    d.control.assign()
    env = d.accepted()
    original_parent = d.job()
    row = d.row()
    row["tasks"]["10"] = d.child_task(10, "d1")
    d.update(row)
    child_id = d.control.start_child(1, 10, "d1", "task", env)
    row = d.row()
    child = row["dispatch"]["jobs"][child_id]
    child["phase"] = "starting"
    d.update(row)
    d.runtime(d.job(row))
    d.runtime(child, live=True)
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "waiting"
    d.runtime(child)
    d.control.reconcile()
    row = d.row()
    assert row["tasks"]["10"]["worker_ended"]["delegation_id"] == "d1"
    assert len(row["dispatch"]["jobs"]) == 3
    assert d.job(row)["resume_from"] == str(
        Path(original_parent["directory"]) / "runtime"
    )
    assert row["session"] == "claude:fixture-session"


@pytest.mark.parametrize("which", ["schedule", "registry", "extension"])
def test_corrupt_state_is_not_reset(d: DispatchHarness, which: str) -> None:
    d.prepare()
    d.control.assign()
    path = d.schedule.path if which == "schedule" else d.h.store.path
    if which == "extension":
        row = d.row()
        row["dispatch"]["schema_version"] = 999
        d.update(row)
    else:
        path.write_text('{"version":1,"version":1}')
    before = path.read_bytes()
    with pytest.raises((ValueError, KeyError)):
        d.control.reconcile()
    assert path.read_bytes() == before


@pytest.mark.parametrize("loss", ["missing", "empty"])
def test_lost_registry_with_live_worker_and_waiting_candidate_blocks_all_operations(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare(1, 2)
    assert d.control.assign() == [1]
    d.accepted()
    assert d.state()["runs"][0]["candidates"]["2"]["state"] == "capacity_wait"
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], cwd=d.h.work
    ) as worker:
        try:
            row = d.row()
            identity = importlib.import_module("dispatcher.runtime").process_identity(
                worker.pid
            )
            assert d.mod.alive(identity)
            d.job(row)["worker"] = identity
            d.update(row)
            schedule_before = d.schedule.path.read_bytes()
            if loss == "missing":
                d.h.store.path.unlink()
            else:
                d.h.store.path.write_text('{"version": 1, "parents": {}}\n')
            registry_before = d.h.store.path.read_bytes() if loss == "empty" else None
            operations = [
                lambda: d.control.reconcile(),
                lambda: d.control.reconcile(stop=True),
                lambda: d.control.assign(),
                lambda: d.control.launch_reserved(),
                lambda: d.control.status(d.now("2026-10-22T09:00:00+09:00")),
                lambda: d.control.resume(1, "CI完了"),
                lambda: d.service.stop_judgement(d.h.store, d.schedule),
                lambda: d.service.recover_judgement(d.h.store, d.schedule, "確認"),
                lambda: d.run("2026-10-22T20:00:00+09:00"),
            ]
            for operation in operations:
                with pytest.raises(ValueError, match="registry.*README"):
                    operation()
                assert d.schedule.path.read_bytes() == schedule_before
                assert (
                    d.h.store.path.read_bytes() if d.h.store.path.exists() else None
                ) == registry_before
                assert d.mod.alive(identity)
            assert len(d.h.calls.read_text().splitlines()) == 1
        finally:
            worker.terminate()
            worker.wait(timeout=5)


def test_disable_and_shutdown_do_not_abandon_live_child(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    d.accepted()
    d.service.stop_judgement(d.h.store, d.schedule)
    assert d.run("2026-10-23T08:00:00+09:00")["result"] == "disabled"
    d.control.reconcile(stop=True)
    assert d.row()["dispatch"]["phase"] == "stopped"
    assert d.row()["status"] == "active"


def test_lost_judgment_response_reconciles_saved_result(d: DispatchHarness) -> None:
    d.prepare()
    with d.h.store.locked():
        state = d.schedule.read()
        state["active"] = state["runs"][0]["id"]
        state["runs"][0].update(phase="running", controller=None)
        d.schedule.write(state)
    assert d.run()["result"] == "not_due"
    assert d.state()["active"] is None
    assert d.control.assign() == [1]
    assert len(d.h.calls.read_text().splitlines()) == 1


def test_unconfirmed_previous_judgment_blocks_next_slot_until_explicit_recovery(
    d: DispatchHarness,
) -> None:
    d.prepare()
    with d.h.store.locked():
        state = d.schedule.read()
        run = state["runs"][0]
        run.update(phase="running", controller=None)
        state["active"] = run["id"]
        d.schedule.write(state)
    result_path = Path(run["directory"]) / "agent-runtime/result.json"
    record = json.loads(result_path.read_text())
    record.update(result="running", cleanup_complete=False)
    result_path.write_text(json.dumps(record))
    assert d.run("2026-10-22T20:00:00+09:00")["result"] == "recovery_required"
    assert len(d.h.calls.read_text().splitlines()) == 1
    # The current runner requires explicit descendant-cleanup evidence after
    # losing its subreaper; an empty CLI group does not release this gate.
    with pytest.raises(ValueError, match="cleanup remains unconfirmed"):
        d.service.recover_judgement(d.h.store, d.schedule, "CLI group is empty")
    assert d.state()["active"] == run["id"]
    record = json.loads(result_path.read_text())
    confirmation = result_path.parent / "supervisor-cleanup.json"
    confirmation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                **{key: record[key] for key in ("run_id", "runner", "process")},
                "cleanup_complete": True,
                "evidence": "offline fixture CLI returned and has no descendant tools",
            }
        )
    )
    confirmed = subprocess.run(
        [
            str(d.h.mod.standard_runner()),
            "stop",
            "--run-dir",
            str(result_path.parent),
            "--cleanup-confirmation",
            str(confirmation),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert confirmed.returncode == 0, confirmed.stderr
    d.service.recover_judgement(
        d.h.store,
        d.schedule,
        "inspected old runner/CLI/group; runner stop confirmed cleanup",
    )
    assert d.state()["active"] is None
    assert d.run("2026-10-22T20:00:00+09:00")["result"] == "recorded"
    assert len(d.h.calls.read_text().splitlines()) == 2


def test_parent_completion_does_not_free_unconfirmed_child_reservation(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare(1, 2)
    d.control.assign()
    d.accepted()
    row = d.row()
    row["tasks"]["10"] = {
        "delegated": True,
        "delegation_id": "still-live",
        "stopped": True,
    }
    d.update(row)
    d.runtime(d.job(row), state="completed")
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "failed"
    assert d.row()["status"] == "active"
    assert d.mod.occupies(d.row())
    assert d.control.assign() == []


@pytest.mark.parametrize("handoff_at", [None, "before_worker", "worker", "decision"])
def test_supervisor_end_reconciles_logs_after_saving_assignment_without_holding_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handoff_at: str | None
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    d = DispatchHarness(
        tmp_path,
        monkeypatch,
        registry_directory=tmp_path / "state/tennis-lab-agents/parent-sessions",
    )
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    d.accepted()
    row = d.row()
    board_storage = importlib.import_module("board.storage")
    board_names = importlib.import_module("board.names")
    board = board_storage.Store(board_storage.directory(os.environ))
    with board.transaction() as connection:
        name = board_names.ensure_name(
            connection, "o/r", 1, None, now=d.now("2026-10-22T07:00:00+09:00")
        )
    with d.control.store.snapshot() as registry:
        board.migrate_sessions(registry.ownership_index())
    with board.read() as connection:
        assert board_names.by_id(connection, name.id).retired_at is None
    job = d.job(row)
    d.runtime(job, state="completed")
    response = json.loads((Path(job["directory"]) / "runtime/final.md").read_text())
    with d.control.store.locked():
        current = d.control.store.parents["o/r#1"]
        auth = d.mod.authorization(d.control._session("o/r#1", current))
        current["completion"] = {"state": "completed", "finish_sha256": "f" * 64}
        current["development_result"] = {
            "completion_receipt": {
                "job": job["id"],
                "generation": current["generation"],
                "authorization": auth,
                "response_sha256": importlib.import_module("parent.policy").digest(
                    response
                ),
                "finish_sha256": "f" * 64,
            }
        }
        d.control.store.save()
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    reconciliation = importlib.import_module("worker_logs.reconciliation")
    calls = []

    def handoff() -> None:
        with d.control.store.locked():
            current = d.control.store.parents["o/r#1"]
            current.update(
                session="claude:successor-private",
                generation=2,
                status="active",
                publication_exit={"generation": 2, "event": "handoff_accepted"},
            )
            d.control.store.save()

    finish = lifecycle.finish_supervised

    def finish_after_handoff(*args: Any, **kwargs: Any) -> dict:
        with board.read() as connection:
            assert board_names.by_id(connection, name.id).retired_at is not None
        if handoff_at == "before_worker":
            handoff()
        return dict(finish(*args, **kwargs))

    def workers(*args: Any, **kwargs: Any) -> list:
        assert handoff_at != "before_worker", "old generation started a publication"
        assert d.control.store._lock is None
        assert d.control.store.read_data()["parents"]["o/r#1"]["status"] == "ended"
        calls.append("workers")
        if handoff_at == "worker":
            handoff()
        return []

    def decisions(*args: Any, **kwargs: Any) -> dict:
        assert handoff_at not in {"before_worker", "worker"}, (
            "old generation started another decision publication"
        )
        assert d.control.store._lock is None and calls == ["workers"]
        log = reconciliation.decision_journal(
            "o/r", 1, state_dir=d.control.store.directory
        )
        assert any(e["key"] == "supervisor-ended:1" for e in log.read()["entries"])
        calls.append("decisions")
        if handoff_at == "decision":
            handoff()
        return {"error": "github_failed"}

    monkeypatch.setattr(lifecycle, "finish_supervised", finish_after_handoff)
    monkeypatch.setattr(lifecycle, "continue_workers", workers)
    monkeypatch.setattr(lifecycle, "publish_decisions", decisions)
    owner_changes = fenced_owner_writes(monkeypatch) if handoff_at is None else None
    d.control.reconcile()
    if owner_changes is not None:
        assert len(owner_changes) == 1  # Current parent runtime transitions to ended.
    ended = d.row()
    if handoff_at:
        assert ended["publication_exit"] == {
            "generation": 2,
            "event": "handoff_accepted",
        }
        assert (
            ended["generation"] == 2 and ended["session"] == "claude:successor-private"
        )
        path = (
            d.control.store.directory
            / "publication-exits"
            / importlib.import_module("worker_logs.schema").sha(b"o/r")
            / "1/1-ended.json"
        )
        checkpoint = json.loads(path.read_text())
    else:
        checkpoint = ended["publication_exit"]
    assert (
        ended["status"] == ("active" if handoff_at else "ended")
        and ended["dispatch"]["phase"] == "completed"
    )
    assert checkpoint["event"] == "ended" and checkpoint["publication_actor"] == (
        1 if handoff_at else "unassigned"
    )
    assert (
        checkpoint["error"] == ("log_owner_mismatch" if handoff_at else "github_failed")
        and checkpoint["remaining_complete"] is True
    )
    assert checkpoint["remaining"][0]["kind"] == "decision_log"
    log = reconciliation.decision_journal("o/r", 1, state_dir=d.control.store.directory)
    captured = [e["record"] for e in log.read()["entries"] if e["event"] == "capture"]
    typed = [
        r
        for r in captured
        if r["kind"] == "result"
        and r["data"].get("observation", {}).get("kind") == "termination"
    ]
    assert len(typed) == 1 and typed[0]["data"]["observation"]["event"] == "ended"
    ended_sources = [
        e["record"]["id"]
        for e in log.read()["entries"]
        if e.get("key") == "supervisor-ended:1"
    ]
    assert len(ended_sources) == 1
    assert typed[0]["data"]["previous_result_id"] == ended_sources[0]
    assert checkpoint["remaining"][0]["unpublished_count"] == len(captured)
    before_retry = {r["id"] for r in captured}
    assert checkpoint["resume_command"] and "publication_exit_pending" not in ended
    d.control.reconcile()
    lifecycle.capture_supervised_exit("o/r", 1, 1, state_dir=d.control.store.directory)
    assert calls == (
        []
        if handoff_at == "before_worker"
        else ["workers"]
        if handoff_at == "worker"
        else ["workers", "decisions"]
    )
    assert {r["id"] for r in log.status()} == before_retry


def test_bootstrap_does_not_bind_a_different_cli_session(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    row = d.row()
    job = d.job(row)
    job["phase"] = "starting"
    d.update(row)
    d.runtime(job, live=True)
    before = d.row()
    with pytest.raises(ValueError, match="identity"):
        d.control.accept(
            json.loads((Path(job["directory"]) / "input.json").read_text()),
            {
                "CLAUDE_CODE_SESSION_ID": "other-session",
                "AGENT_RUNTIME_RUN_DIR": str(Path(job["directory"]) / "runtime"),
                "AGENT_RUNTIME_TASK_ID": job["task_id"],
            },
        )
    after = d.row()
    assert {k: after[k] for k in ("session", "status", "generation", "tasks")} == {
        k: before[k] for k in ("session", "status", "generation", "tasks")
    }
    assert after["dispatch"]["phase"] == before["dispatch"]["phase"]
    assert after["dispatch"]["jobs"][job["id"]]["observation"]["kind"] == "status"


def test_dispatcher_role_is_bound_to_the_reserved_parent_before_and_after_accept(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare(1, 2)
    assert d.control.assign() == [1]
    row = d.row()
    job = d.job(row)
    job["phase"] = "starting"
    d.update(row)
    d.runtime(job, live=True)
    identity = "claude:fixture-session"
    directory = Path(job["directory"]) / "runtime"
    env = {
        "CLAUDE_CODE_SESSION_ID": "fixture-session",
        "AGENT_RUNTIME_RUN_DIR": str(directory),
        "AGENT_RUNTIME_TASK_ID": job["task_id"],
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    records = importlib.import_module("parent.session_records")
    store = d.h.store
    with store.locked():
        assert records.owner_mode(store, identity, None) == "autonomous"
        with pytest.raises(ValueError, match="reserved for a different parent"):
            d.mod.ParentSession(d.h.gh, store, 2, identity).register("予約外の要約")
        assert records.read_session(store, identity) is None
        assert "o/r#2" not in store.parents

    inputs = json.loads((directory.parent / "input.json").read_text())
    assert d.control.accept(inputs, env)["accepted"] is True
    with store.locked():
        assert records.owner_mode(store, identity, None) == "autonomous"
        saved = records.read_session(store, identity)
        assert saved is not None and saved.mode == "autonomous"
        assigned = store.parents["o/r#1"]
        assert assigned["owner_mode"] == "autonomous"
        assert records.summary_fields(store, assigned) == {
            "display_summary": None,
            "display_summary_reason": "missing_legacy",
        }
        assert assigned["assignment_updated_at"] != row["assignment_updated_at"]
        with pytest.raises(ValueError, match="missing runner environment"):
            records.owner_mode(store, identity, None, env={})
        target = d.mod.ParentSession(d.h.gh, store, 2, identity)
        with pytest.raises(ValueError, match="reserved for a different parent"):
            target.register("予約外の要約")
        offered = {
            "session": "claude:outgoing",
            "status": "handoff_pending",
            "generation": 1,
            "tasks": {},
            "reviews": [],
        }
        store.parents["o/r#2"] = offered
        store.save()
        with pytest.raises(ValueError, match="reserved for a different parent"):
            target.accept("引継ぎ", summary="受領側の要約")
        assert store.parents["o/r#2"] == offered
        assert store.parents["o/r#1"] == assigned


@pytest.mark.parametrize("command", ["register", "handoff", "register_unverified"])
def test_unaccepted_dispatcher_root_without_env_cannot_take_another_parent(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare(1, 2)
    assert d.control.assign() == [1]
    row = d.row()
    job = d.job(row)
    job["phase"] = "starting"
    d.update(row)
    d.runtime(job, live=True)
    identity = "claude:fixture-session"
    directory = Path(job["directory"]) / "runtime"
    runner = directory / "result.json"
    original_runner = runner.read_bytes()
    monkeypatch.delenv("AGENT_RUNTIME_RUN_DIR", raising=False)
    monkeypatch.delenv("AGENT_RUNTIME_TASK_ID", raising=False)
    store = d.h.store
    with store.locked():
        if command == "handoff":
            store.parents["o/r#2"] = {
                "session": "claude:outgoing",
                "status": "handoff_pending",
                "generation": 1,
                "tasks": {},
                "reviews": [],
            }
        store.migrate()

    if command == "register_unverified":
        runner.unlink()

    def private_snapshot() -> dict[Path, bytes]:
        return {
            path: path.read_bytes()
            for root in (store.directory, d.schedule.directory)
            for path in root.rglob("*.json")
        }

    before = private_snapshot()
    writes = list(d.h.gh.writes)
    expected = (
        "missing runner environment|could not verify a dispatcher parent reservation"
    )
    with store.ownership(), store.locked(), pytest.raises(ValueError, match=expected):
        target = d.mod.ParentSession(d.h.gh, store, 2, identity)
        if command == "handoff":
            target.accept("引継ぎ", summary="受領側の要約")
        else:
            target.register("登録用の要約")
    assert private_snapshot() == before
    assert d.h.gh.writes == writes

    if command == "register_unverified":
        runner.write_bytes(original_runner)
    env = {
        "CLAUDE_CODE_SESSION_ID": "fixture-session",
        "AGENT_RUNTIME_RUN_DIR": str(directory),
        "AGENT_RUNTIME_TASK_ID": job["task_id"],
    }
    inputs = json.loads((directory.parent / "input.json").read_text())
    assert d.control.accept(inputs, env)["accepted"] is True
    assert d.row()["session"] == identity


@pytest.mark.parametrize("readout", ["mode", "assignment_time"])
def test_legacy_handoff_invalidates_previous_assignment_metadata(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, readout: str
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    d.accepted()
    store = d.h.store
    identity = "claude:legacy-receiver"
    row = d.row()
    row["assignment_binding"] = {
        field: row[field] for field in ("session", "generation", "status")
    }
    # The previous generation keeps unknown fields while transferring ownership.
    row.update(
        session=identity,
        generation=row["generation"] + 1,
        assignment_origin="handoff",
        display_summary="旧CLIの要約",
    )
    development = importlib.import_module("parent.development")
    development.transfer_controller(row, None, "旧CLIの引継ぎ", takeover=True)
    d.update(row)

    if readout == "mode":
        records = importlib.import_module("parent.session_records")
        with store.locked():
            assert records.owner_mode(store, identity, None, env={}) == "manual"
            assert records.summary_fields(store, store.parents["o/r#1"]) == {
                "display_summary": None,
                "display_summary_reason": "parent_summary_owner_unknown",
            }
    else:
        assignments = importlib.import_module("parent.assignments")
        monkeypatch.setattr(
            assignments.GitHub, "authenticated_login", lambda _: "operator"
        )
        monkeypatch.setattr(
            assignments.GitHub,
            "record_history",
            lambda *_: assignments.History((), (), [], [], None),
        )
        (item,) = assignments.list_assignments(store, identity)
        assert item["assignment_updated_at"] is None
        assert (
            item["assignment_updated_at_reason"]
            == "assignment_timestamp_owner_mismatch"
        )


@pytest.mark.parametrize(
    "damage",
    [
        "one_reference",
        "missing_record",
        "other_root",
        "other_dispatcher",
        "implementation_job",
    ],
)
def test_dispatcher_role_refuses_incomplete_or_mismatched_runner_evidence(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    d.prepare()
    d.control.assign()
    row = d.row()
    job = d.job(row)
    job["phase"] = "starting"
    if damage == "implementation_job":
        job["role"] = "implementation"
    d.update(row)
    d.runtime(job, live=True)
    identity = "claude:fixture-session"
    directory = Path(job["directory"]) / "runtime"
    env = {
        "AGENT_RUNTIME_RUN_DIR": str(directory),
        "AGENT_RUNTIME_TASK_ID": job["task_id"],
    }
    explicit = None
    if damage == "one_reference":
        del env["AGENT_RUNTIME_TASK_ID"]
    elif damage == "missing_record":
        (directory / "result.json").unlink()
    elif damage == "other_root":
        identity = "claude:unrelated"
    elif damage == "other_dispatcher":
        explicit = d.schedule.directory.with_name("other-dispatcher")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    store = d.h.store
    # Try to receive another parent while the real dispatcher has a reservation.
    with store.locked():
        store.parents["o/r#2"] = {
            "session": "claude:old-manual",
            "status": "handoff_pending",
            "generation": 1,
            "tasks": {},
            "reviews": [],
        }
        store.save()
        with pytest.raises(ValueError, match="dispatcher parent"):
            d.mod.ParentSession(d.h.gh, store, 2, identity).accept(
                "引継ぎ", summary="要約", dispatcher_directory=explicit
            )
    other = store.read_record("o/r#2")
    assert other is not None and other["session"] == "claude:old-manual"
    assert not (store.directory / "sessions").exists()


def test_manual_handoff_keeps_dispatch_history_and_sets_the_receiving_role(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    d.accepted()
    store = d.h.store
    identity = "claude:manual-incoming"
    records = importlib.import_module("parent.session_records")
    with store.locked():
        store.parents["o/r#1"]["status"] = "handoff_pending"
        store.save()
        d.mod.ParentSession(d.h.gh, store, 1, identity).accept(
            "引継ぎ", summary="受領側の要約"
        )
        row = store.parents["o/r#1"]
        assert row["session"] == identity
        assert row["owner_mode"] == "manual"
        assert row["dispatch"]["controller_mode"] == "handoff"
        assert records.owner_mode(store, identity, None, env={}) == "manual"
        assert records.read_session(store, identity).display_summary == "受領側の要約"


def test_new_child_delegation_resumes_previous_child_session(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare_family(10)
    d.control.assign()
    env = d.accepted()
    row = d.row()
    row["tasks"]["10"] = d.child_task(10, "d1")
    row["tasks"]["10"]["preflight"].update(
        phase="implementing", skip_reason="session継続fixtureの自明な変更。"
    )
    d.update(row)
    job_id = d.control.start_child(1, 10, "d1", "initial", env)
    row = d.row()
    child = row["dispatch"]["jobs"][job_id]
    child["phase"] = "starting"
    d.update(row)
    d.runtime(child)
    d.control.reconcile()
    with d.control.store.locked():
        row = d.control.store.parents["o/r#1"]
        session = d.control._session("o/r#1", row)
        preflight = importlib.import_module("parent.worker_preflight")
        prepared, _ = preflight.prepare_turn(session, 10, "fix", resume=True)
        row["tasks"]["10"]["delegation_id"] = "d2"
        row["tasks"]["10"].pop("worker_ended")
        preflight.commit_turn(row["tasks"]["10"], prepared)
        d.control.store.save()
    resumed = d.control.start_child(1, 10, "d2", "fix", env)
    assert d.row()["dispatch"]["jobs"][resumed]["resume_from"] == str(
        Path(child["directory"]) / "runtime"
    )


@pytest.fixture
def registered_repair(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> tuple[DispatchHarness, Any]:
    fixture_runtime(d, monkeypatch)
    runtime_module = importlib.import_module("dispatcher.runtime")
    runtime_type = runtime_module.Runtime
    repairs = importlib.import_module("dispatcher.repairs")
    settings = importlib.import_module("lib.agent_settings")
    d.prepare_family(10)
    d.control.assign()
    env = d.accepted()
    row = d.row()
    row["tasks"]["10"] = d.child_task(10, "creator")
    d.update(row)
    creator_id = d.control.start_child(1, 10, "creator", "initial", env)
    creator = d.row()["dispatch"]["jobs"][creator_id]
    creator["phase"] = "starting"
    row = d.row()
    row["dispatch"]["jobs"][creator_id] = creator
    d.update(row)
    d.runtime(creator)
    record_path = Path(creator["directory"]) / "runtime/result.json"
    record = json.loads(record_path.read_text())
    record["contract"].update(
        branch="test",
        settings=settings.resolve(
            previous_config(d.h.root / "previous.conf"),
            "codex",
            None,
            OLD_SOL,
            None,
            "write",
        ),
    )
    record_path.write_text(json.dumps(record))
    d.control.reconcile()
    d.h.gh.prs = [
        {
            "number": 42,
            "body": "Closes #10",
            "state": "open",
            "merged_at": None,
            "draft": False,
            "labels": [],
            "head": {"ref": "test", "sha": "a" * 40, "repo": {"full_name": "o/r"}},
        }
    ]
    with d.h.store.locked():
        row = d.h.store.parents["o/r#1"]
        session = d.control._session("o/r#1", row)
        repairs.register_progression(session, "pipeline-1", child=10, pr=42)
    # Keep the class binding stable for modules imported inside a repair test.
    monkeypatch.setattr(runtime_type, "inspect", FixtureRuntime.inspect)
    monkeypatch.setattr(runtime_type, "ended", FixtureRuntime.ended)
    return d, runtime_type


def test_registered_progression_reserves_repair_without_parent_runtime_environment(
    registered_repair: tuple[DispatchHarness, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    d, runtime_type = registered_repair
    creator = next(j for j in d.row()["dispatch"]["jobs"].values() if j["child"] == 10)
    record_path = Path(creator["directory"]) / "runtime/result.json"
    with pytest.raises(ValueError, match="owner-registered"):
        d.control.start_repair(1, "missing-pipeline", "ci-1", "Failed import.")
    # The detached caller has no parent runtime environment to impersonate.
    for key in (
        "CLAUDE_CODE_SESSION_ID",
        "CODEX_THREAD_ID",
        "AGENT_RUNTIME_RUN_DIR",
        "AGENT_RUNTIME_TASK_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    repair_id = d.control.start_repair(1, "pipeline-1", "ci-1", "Failed import.")
    assert (
        d.control.start_repair(1, "pipeline-1", "ci-1", "Failed import.") == repair_id
    )
    job = d.row()["dispatch"]["jobs"][repair_id]
    assert job["resume_from"] == str(record_path.parent)
    assert job["model"] == OLD_SOL
    assert job["task_id"] == creator["task_id"]
    assert job["repair"] == {"schema_version": 1, "repair_id": "ci-1", "pr": 42}
    with pytest.raises(ValueError, match="another request"):
        d.control.start_repair(1, "pipeline-1", "ci-1", "Different failure.")
    claimed = d.control.claim("o/r#1", repair_id)
    assert claimed is not None
    assert d.control.claim("o/r#1", repair_id) is None
    captured = d.h.root / "repair-argv.json"
    runner = d.h.root / "repair-runner"
    runner.write_text(
        f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\nPath({str(captured)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    runner.chmod(0o700)
    with (d.h.root / "repair-execute.lock").open("a") as lock:
        assert runtime_type(runner).execute(claimed, lock.fileno()) == 0
    argv = json.loads(captured.read_text())
    assert argv[:3] == ["resume", "--resume-from", str(record_path.parent)]
    assert argv[argv.index("--effort") + 1] == "high"
    assert argv[argv.index("--model") + 1] == OLD_SOL
    assert argv[argv.index("--repair-id") + 1] == "ci-1"
    # Registration is checked again at admission, before another runtime starts.
    row = d.row()
    row["generation"] += 1
    d.update(row)
    with pytest.raises(ValueError, match="owner/authority/delegation"):
        d.control.start_repair(1, "pipeline-1", "ci-2", "Failed import.")


@pytest.mark.parametrize("target", ["parent", "child", "pr"])
@pytest.mark.parametrize("timing", ["reserved", "claimed"])
def test_dispatch_repair_rechecks_needs_human_before_popen(
    registered_repair: tuple[DispatchHarness, Any],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    timing: str,
) -> None:
    d, runtime_type = registered_repair
    job_id = d.control.start_repair(1, "pipeline-1", "ci-label", "Failed import.")
    claimed = d.control.claim("o/r#1", job_id) if timing == "claimed" else None
    if timing == "claimed":
        assert claimed is not None
    remote = (
        d.h.gh.prs[0]
        if target == "pr"
        else d.h.gh.issues[1 if target == "parent" else 10]
    )
    remote["labels"].append({"name": "needs-human"})
    if timing == "reserved":
        claimed = d.control.claim("o/r#1", job_id)
    popen = MagicMock()
    popen.return_value.wait.return_value = 0
    monkeypatch.setattr("runtime.context.ChildCommand.popen", popen)
    if claimed is not None:
        runtime = runtime_type(Path(claimed["runner"]))
        runtime.launch_context = lambda: d.control.launch_admission("o/r#1", job_id)
        with pytest.raises(ValueError, match="needs-human|human decision"):
            runtime.execute(claimed, 0)
    popen.assert_not_called()
    rejected = d.row()["dispatch"]["jobs"][job_id]
    assert rejected["phase"] == "ended" and rejected["cancelled_before_start"]
    assert (
        "needs-human" in rejected["diagnostic"]
        or "human decision" in rejected["diagnostic"]
    )
    assert not (Path(rejected["directory"]) / "runtime").exists()


@pytest.mark.parametrize("change", ["handoff", "authorization"])
def test_dispatch_repair_rechecks_registration_after_claim(
    registered_repair: tuple[DispatchHarness, Any],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    d, runtime_type = registered_repair
    job_id = d.control.start_repair(1, "pipeline-1", "ci-owner", "Failed import.")
    claimed = d.control.claim("o/r#1", job_id)
    assert claimed is not None
    with d.h.store.ownership(), d.h.store.locked():
        row = d.h.store.parents["o/r#1"]
        if change == "handoff":
            row.update(session="codex:new-owner", generation=row["generation"] + 1)
            current_auth = importlib.import_module("parent.execution").authorization(
                d.control._session("o/r#1", row)
            )
            importlib.import_module("parent.development").transfer_controller(
                row, current_auth, "claim後の引継ぎ", takeover=True
            )
        else:
            row["repair_progressions"]["pipeline-1"]["authorization"][
                "execution_basis_sha256"
            ] = "f" * 64
        d.h.store.save()
    owner = d.row()["session"], d.row()["generation"]
    runtime = runtime_type(Path(claimed["runner"]))
    runtime.launch_context = lambda: d.control.launch_admission("o/r#1", job_id)
    popen = MagicMock()
    popen.return_value.wait.return_value = 0
    monkeypatch.setattr("runtime.context.ChildCommand.popen", popen)
    with pytest.raises(ValueError, match="owner/authority/delegation"):
        runtime.execute(claimed, 0)
    popen.assert_not_called()
    rejected = d.row()["dispatch"]["jobs"][job_id]
    assert rejected["phase"] == "ended" and rejected["cancelled_before_start"]
    assert "owner/authority/delegation" in rejected["diagnostic"]
    assert not (Path(rejected["directory"]) / "runtime").exists()
    assert (d.row()["session"], d.row()["generation"]) == owner


@pytest.mark.parametrize("boundary", ["claim", "popen"])
def test_dispatch_repair_defers_after_concurrent_receipt_update(
    registered_repair: tuple[DispatchHarness, Any],
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    d, runtime_type = registered_repair
    key = "o/r#1"
    job_id = d.control.start_repair(1, "pipeline-1", "ci-registry", "Failed import.")
    row = d.row()
    reservation = row["dispatch"]["jobs"][job_id]
    backend_type = importlib.import_module(
        "lib.ops_review.progression_backend"
    ).LiveBackend
    backend = backend_type(
        {
            "id": "parent-1-" + "1" * 32,
            "request": {"repo": "o/r", "parent_issue": 1},
            "owner": row["session"],
            "generation": row["generation"],
            "targets": {},
        },
        d.h.store,
    )
    admission = importlib.import_module("parent.repair_admission")
    registry = d.h.store
    receiver = type(registry)(registry.directory, d.schedule)
    conflict = importlib.import_module("parent.state").RegistryConflict

    def concurrent_receipt() -> None:
        # Model the receipt transaction for a different result while the
        # launch transaction has released its lock to read GitHub.
        with registry.unlocked_read(), receiver.locked():
            receiver.parents[key].setdefault("progression_receipts", {})["0" * 64] = (
                True
            )
            receiver.save()

    popen = MagicMock()
    popen.return_value.wait.return_value = 0
    monkeypatch.setattr("runtime.context.ChildCommand.popen", popen)

    def execute(job: dict[str, Any]) -> int:
        runtime = runtime_type(Path(job["runner"]))
        runtime.launch_context = lambda: d.control.launch_admission(key, job_id)
        return cast(int, runtime.execute(job, 0))

    with monkeypatch.context() as inject:
        if boundary == "claim":
            original = d.control._validate_start

            def check_start(*args: Any) -> None:
                original(*args)
                concurrent_receipt()

            inject.setattr(d.control, "_validate_start", check_start)
            with pytest.raises(conflict):
                d.control.claim(key, job_id)
        else:
            claimed = d.control.claim(key, job_id)
            assert claimed is not None
            inject.setattr(
                admission, "require_repair_labels", lambda *_: concurrent_receipt()
            )
            with pytest.raises(conflict):
                execute(claimed)
    popen.assert_not_called()
    after = d.row()
    deferred = after["dispatch"]["jobs"][job_id]
    assert (after["session"], after["generation"]) == (
        row["session"],
        row["generation"],
    )
    assert after["progression_receipts"] == {"0" * 64: True}
    assert deferred["phase"] == "reserved" and deferred["worker"] is None
    assert deferred["registry_retries"] == 1
    assert backend.recover_repair(
        {}, {"worker": {"child": 10, "kind": "dispatcher"}}, {"id": "ci-registry"}
    ) == {"outcome": "running"}
    continued = d.control.claim(key, job_id)
    assert continued is not None
    assert continued["resume_from"] == reservation["resume_from"]
    assert continued["repair"] == reservation["repair"]
    assert execute(continued) == 0
    popen.assert_called_once()


def test_unstarted_repair_keeps_previous_result_usable(
    registered_repair: tuple[DispatchHarness, Any],
) -> None:
    d, runtime_type = registered_repair
    development = importlib.import_module("parent.development")
    delegation = importlib.import_module("parent.delegation")
    progression_workers = importlib.import_module("lib.ops_review.progression_workers")
    pr = d.h.gh.prs[0]
    d.h.gh.prs.append(
        {**pr, "number": 41, "state": "closed", "merged_at": "2026-10-22"}
    )
    d.h.gh.issues[10].update(state="closed", state_reason="completed")
    with d.h.store.snapshot():
        session = d.control._session("o/r#1", d.row())
    original = development.inspect_worker(session, 10)
    result_id = original["worker_result_id"]
    cancelled_id = d.control.start_repair(1, "pipeline-1", "ignored", "Fix regression")
    claimed = d.control.claim("o/r#1", cancelled_id)
    assert claimed is not None
    pr["labels"].append({"name": "needs-human"})
    runtime = runtime_type(Path(claimed["runner"]))
    runtime.launch_context = lambda: d.control.launch_admission("o/r#1", cancelled_id)
    with pytest.raises(ValueError, match="needs-human"):
        runtime.execute(claimed, 0)
    pr["labels"].clear()

    before = d.row()
    diagnosis = development.inspect_worker(session, 10)
    assert diagnosis["job_id"] == cancelled_id and diagnosis["cancelled_before_start"]
    assert "needs-human" in diagnosis["reason"]
    assert diagnosis["resume_source_job_id"] == original["job_id"]
    assert diagnosis["worker_result_id"] == result_id
    creator = before["dispatch"]["jobs"][original["job_id"]]
    source = str(Path(creator["directory"]) / "runtime")
    with d.h.store.locked():
        delegation.prepare_continuation(
            session,
            {
                "resume": True,
                "replace_session": False,
                "child": 10,
                "result_id": result_id,
                "plan_action": None,
            },
        )
        assert progression_workers.source(session, 10)["directory"] == source
    assert d.row() == before

    resumed = d.control.start_repair(1, "pipeline-1", "retry", "Fix regression")
    claimed = d.control.claim("o/r#1", resumed)
    assert claimed is not None and claimed["resume_from"] == source


def test_cancelled_resume_reservation_reuses_original_session(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    d.accepted()
    original = d.job()
    d.runtime(original)
    d.control.reconcile()
    for _ in range(2):
        d.control.resume(1, "CI完了")
        d.control.reconcile()
        reserved = d.job()
        assert reserved["resume_from"] == str(Path(original["directory"]) / "runtime")
        d.control.reconcile(stop=True, parent=1)
        cancelled = d.job()
        assert cancelled["phase"] == "ended"
        assert cancelled["cancelled_before_start"] is True
        assert not (Path(cancelled["directory"]) / "runtime/result.json").exists()
        assert d.row()["dispatch"]["phase"] == "stopped"
    d.control.resume(1, "停止解除")
    d.control.reconcile()
    resumed = d.job()
    assert resumed["id"] not in {original["id"], cancelled["id"]}
    assert resumed["resume_from"] == str(Path(original["directory"]) / "runtime")
    assert d.row()["session"] == "claude:fixture-session"


@pytest.mark.parametrize("evidence", ["runtime", "worker", "runner.stdout"])
def test_cancelled_resume_with_launch_evidence_never_guesses_a_session(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, evidence: str
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    d.accepted()
    d.runtime(d.job())
    d.control.reconcile()
    d.control.resume(1, "CI完了")
    d.control.reconcile()
    d.control.reconcile(stop=True, parent=1)
    row = d.row()
    cancelled = d.job(row)
    if evidence == "runtime":
        (Path(cancelled["directory"]) / evidence).mkdir()
    elif evidence == "worker":
        cancelled["worker"] = importlib.import_module(
            "dispatcher.runtime"
        ).process_identity(os.getpid())
        d.update(row)
    else:
        (Path(cancelled["directory"]) / evidence).touch()
    before = d.row()
    with pytest.raises(ValueError, match="launch evidence"):
        d.control.resume(1, "再開元を推測してはいけない")
    assert d.row() == before


def wait_until(predicate: Any, timeout: float = 12) -> None:
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(0.03)
    raise AssertionError("fixture did not reach the expected state")


def test_real_runner_worker_claim_stop_and_same_session_resume(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    for name in ("claude", "codex"):
        fake = d.h.root / "bin" / name
        shutil.copyfile(Path(__file__).with_name("fake_dispatch_cli.py"), fake)
        fake.chmod(0o700)
    monkeypatch.setenv("FAKE_DISPATCH_CALLS", str(d.h.root / "runtime-calls.jsonl"))
    monkeypatch.setenv("FAKE_DISPATCH_HOLD", "1")
    monkeypatch.setenv("CODEX_HOME", str(d.h.root / "codex-home"))
    d.publish_github(monkeypatch)
    job = d.job()
    directory = Path(job["directory"])
    runtime = importlib.import_module("dispatcher.runtime").Runtime(Path(job["runner"]))
    # Duplicate launchers race, but only one claims and starts a real wrapper.
    runtime.spawn(
        d.h.store.directory,
        "o/r#1",
        job["id"],
        directory,
        schedule_dir=d.schedule.directory,
    )
    runtime.spawn(
        d.h.store.directory,
        "o/r#1",
        job["id"],
        directory,
        schedule_dir=d.schedule.directory,
    )

    def initialized() -> bool:
        path = directory / "runtime/result.json"
        return path.exists() and bool(
            json.loads(path.read_text())["runtime"]["session_id"]
        )

    try:
        wait_until(initialized)
        record = json.loads((directory / "runtime/result.json").read_text())
        env = {
            "CLAUDE_CODE_SESSION_ID": record["runtime"]["session_id"],
            "AGENT_RUNTIME_RUN_DIR": str(directory / "runtime"),
            "AGENT_RUNTIME_TASK_ID": job["task_id"],
        }
        d.control.accept(json.loads((directory / "input.json").read_text()), env)
        (directory / "release").touch()

        def waiting() -> bool:
            d.control.reconcile()
            return bool(d.row()["dispatch"]["phase"] == "waiting")

        wait_until(waiting)
        first_identity = d.row()["session"]
        d.control.resume(1, "CI event")
        d.control.reconcile()
        cancelled = d.job()
        d.control.reconcile(stop=True, parent=1)
        assert d.job()["cancelled_before_start"] is True
        assert not (Path(cancelled["directory"]) / "runtime/result.json").exists()
        d.control.resume(1, "resume after cancelling the unstarted turn")
        d.control.reconcile()
        resumed = d.job()
        d.control.launch_reserved()
        wait_until(
            lambda: (
                (Path(resumed["directory"]) / "runtime/result.json").exists()
                and len((d.h.root / "runtime-calls.jsonl").read_text().splitlines())
                == 2
            )
        )
        d.control.reconcile(stop=True)
        wait_until(
            lambda: (
                not runtime.inspect(Path(resumed["directory"]) / "runtime")["summary"][
                    "runner_alive"
                ]
            )
        )
        d.control.reconcile()
        assert d.row()["session"] == first_identity
        calls = [
            json.loads(line)
            for line in (d.h.root / "runtime-calls.jsonl").read_text().splitlines()
        ]
        assert len(calls) == 2
        assert "--resume" in calls[1]["args"]
        assert (
            calls[1]["args"][calls[1]["args"].index("--model") + 1] == "claude-opus-5-5"
        )
    finally:
        d.control.reconcile(stop=True)


def _stop_service_cgroup(scopes: Path) -> list[int]:
    """Kill launches still waiting for their scope, as stopping the service does."""
    killed = []
    for marker in scopes.glob("*.pending"):
        pid = int(marker.read_text())
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
    return killed


@pytest.mark.parametrize("registration", ["delayed", "failed"])
def test_reservation_starts_once_across_a_handover_during_scope_registration(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    registration: str,
) -> None:
    d.prepare()
    d.control.assign()
    for name in ("claude", "codex"):
        fake = d.h.root / "bin" / name
        shutil.copyfile(Path(__file__).with_name("fake_dispatch_cli.py"), fake)
        fake.chmod(0o700)
    calls = d.h.root / "runtime-calls.jsonl"
    monkeypatch.setenv("FAKE_DISPATCH_CALLS", str(calls))
    monkeypatch.setenv("FAKE_DISPATCH_HOLD", "1")
    monkeypatch.setenv("CODEX_HOME", str(d.h.root / "codex-home"))
    d.publish_github(monkeypatch)
    scopes = Path(os.environ["FAKE_SYSTEMD_SCOPES"])
    job = d.job()
    directory = Path(job["directory"])
    if registration == "delayed":
        monkeypatch.setenv("FAKE_SYSTEMD_SCOPE_DELAY", "1.5")
    else:
        failures = d.h.root / "scope-failures"
        failures.write_text("1")
        monkeypatch.setenv("FAKE_SYSTEMD_SCOPE_FAILURES", str(failures))

    def initialized() -> bool:
        path = directory / "runtime/result.json"
        return path.exists() and bool(
            json.loads(path.read_text())["runtime"]["session_id"]
        )

    try:
        started = time.monotonic()
        d.control.launch_reserved()
        if registration == "delayed":
            # The old supervisor returned only once the scope held the worker.
            assert time.monotonic() - started >= 1.5
        else:
            assert d.job()["phase"] == "reserved"
            assert f"worker launch {job['id']} exited with status 1" in (
                capsys.readouterr().err
            )
            assert "failed" in (directory / "worker.log").read_text()
        # The old generation's service stops: nothing it launched is lost.
        assert _stop_service_cgroup(scopes) == []
        monkeypatch.delenv("FAKE_SYSTEMD_SCOPE_DELAY", raising=False)
        successor = d.mod.Supervisor(d.h.gh, d.h.store, d.schedule)
        successor.launch_reserved()
        wait_until(initialized)
        run_id = json.loads((directory / "runtime/result.json").read_text())["run_id"]
        record = json.loads((directory / "runtime/result.json").read_text())
        env = {
            "CLAUDE_CODE_SESSION_ID": record["runtime"]["session_id"],
            "AGENT_RUNTIME_RUN_DIR": str(directory / "runtime"),
            "AGENT_RUNTIME_TASK_ID": job["task_id"],
        }
        successor.accept(json.loads((directory / "input.json").read_text()), env)
        (directory / "release").touch()

        def waiting() -> bool:
            successor.reconcile()
            return bool(d.row()["dispatch"]["phase"] == "waiting")

        wait_until(waiting)
        finished = json.loads((directory / "runtime/result.json").read_text())
        assert finished["run_id"] == run_id
        assert finished["result"] == "completed"
        assert d.row()["dispatch"]["jobs"][job["id"]]["runtime_run_id"] == run_id
        assert len(calls.read_text().splitlines()) == 1
    finally:
        d.control.reconcile(stop=True)


def test_real_implementation_slots_and_sol_astra_wiring(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare_family(10, 11)
    d.control.assign()
    for name in ("claude", "codex"):
        fake = d.h.root / "bin" / name
        shutil.copyfile(Path(__file__).with_name("fake_dispatch_cli.py"), fake)
        fake.chmod(0o700)
    monkeypatch.setenv("FAKE_DISPATCH_CALLS", str(d.h.root / "runtime-calls.jsonl"))
    monkeypatch.setenv("FAKE_DISPATCH_HOLD", "1")
    monkeypatch.setenv("CODEX_HOME", str(d.h.root / "codex-home"))
    d.publish_github(monkeypatch)
    parent = d.job()
    d.control.launch_reserved()

    def initialized(job: dict[str, Any]) -> bool:
        path = Path(job["directory"]) / "runtime/result.json"
        return path.exists() and bool(
            json.loads(path.read_text())["runtime"]["session_id"]
        )

    try:
        wait_until(lambda: initialized(parent))
        record = json.loads(
            (Path(parent["directory"]) / "runtime/result.json").read_text()
        )
        env = {
            "CLAUDE_CODE_SESSION_ID": record["runtime"]["session_id"],
            "AGENT_RUNTIME_RUN_DIR": str(Path(parent["directory"]) / "runtime"),
            "AGENT_RUNTIME_TASK_ID": parent["task_id"],
        }
        d.control.accept(
            json.loads((Path(parent["directory"]) / "input.json").read_text()), env
        )
        row = d.row()
        for child in (10, 11):
            row["tasks"][str(child)] = d.child_task(child, str(child))
        d.update(row)
        jobs = [
            d.control.start_child(1, 10, "10", "implementation", env),
            d.control.start_child(
                1, 11, "11", "implementation", env, WORKER_DEFAULT_MODEL
            ),
        ]
        d.control.launch_reserved()
        wait_until(
            lambda: all(initialized(d.row()["dispatch"]["jobs"][j]) for j in jobs),
            timeout=30,
        )
        row = d.row()
        row["tasks"]["12"] = {**row["tasks"]["10"], "delegation_id": "12"}
        d.update(row)
        with pytest.raises(ValueError, match="runtime limit"):
            d.control.start_child(1, 12, "12", "too many", env)
        assert len((d.h.root / "runtime-calls.jsonl").read_text().splitlines()) == 3
        d.control.reconcile(stop=True)
        wait_until(
            lambda: (
                not any(
                    d.mod.alive(j["worker"])
                    for j in d.row()["dispatch"]["jobs"].values()
                )
            )
        )
        d.control.reconcile()
        selected = []
        for job_id in jobs:
            job = d.row()["dispatch"]["jobs"][job_id]
            evidence = json.loads(
                (Path(job["directory"]) / "runtime/result.json").read_text()
            )
            selected.append(evidence["contract"]["settings"]["selected"]["model"])
            assert evidence["contract"]["settings"]["selected"]["effort"] == "max"
            assert evidence["cleanup_complete"] is True
            assert job["phase"] == "ended"
        assert selected == [WORKER_DEFAULT_MODEL, WORKER_DEFAULT_MODEL]
    finally:
        d.control.reconcile(stop=True)
        wait_until(
            lambda: (
                not any(
                    d.mod.alive(j["worker"])
                    for j in d.row()["dispatch"]["jobs"].values()
                )
            )
        )


def test_installer_disabled_install_and_main_source_only(tmp_path: Path) -> None:
    repo = tmp_path / "checkout"
    source = repo / ".agents/ops"
    shutil.copytree(ROOT / ".agents/ops", source)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "systemctl"
    fake.write_text('#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$FAKE_SYSTEMCTL_LOG"\n')
    fake.chmod(0o700)
    log = tmp_path / "systemctl.log"
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "FAKE_SYSTEMCTL_LOG": str(log),
    }
    install = subprocess.run(
        [str(source / "install_units.sh")], env=env, capture_output=True, text=True
    )
    assert install.returncode == 0, install.stderr
    assert log.read_text().splitlines() == ["--user daemon-reload"]
    unit = tmp_path / "config/systemd/user/tennis-lab-dispatch-judgement.timer"
    assert unit.is_symlink() and unit.resolve().is_relative_to(repo)
    enabled = subprocess.run(
        [str(source / "install_units.sh"), "--enable"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert enabled.returncode == 2
    assert "spin ops on <target>" in enabled.stderr
    assert log.read_text().splitlines() == ["--user daemon-reload"]
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    linked = tmp_path / "linked-worktree"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(linked)],
        check=True,
    )
    shutil.copytree(source, linked / ".agents/ops")
    refusal = subprocess.run(
        [str(linked / ".agents/ops/install_units.sh"), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert refusal.returncode == 2 and "linked worktree" in refusal.stderr


def dispatcher_cli(
    repo: Path, schedule: Path, parent: Path, *args: str
) -> subprocess.CompletedProcess[str]:
    command = dev_command(
        "dispatcher-dispatch",
        "--state-dir",
        str(schedule),
        "--parent-state-dir",
        str(parent),
        *args,
    )
    return subprocess.run(
        command, cwd=repo, capture_output=True, text=True, check=False
    )


def test_cli_disabled_setup_configuration_and_diagnostics(d: DispatchHarness) -> None:
    schedule = d.h.root / "cli-schedule"
    parent = d.h.root / "cli-registry"

    def cli(*args: str) -> subprocess.CompletedProcess[str]:
        return dispatcher_cli(d.h.work, schedule, parent, *args)

    initial = cli(
        "init",
        "--repo",
        "o/r",
        "--cwd",
        str(d.h.work),
        "--now",
        "2026-10-22T07:00:00+09:00",
    )
    assert initial.returncode == 0, initial.stderr
    assert json.loads(initial.stdout)["enabled"] is False
    assert json.loads((parent / "registry.json").read_text())["parents"] == {}
    assert (
        json.loads(cli("run", "--now", "2026-10-22T08:00:00+09:00").stdout)["result"]
        == "disabled"
    )
    assert cli("configure", "--max-parents", "2", "--max-children", "3").returncode == 0
    state = json.loads(cli("status").stdout)
    assert state["max_development_parents"] == 2
    assert state["default_max_implementation_children"] == 3
    assert cli("enable").returncode == 0
    temporary = schedule / "schedule.json.tmp"
    temporary.write_text('{"interrupted":')
    schedule_path = schedule / "schedule.json"
    previous_inode = schedule_path.stat().st_ino
    supervised = cli("supervise", "--once")
    assert supervised.returncode == 0, supervised.stderr
    assert json.loads(supervised.stdout)["result"] == "supervise"
    assert schedule_path.stat().st_ino != previous_inode
    assert temporary.read_text() == '{"interrupted":'
    assert cli("disable").returncode == 0
    error = cli("configure", "--max-parents", "0", "--max-children", "3")
    assert error.returncode == 2
    assert "positive integers" in error.stderr
    assert str(schedule) not in error.stdout
    before = (schedule / "schedule.json").read_bytes()
    (parent / "registry.json").unlink()
    for command in (("status",), ("enable",), ("supervise", "--once"), ("shutdown",)):
        error = cli(*command)
        assert error.returncode == 2
        assert "registry" in error.stderr and "README" in error.stderr
        assert not (parent / "registry.json").exists()
        assert (schedule / "schedule.json").read_bytes() == before


@pytest.mark.parametrize("entry", ["schedule.json", "schedule.json.tmp"])
def test_supervisor_journal_identifies_unsafe_state_without_private_values(
    d: DispatchHarness, entry: str
) -> None:
    path = d.schedule.directory / entry
    target = d.h.root / "private-link-target.json"
    content = d.schedule.path.read_bytes().replace(b'"o/r"', b'"private/session"')
    target.write_bytes(content)
    path.unlink(missing_ok=True)
    path.symlink_to(target)

    result = dispatcher_cli(
        d.h.work, d.schedule.directory, d.h.store.directory, "supervise", "--once"
    )

    assert result.returncode == 2
    failure = json.loads(result.stdout)
    assert failure["result"] == "failed"
    assert failure["reason"] == "symlink"
    assert failure["state_path"] == f"dispatcher/{entry}"
    assert "symbolic link" in result.stderr
    assert "spin ops off dispatcher" in failure["recovery"]
    assert "inspect" in failure["recovery"].lower()
    journal = result.stdout + result.stderr
    for private in (str(d.h.root), target.name, "private/session"):
        assert private not in journal
    assert path.is_symlink()
    assert target.read_bytes() == content


def test_scheduled_judgement_refuses_symlinked_judgements_directory(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = d.schedule.directory / "judgements"
    target = d.h.root / "private-judgements"
    target.mkdir(mode=0o700)
    directory.symlink_to(target, target_is_directory=True)
    before = d.schedule.path.read_bytes()
    d.h.response(decision(1))
    d.publish_github(monkeypatch)

    result = dispatcher_cli(
        d.h.work, d.schedule.directory, d.h.store.directory, "run", "--explicit"
    )

    assert result.returncode == 2
    failure = json.loads(result.stdout)
    assert failure["reason"] == "symlink" and "judgements" in failure["state_path"]
    assert str(target) not in result.stdout + result.stderr
    assert directory.is_symlink() and list(target.iterdir()) == []
    assert d.schedule.path.read_bytes() == before
    assert not d.h.calls.exists()


@pytest.mark.parametrize("fault", ["checkout", "candidate"])
def test_supervisor_journal_redacts_invalid_checkout_and_candidate_values(
    d: DispatchHarness, fault: str
) -> None:
    private = str(d.h.root / "private-location")
    state = d.schedule.read()
    if fault == "checkout":
        state["config"]["cwd"] = private
        reason = "checkout_unavailable"
    else:
        state["runs"].append(
            {
                "id": "fixture",
                "slot": state["cursor"],
                "phase": "recorded",
                "explicit": False,
                "controller": None,
                "directory": private,
                "diagnostic": None,
                "candidates": {"1": private},
            }
        )
        reason = "invalid_schedule"
    d.schedule.write(state)
    before = d.schedule.path.read_bytes()

    result = dispatcher_cli(
        d.h.work, d.schedule.directory, d.h.store.directory, "supervise", "--once"
    )

    assert result.returncode == 2
    failure = json.loads(result.stdout)
    assert failure["reason"] == reason
    assert (
        failure["diagnostic"] in result.stderr and failure["recovery"] in result.stderr
    )
    for output in (result.stdout, result.stderr):
        assert str(d.h.root) not in output and "Traceback" not in output
    assert d.schedule.path.read_bytes() == before


@pytest.mark.parametrize("fault", ["json", "format", "mismatch"])
def test_supervisor_journal_identifies_corrupt_registry(
    d: DispatchHarness, fault: str
) -> None:
    store = d.h.store
    secret = "private-registry-record"
    path = store.path
    if fault == "json":
        path.write_text(f'{{"version":1,"parents":{{"{secret}":')
    elif fault == "format":
        path.write_text(json.dumps({"version": 1, "parents": {secret: []}}))
    else:
        with store.locked():
            store.parents["o/r#1"] = {
                "session": "claude:original",
                "status": "active",
                "generation": 1,
                "tasks": {},
                "reviews": [],
            }
            store.save()
            store.migrate()
        digest = importlib.import_module("parent.policy").digest
        path = store.directory / "parents" / (digest("o/r#1") + ".json")
        row = json.loads(path.read_text())
        row["session"] = secret
        path.write_text(json.dumps(row))
    before = path.read_bytes()

    result = dispatcher_cli(
        d.h.work, d.schedule.directory, store.directory, "supervise", "--once"
    )

    assert result.returncode == 2
    failure = json.loads(result.stdout)
    assert failure["reason"] == f"registry_{fault}"
    assert failure["state_path"] == "parent-sessions/registry.json"
    assert "README" in failure["recovery"] and "backup" in failure["recovery"]
    assert (
        failure["diagnostic"] in result.stderr and failure["recovery"] in result.stderr
    )
    for output in (result.stdout, result.stderr):
        assert secret not in output and str(d.h.root) not in output
        assert "Traceback" not in output
    assert path.read_bytes() == before


def test_dispatcher_cli_reports_disk_full_and_preserves_state(
    d: DispatchHarness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = importlib.import_module("dispatcher.cli_impl")
    before = d.schedule.path.read_bytes()
    leftover = d.schedule.path.with_suffix(".json.tmp")
    leftover.write_text("earlier interrupted write")
    entries = set(d.schedule.directory.iterdir())

    def fail_sync(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "private session ID", str(d.h.root / "secret"))

    args = [
        "--state-dir",
        str(d.schedule.directory),
        "--parent-state-dir",
        str(d.h.store.directory),
        "disable",
    ]
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_sync)
        assert cli.main(args) == 2

    capture = capsys.readouterr()
    failure = json.loads(capture.out)
    assert failure["result"] == "failed"
    assert failure["reason"] == "write_failed"
    assert failure["state_path"] == "dispatcher/schedule.json"
    assert "ENOSPC" in capture.err and "free space" in failure["recovery"].lower()
    for private in (str(d.h.root), "private session ID"):
        assert private not in capture.out + capture.err
    assert d.schedule.path.read_bytes() == before
    assert set(d.schedule.directory.iterdir()) == entries
    assert leftover.read_text() == "earlier interrupted write"
    assert cli.main(args) == 0
    assert d.schedule.read()["enabled"] is False


def _generation_launch(monkeypatch: pytest.MonkeyPatch, home: Path) -> str:
    """Run in-process as generation 000001 of a temporary runtime home."""
    own = "000001-" + "a" * 12
    (home / "generations").mkdir(parents=True)
    (home / "active").symlink_to(f"generations/{own}")
    monkeypatch.setenv("TL_RUNTIME_HOME", str(home))
    monkeypatch.setenv("TL_RUNTIME_GENERATION", own)
    monkeypatch.setenv("TL_RUNTIME_SOURCE_SHA", "a" * 40)
    return own


@pytest.mark.parametrize("handover", [True, False])
def test_supervisor_hands_over_between_cycles_but_normal_stop_shuts_down(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, handover: bool
) -> None:
    cli = importlib.import_module("dispatcher.cli_impl")
    handlers = {}
    calls: list[Any] = []
    monkeypatch.setattr(
        cli.signal, "signal", lambda signum, handler: handlers.update({signum: handler})
    )
    monkeypatch.setattr(
        cli.Supervisor, "reconcile", lambda self, **kw: calls.append(kw)
    )
    monkeypatch.setattr(cli.Supervisor, "assign", lambda self: calls.append("assign"))
    monkeypatch.setattr(
        cli.Supervisor, "launch_reserved", lambda self: calls.append("launch")
    )
    home = d.h.root / "runtime"
    _generation_launch(monkeypatch, home)
    before = d.state()["enabled"]

    def idle(_seconds: float) -> None:
        if handover:
            # A newer generation became active while this cycle ran.
            (home / "next").symlink_to("generations/000002-" + "b" * 12)
            (home / "next").replace(home / "active")
        else:
            handlers[cli.signal.SIGTERM](cli.signal.SIGTERM, None)

    monkeypatch.setattr(cli.time, "sleep", idle)
    args = cli.parser().parse_args(
        [
            "--state-dir",
            str(d.schedule.directory),
            "--parent-state-dir",
            str(d.h.store.directory),
            "supervise",
        ]
    )
    result = cli.execute(args)["result"]
    if handover:
        # The second cycle reconciles, then leaves before assigning or
        # launching; running workers live in their own scopes.
        assert result == "handover"
        assert calls == [{}, "assign", "launch", {}]
        assert d.state()["enabled"] == before
    else:
        assert result == "supervise"
        assert calls == [{}, "assign", "launch", {"stop": True}]
    assert cli.signal.SIGHUP not in handlers


def test_supervisor_lock_keeps_a_single_owner_across_a_handover(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = importlib.import_module("dispatcher.cli_impl")
    calls: list[Any] = []
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        cli.Supervisor, "reconcile", lambda self, **kw: calls.append(kw)
    )
    args = cli.parser().parse_args(
        [
            "--state-dir",
            str(d.schedule.directory),
            "--parent-state-dir",
            str(d.h.store.directory),
            "supervise",
            "--once",
        ]
    )
    # The old supervisor still holds the lock while it drains.
    with cli.gate(d.schedule.directory / "supervisor.lock") as fd:
        assert fd is not None
        assert cli.execute(args) == {"result": "busy"}
    assert calls == []


def test_stop_during_popen_stops_launcher_before_runtime_record(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    module = importlib.import_module("dispatcher.runtime")
    runner = d.h.root / "fake-launcher"
    runner.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    runner.chmod(0o700)
    runtime = module.Runtime(runner)
    original = subprocess.Popen
    processes: list[subprocess.Popen[bytes]] = []

    def launch(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc: subprocess.Popen[bytes] = original(*args, **kwargs)
        processes.append(proc)
        # Deliver the worker's signal after fork but before the Popen object
        # has been assigned to Runtime.launcher.
        runtime.request_stop()
        return proc

    monkeypatch.setattr(module.subprocess, "Popen", launch)
    job = d.job()
    with module.gate(Path(job["directory"]) / "lifetime.lock") as fd:
        status = runtime.execute(job, fd)
        assert status in {-15, 143}
        assert runtime.execute(job, fd) == 143
    assert len(processes) == 1
    assert processes[0].poll() is not None
    assert not (Path(job["directory"]) / "runtime/result.json").exists()


def test_bootstrap_schema_paths_and_limits_are_bound_to_saved_reservation(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    row = d.row()
    job = d.job(row)
    job["phase"] = "starting"
    d.update(row)
    d.runtime(job, live=True)
    env = {
        "CLAUDE_CODE_SESSION_ID": "fixture-session",
        "AGENT_RUNTIME_RUN_DIR": str(Path(job["directory"]) / "runtime"),
        "AGENT_RUNTIME_TASK_ID": job["task_id"],
    }
    inputs = json.loads((Path(job["directory"]) / "input.json").read_text())
    before = d.row()
    for key, value in (
        ("human_confirmation", "not granted"),
        ("schema_version", True),
        ("parent_state_dir", str(d.h.root / "other-registry")),
        ("dispatcher_state_dir", str(d.h.root / "other-schedule")),
        ("runtime_dir", str(d.h.root / "other-runtime")),
        ("max_implementation_children", 999),
    ):
        with pytest.raises(ValueError, match="bootstrap"):
            d.control.accept({**inputs, key: value}, env)
        assert d.row() == before
    assert d.control.accept(inputs, env)["accepted"] is True


def test_invalid_child_worktree_never_defaults_to_parent_checkout(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_runtime(d, monkeypatch)
    d.prepare()
    d.control.assign()
    env = d.accepted()
    initial = d.row()
    task = {
        "delegated": True,
        "delegation_id": "d1",
        "agent": "codex",
        "authorization": initial["dispatch"]["authorization"],
        "worktree": str(d.h.work),
        "branch": "test",
    }
    for missing in ("worktree", "branch"):
        row = copy.deepcopy(initial)
        row["tasks"]["10"] = {k: v for k, v in task.items() if k != missing}
        d.update(row)
        with pytest.raises(ValueError, match="delegated"):
            d.control.start_child(1, 10, "d1", "task", env)
        assert d.row() == row
    row = copy.deepcopy(initial)
    row["tasks"]["10"] = {**task, "worktree": "relative-checkout"}
    d.update(row)
    with pytest.raises(ValueError, match="absolute"):
        d.control.start_child(1, 10, "d1", "task", env)
    assert d.row() == row


@pytest.mark.parametrize("operation", ["judgement", "claim"])
def test_real_github_and_git_release_registry(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    from tests.support.agents_ops.registry_io import (
        instrument,
        observations,
        probe_code,
    )

    d.prepare()
    if operation == "claim":
        d.control.assign()
    d.publish_github(monkeypatch)
    lock = d.h.store.directory / "registry.lock"
    gh_output, git_output = d.h.root / "gh-probes.jsonl", d.h.root / "git-probes.jsonl"
    instrument(d.h.root / "bin/gh", lock, gh_output)
    real_git = shutil.which("git")
    assert real_git
    wrapper = d.h.root / "bin/git"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        + probe_code(lock, git_output)
        + f"\nimport sys\n_os.execv({real_git!r}, [{real_git!r}, *sys.argv[1:]])\n"
    )
    wrapper.chmod(0o700)
    gh = importlib.import_module("parent.github").GitHub("o/r", store=d.h.store)
    if operation == "claim":
        control = d.mod.Supervisor(gh, d.h.store, d.schedule)
        assert control.claim("o/r#1", d.job()["id"])["phase"] == "starting"
    else:
        d.h.response(decision(1))
        result = d.h.mod.run(
            gh, d.h.store, d.h.work, d.h.root / "new-judgement", runner=d.h.fake_runner
        )
        assert result["result"] == "preview", result
    assert len(observations(gh_output)) > 10
    assert len(observations(git_output)) >= 3


@pytest.mark.parametrize(
    "operation", ["supervise", "stop", "due", "recover", "stop-judgement"]
)
def test_runner_waits_release_registry(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    from tests.support.agents_ops.registry_io import observations, status_runner

    d.prepare()
    output = d.h.root / "runner-probes.jsonl"
    runner = status_runner(
        d.h.root / "status-runner", d.h.store.directory / "registry.lock", output
    )
    if operation in {"supervise", "stop"}:
        d.control.assign()
        fixture_runtime(d, monkeypatch)
        d.accepted()
        row = d.row()
        job = d.job(row)
        job["runner"] = str(runner)
        d.runtime(job)
        d.update(row)
        monkeypatch.setattr(
            d.mod, "Runtime", importlib.import_module("dispatcher.runtime").Runtime
        )
        d.control.reconcile(stop=operation == "stop")
        assert d.job()["phase"] == "ended"
    else:
        with d.h.store.locked():
            state = d.schedule.read()
            state["config"]["runner"] = str(runner)
            state["active"] = state["runs"][0]["id"]
            state["runs"][0].update(controller=None, phase="recovery_required")
            d.schedule.write(state)
        if operation == "due":
            assert d.run()["result"] == "not_due"
        elif operation == "recover":
            d.service.recover_judgement(
                d.h.store, d.schedule, "fixture cleanup verified"
            )
        else:
            d.service.stop_judgement(d.h.store, d.schedule)
        if operation == "stop-judgement":
            assert d.state()["active"] is not None and d.state()["enabled"] is False
        else:
            assert d.state()["active"] is None
    observations(output)


@pytest.mark.parametrize("change", ["disable", "configure", "owner", "capacity"])
def test_admission_preserves_concurrent_schedule_and_owners(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    conflict = importlib.import_module("parent.state").RegistryConflict
    d.prepare(1, 2) if change == "capacity" else d.prepare()
    d.control.assign()
    if change == "capacity":
        with d.h.store.locked():
            state = d.schedule.read()
            state["config"]["max_parents"] = 2
            d.schedule.write(state)
    d.publish_github(monkeypatch)
    gh_class = importlib.import_module("parent.github").GitHub
    base = importlib.import_module("issues.cli").GitHub
    original = base.get
    mutated = False

    def get(client: Any, endpoint: str, **kwargs: Any) -> Any:
        nonlocal mutated
        if not mutated:
            mutated = True
            script = """
import copy, sys
from pathlib import Path
from parent.state import Store
from dispatcher.schedule import Schedule
store, schedule = Store(Path(sys.argv[1])), Schedule(Path(sys.argv[2]))
with store.locked():
    change = sys.argv[3]
    if change in {"disable", "configure"}:
        state = schedule.read()
        if change == "disable": state["enabled"] = False
        else: state["config"]["max_children"] = 7
        schedule.write(state)
    elif change == "owner":
        store.parents["o/r#1"]["session"] = "claude:new-owner"
        store.parents["o/r#1"]["generation"] += 1
        store.save()
    else:
        row = copy.deepcopy(store.parents["o/r#1"])
        row["session"] = row["dispatch"]["session"] = "claude:capacity-owner"
        store.parents["o/r#99"] = row
        store.save()
"""
            peer = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    str(d.h.store.directory),
                    str(d.schedule.directory),
                    change,
                ],
                env={**os.environ, "PYTHONPATH": str(ROOT / ".agents/ops")},
                capture_output=True,
                text=True,
                timeout=5,
            )
            assert peer.returncode == 0, peer.stderr
        return original(client, endpoint, **kwargs)

    monkeypatch.setattr(base, "get", get)
    control = d.mod.Supervisor(gh_class("o/r", store=d.h.store), d.h.store, d.schedule)
    with pytest.raises(conflict):
        control.assign() if change == "capacity" else control.claim(
            "o/r#1", d.job()["id"]
        )
    assert mutated
    if change == "disable":
        assert d.state()["enabled"] is False
    elif change == "configure":
        assert d.state()["config"]["max_children"] == 7
    elif change == "owner":
        assert d.row()["session"] == "claude:new-owner"
    else:
        assert d.row(99)["session"] == "claude:capacity-owner"
        with d.h.store.locked():
            assert "o/r#2" not in d.h.store.parents
    assert not (Path(d.job()["directory"]) / "runtime").exists()


@pytest.mark.parametrize("change", ["run", "file", "delegation"])
def test_runner_observation_rejects_replaced_identity(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    d.prepare_family(10)
    d.control.assign()
    fixture_runtime(d, monkeypatch)
    d.accepted()
    row = d.row()
    row["tasks"]["10"] = d.child_task(10, "original-delegation")
    d.update(row)
    # Observe the accepted parent; replacing its run is as unsafe as replacing
    # the delegation on an implementation job.
    if change == "delegation":
        with d.h.store.locked():
            row = d.h.store.parents["o/r#1"]
            job = copy.deepcopy(d.job(row))
            job.update(
                id="implementation",
                role="implementation",
                child=10,
                delegation_id="original-delegation",
            )
            row["dispatch"]["jobs"][job["id"]] = job
            d.h.store.save()
        d.runtime(job)
    else:
        job = d.job()
        d.runtime(job)
    original = FixtureRuntime.inspect

    def inspect(runtime: Any, directory: Path, *, stop: bool = False) -> dict[str, Any]:
        proof = original(runtime, directory, stop=stop)
        if change == "run":
            proof["record"]["run_id"] = "replacement-run"
        elif change == "file":
            replaced = copy.deepcopy(proof["record"])
            replaced["run_id"] = "replacement-run"
            (directory / "result.json").write_text(json.dumps(replaced))
        else:
            peer = d.row()
            peer["tasks"]["10"]["delegation_id"] = "replacement-delegation"
            d.update(peer)
        return proof

    monkeypatch.setattr(FixtureRuntime, "inspect", inspect)
    with pytest.raises(ValueError, match="run changed|job/run/delegation"):
        d.control._observe_job("o/r#1", job["id"], stop=False)
    assert d.row()["dispatch"]["jobs"][job["id"]]["phase"] == "starting"
    if change == "delegation":
        assert d.row()["tasks"]["10"]["delegation_id"] == "replacement-delegation"
        assert not d.row()["tasks"]["10"].get("worker_ended")


def test_launch_admission_refreshes_second_authorization_in_same_transaction(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    d.publish_github(monkeypatch)
    gh = importlib.import_module("parent.github").GitHub("o/r", store=d.h.store)
    control = d.mod.Supervisor(gh, d.h.store, d.schedule)
    job_id = d.job()["id"]
    assert control.claim("o/r#1", job_id)
    remote = d.h.root / "github.json"
    execution = importlib.import_module("parent.execution")
    policy = importlib.import_module("parent.policy")
    primed = []
    original_require = importlib.import_module("parent.improvements").require

    def require(session: Any, **kwargs: Any) -> object:
        if not kwargs.get("fresh"):
            return original_require(session, **kwargs)
        primed.append(execution.authorization(session))
        state = json.loads(remote.read_text())
        rows = state["comments"].setdefault("1", [])
        rows.append(
            {
                "id": 99999,
                "user": {"login": "operator"},
                "body": policy.marker(
                    {
                        "parent": 1,
                        "event": "basis_revoked",
                        "generation": session.row["generation"],
                        "revision": 1,
                        "reason": "new remote instruction",
                    }
                ),
            }
        )
        remote.write_text(json.dumps(state))
        return None

    monkeypatch.setattr(
        importlib.import_module("parent.improvements"), "require", require
    )
    with (
        pytest.raises(ValueError, match="basis|revok|根拠|合意"),
        control.launch_admission("o/r#1", job_id),
    ):
        pytest.fail("revoked authorization reached Popen admission")
    assert len(primed) == 1
    assert d.job()["cancelled_before_start"] is True
    assert not (Path(d.job()["directory"]) / "runtime").exists()


def test_decision_capture_visits_only_changed_jobs_after_unlock(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.agents_ops.registry_io import probe

    d.prepare()
    d.control.assign()
    row = d.row()
    historical = copy.deepcopy(d.job(row))
    historical.update(id="historical", phase="ended", decision_capture=None)
    row["dispatch"]["jobs"]["historical"] = historical
    d.update(row)
    captured = []

    def saved_jobs(jobs: list[dict[str, Any]]) -> None:
        probe(d.h.store.directory / "registry.lock")
        captured.extend(jobs)

    monkeypatch.setattr(
        importlib.import_module("decision_logs.observations"), "saved_jobs", saved_jobs
    )
    with d.h.store.locked():
        current = d.h.store.parents["o/r#1"]["dispatch"]
        identifier = current["active_job"]
        current["jobs"][identifier]["diagnostic"] = "changed job only"
        d.h.store.save()
        assert captured == []
    assert [job["id"] for job in captured] == [identifier]
    with d.h.store.locked():
        d.h.store.save()
    assert len(captured) == 1


def test_failed_stop_retains_durable_intent_and_capacity(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    d.control.assign()
    fixture_runtime(d, monkeypatch)
    d.accepted()
    original = subprocess.run
    # The repository runner is launched as the agent-runtime entry.
    stop = [*dev_command("agent-runtime"), "stop"]

    def timeout(args: Any, **kwargs: Any) -> Any:
        if list(args[: len(stop)]) == stop:
            raise subprocess.TimeoutExpired(args, 60)
        return original(args, **kwargs)

    monkeypatch.setattr(
        d.mod, "Runtime", importlib.import_module("dispatcher.runtime").Runtime
    )
    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        d.control.reconcile(stop=True, parent=1)
    row = d.row()
    assert row["dispatch"]["phase"] == "stopped"
    assert d.job(row)["stop_requested"] is True
    assert d.job(row)["phase"] == "starting"
    assert d.mod.occupies(row)


def test_judgment_recovery_rechecks_runtime_identity_before_commit(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare()
    with d.h.store.locked():
        state = d.schedule.read()
        run = state["runs"][0]
        run.update(phase="recovery_required", controller=None)
        state["active"] = run["id"]
        d.schedule.write(state)
    runtime_class = importlib.import_module("dispatcher.runtime").Runtime

    class ReplacedRuntime(runtime_class):  # type: ignore[misc,valid-type]
        def inspect(self, directory: Path, *, stop: bool = False) -> dict[str, Any]:
            proof: dict[str, Any] = super().inspect(directory, stop=stop)
            replaced = copy.deepcopy(proof["record"])
            replaced["run_id"] = "a-new-runtime"
            (directory / "result.json").write_text(json.dumps(replaced))
            return proof

    monkeypatch.setattr(d.service, "Runtime", ReplacedRuntime)
    with pytest.raises(ValueError, match="runtime run changed"):
        d.service.recover_judgement(d.h.store, d.schedule, "fixture cleanup")
    assert d.state()["active"] == run["id"]
    assert d.state()["runs"][0]["phase"] == "recovery_required"


def test_finished_handoff_child_keeps_explicit_parent_stop(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    d.prepare_family(10)
    d.control.assign()
    fixture_runtime(d, monkeypatch)
    d.accepted()
    row = d.row()
    dispatch = row["dispatch"]
    dispatch["controller_mode"] = "handoff"
    row["tasks"]["10"] = d.child_task(10, "child-delegation")
    child = copy.deepcopy(d.job(row))
    directory = Path(child["directory"]) / "child"
    directory.mkdir()
    child.update(
        id="child-runtime",
        sequence=2,
        role="implementation",
        child=10,
        delegation_id="child-delegation",
        directory=str(directory),
        task_id=child["task_id"] + ":child:10",
    )
    child.pop("observation", None)
    dispatch["jobs"][child["id"]] = child
    d.update(row)
    d.runtime(child, live=True)
    d.control.reconcile(stop=True, parent=1)
    after = d.row()
    assert after["dispatch"]["jobs"][child["id"]]["phase"] == "ended"
    assert after["dispatch"]["phase"] == "stopped"


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_running_judgement_signal_reaps_runner_without_registry_lock(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, signum: int
) -> None:
    from tests.e2e.agents_ops.test_agent_runtime import process_alive
    from tests.support.agents_ops.registry_io import observations, probe_code

    d.prepare()
    d.publish_github(monkeypatch)
    ready = d.h.root / "judgement-ready.fifo"
    block = d.h.root / "judgement-block.fifo"
    os.mkfifo(ready)
    os.mkfifo(block)
    probes = d.h.root / "judgement-signal-locks.jsonl"
    runner = d.h.root / "bin/observed-runner"
    real_runner = d.h.mod.standard_runner()
    runner.write_text(
        f"#!{sys.executable}\n"
        + probe_code(d.h.store.directory / "registry.lock", probes)
        + f"\nimport sys\n_os.execv({str(real_runner)!r}, [{str(real_runner)!r}, *sys.argv[1:]])\n"
    )
    runner.chmod(0o700)
    with d.h.store.locked():
        state = d.schedule.read()
        state["config"].update(runner=str(runner), judgement_timeout=30)
        d.schedule.write(state)
    script = """
import json, sys
from pathlib import Path
from dispatcher.schedule import Schedule, local_time
from dispatcher.service import run_due
from dispatcher.state import DispatchStore
from parent.github import GitHub
schedule = Schedule(Path(sys.argv[2]))
store = DispatchStore(Path(sys.argv[1]), schedule)
print(json.dumps(run_due(GitHub('o/r', store=store), store, schedule,
    local_time('2026-10-22T08:00:00+09:00'), explicit=True)))
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / ".agents/ops"),
        "FAKE_JUDGEMENT_READY_FIFO": str(ready),
        "FAKE_JUDGEMENT_BLOCK_FIFO": str(block),
    }
    read_fd = os.open(ready, os.O_RDONLY | os.O_NONBLOCK)
    runtime_dir = None
    cli_pid = None
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(d.h.store.directory),
            str(d.schedule.directory),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as controller:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(read_fd, selectors.EVENT_READ)
                assert selector.select(20), "judgement CLI never became ready"
                started = json.loads(os.read(read_fd, 8192))
            runtime_dir = Path(started["runtime"])
            cli_pid = started["pid"]
            assert process_alive(cli_pid)
            controller.send_signal(signum)
            stdout, stderr = controller.communicate(timeout=20)
            assert controller.returncode == 0, stdout + stderr
            assert json.loads(stdout)["result"] == "failed", stdout + stderr
            record = json.loads((runtime_dir / "result.json").read_text())
            assert record["turn_end_reason"] == "stopped"
            assert record["cleanup_complete"] is True
            assert not record.get("runner_lost")
            assert not process_alive(record["runner"]["pid"])
            assert not process_alive(cli_pid)
            proof = d.service.Runtime(runner).inspect(runtime_dir)
            assert d.service.Runtime(runner).ended(proof)
            state = d.state()
            assert state["active"] is None
            assert state["runs"][-1]["phase"] == "failed"
            observations(probes)
        finally:
            os.close(read_fd)
            if runtime_dir is not None:
                subprocess.run(
                    [str(real_runner), "stop", "--run-dir", str(runtime_dir)],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
            if controller.poll() is None:
                controller.terminate()
                try:
                    controller.communicate(timeout=15)
                except subprocess.TimeoutExpired:
                    controller.kill()
                    controller.communicate(timeout=5)
            if cli_pid is not None and process_alive(cli_pid):
                os.kill(cli_pid, signal.SIGKILL)


def test_judgement_signal_before_launch_does_not_require_runtime_recovery(
    d: DispatchHarness,
) -> None:
    d.h.response(decision(1))

    def interrupt(endpoint: str) -> None:
        d.h.gh.on_get = None
        os.kill(os.getpid(), signal.SIGTERM)

    d.h.gh.on_get = interrupt
    assert d.run()["result"] == "failed"
    state = d.state()
    assert state["active"] is None
    assert state["runs"][-1]["phase"] == "failed"
    assert not d.h.calls.exists()


@pytest.mark.parametrize(
    "stage", ["accept", "finish_authorized", "finish_authorization"]
)
def test_run_replacement_during_final_github_check_is_not_applied(
    d: DispatchHarness, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from tests.support.agents_ops.registry_io import probe

    d.prepare()
    d.control.assign()
    fixture_runtime(d, monkeypatch)
    if stage == "accept":
        row = d.row()
        job = d.job(row)
        job["phase"] = "starting"
        d.update(row)
        d.runtime(job, live=True)
    else:
        d.accepted()
        row = d.row()
        job = d.job(row)
        d.runtime(job, state="completed")
        response = json.loads((Path(job["directory"]) / "runtime/final.md").read_text())
        with d.h.store.locked():
            current = d.h.store.parents["o/r#1"]
            auth = d.mod.authorization(d.control._session("o/r#1", current))
            current["completion"] = {"state": "completed", "finish_sha256": "f" * 64}
            current["development_result"] = {
                "completion_receipt": {
                    "job": job["id"],
                    "generation": current["generation"],
                    "authorization": auth,
                    "response_sha256": importlib.import_module("parent.policy").digest(
                        response
                    ),
                    "finish_sha256": "f" * 64,
                }
            }
            d.h.store.save()
    d.publish_github(monkeypatch)
    gh_class = importlib.import_module("parent.github").GitHub
    control = d.mod.Supervisor(gh_class("o/r", store=d.h.store), d.h.store, d.schedule)
    base = importlib.import_module("issues.cli").GitHub
    original_get = base.get
    within_check = False
    replaced = False
    auth_calls = 0

    def get(client: Any, endpoint: str, **kwargs: Any) -> object:
        nonlocal replaced
        value: object = original_get(client, endpoint, **kwargs)
        if within_check and not replaced:
            probe(d.h.store.directory / "registry.lock")
            path = Path(job["directory"]) / "runtime/result.json"
            record = json.loads(path.read_text())
            record["run_id"] = "superseding-runtime"
            path.write_text(json.dumps(record))
            replaced = True
        return value

    authorized = control._authorized
    authorization = d.mod.authorization

    def checked(key: str, current: dict[str, Any]) -> None:
        nonlocal within_check
        within_check = stage != "finish_authorization"
        try:
            authorized(key, current)
        finally:
            within_check = False

    def authorize(session: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal within_check, auth_calls
        auth_calls += 1
        if stage == "finish_authorization" and auth_calls == 2:
            within_check = True
        try:
            return authorization(session, *args, **kwargs)
        finally:
            within_check = False

    monkeypatch.setattr(base, "get", get)
    monkeypatch.setattr(control, "_authorized", checked)
    monkeypatch.setattr(d.mod, "authorization", authorize)
    conflict = importlib.import_module("parent.state").RegistryConflict
    with pytest.raises(conflict, match="runtime run changed"):
        if stage == "accept":
            control.accept(
                json.loads((Path(job["directory"]) / "input.json").read_text()),
                {
                    "CLAUDE_CODE_SESSION_ID": "fixture-session",
                    "AGENT_RUNTIME_RUN_DIR": str(Path(job["directory"]) / "runtime"),
                    "AGENT_RUNTIME_TASK_ID": job["task_id"],
                },
            )
        else:
            control._observe_job("o/r#1", job["id"], stop=False)
    assert replaced
    after = d.row()
    assert after["status"] == "active"
    assert after["dispatch"]["jobs"][job["id"]]["phase"] == "starting"
    assert d.mod.occupies(after)
    if stage == "accept":
        assert after["session"].startswith("dispatcher-reservation:")
    else:
        assert "publication_exit_pending" not in after
    assert not any(
        event["event"] in {"parent_accepted", "parent_completed", "runtime_ended"}
        for event in after["dispatch"]["events"]
        if stage == "accept" or event["event"] != "parent_accepted"
    )
    assert after["dispatch"]["wake_requested"] is False


def test_repair_completion_wakes_progression_and_final_notice_wakes_parent_once(
    registered_repair: tuple[DispatchHarness, Any],
) -> None:
    LiveBackend = importlib.import_module(
        "lib.ops_review.progression_backend"
    ).LiveBackend

    d, _ = registered_repair
    row = d.row()
    row["dispatch"].update(phase="waiting", wake_requested=False)
    d.update(row)
    d.runtime(d.job(row), state="waiting")
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "waiting"
    repair_id = d.control.start_repair(1, "pipeline-1", "ci-1", "Failed import.")
    assert d.control.claim("o/r#1", repair_id) is not None
    job = d.row()["dispatch"]["jobs"][repair_id]
    d.runtime(job)
    record_path = Path(job["directory"]) / "runtime/result.json"
    record = json.loads(record_path.read_text())
    settings = importlib.import_module("lib.agent_settings")
    record["contract"]["settings"] = settings.resolve(
        settings.DEFAULT_CONFIG,
        "codex",
        None,
        job["model"],
        None,
        "write",
        saved_model=job["model"],
        repair=job["repair"],
    )
    record["contract"]["repair"] = job["repair"]
    record_path.write_text(json.dumps(record))
    row = d.row()
    row["dispatch"]["jobs"][repair_id]["worker"] = None
    d.update(row)
    d.control.reconcile()
    row = d.row()
    assert row["dispatch"]["jobs"][repair_id]["phase"] == "ended"
    assert row["dispatch"]["phase"] == "waiting"
    assert row["dispatch"]["wake_requested"] is False
    development = importlib.import_module("parent.development")
    delegation = importlib.import_module("parent.delegation")
    with d.h.store.snapshot():
        session = d.control._session("o/r#1", row)
    result = development.inspect_worker(session, 10)
    assert result["termination_confirmed"] and result["job_id"] == repair_id
    with d.h.store.snapshot():
        delegation.prepare_continuation(
            session,
            {
                "resume": True,
                "replace_session": False,
                "child": 10,
                "result_id": result["worker_result_id"],
                "plan_action": None,
            },
        )
    # A saved final notification is independently idempotent and uses the
    # existing dispatcher wake path for the waiting parent.
    state = {
        "id": "parent-1-" + "1" * 32,
        "request": {"repo": "o/r", "parent_issue": 1},
        "owner": row["session"],
        "generation": row["generation"],
        "review": {},
        "targets": {},
    }
    backend = LiveBackend(state, d.h.store)
    notification = {"id": 1, "kind": "completed", "reason": None}
    backend.notify(state, notification)
    backend.notify(state, notification)
    row = d.row()
    assert row["dispatch"]["phase"] == "resume_pending"
    assert len(row["progression_notifications"]) == 1
    d.control.reconcile()
    assert d.row()["dispatch"]["phase"] == "reserved"
