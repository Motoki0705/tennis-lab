"""Manual worker admission, runner provenance and private registry persistence."""

from __future__ import annotations

import copy
import importlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_human_agreement import delegation_args
from tests.e2e.agents_ops.test_parent_session import OPS, ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.directory_seed import DirectorySeed
from tests.support.agents_ops.model_pins import (
    OLD_ASTRA,
    OLD_SOL,
    WORKER_ALTERNATE_MODEL,
    WORKER_DEFAULT_MODEL,
    previous_config,
)
from tests.support.agents_ops.native_registry import place_registry
from tests.support.agents_ops.runtime_dev import (
    create_home,
    dev_source,
    use_repository,
)
from tests.support.agents_ops.worker_logs import LogEnv

ENTRY = """
import os, sys
from pathlib import Path
from parent import manual_workers
manual_workers.RUNNER = Path(sys.argv[1])
if os.environ.get("MANUAL_PUBLICATION_HANDOFF"):
    from parent.state import Store
    from worker_logs import service as logs
    finish = logs.finish_manual
    def finish_after_handoff(*args, **kwargs):
        store = Store(Path(os.environ["MANUAL_STATE_DIR"]))
        with store.operation("o/r#1"), store.locked():
            owner = store.parents["o/r#1"]
            owner.update(session="codex:successor", generation=owner["generation"] + 1)
            store.save()
        # Receipt verification has dedicated tests. Make it publication-ready
        # here so only the final ownership admission can prevent publication.
        logs.sources.receive = lambda *a, **kw: {"state": "ready"}
        class UnsafePublisher:
            def __init__(self, *a, **kw):
                (store.directory / "unsafe-publication").touch()
            def publish(self, **kw):
                return {"state": "merged", "error": None, "saved_to_main": True}
        logs.Publisher = UnsafePublisher
        return finish(*args, **kwargs)
    logs.finish_manual = finish_after_handoff
if os.environ.get("MANUAL_ADMISSION_FAILURE"):
    import subprocess
    original_popen = subprocess.Popen
    def rejected_popen(command, *args, **kwargs):
        if command[0] == str(manual_workers.RUNNER) and "--prompt-file" in command:
            raise ValueError("injected admission rejection before Popen")
        return original_popen(command, *args, **kwargs)
    subprocess.Popen = rejected_popen
if os.environ.get("MANUAL_ENVIRONMENT_TEST"):
    from decision_logs import parent_commands
    from parent import improvement_runtime, log_publication
    from parent.state import Store
    from worker_logs import service

    def unexpected_write(*args, **kwargs):
        raise AssertionError("environment refusal performed a write")

    parent_commands.begin = unexpected_write
    log_publication.continue_workers = unexpected_write
    Store.save = unexpected_write
    service.capture = unexpected_write
    if os.environ["MANUAL_ENVIRONMENT_TEST"] == "late-launcher":
        require = improvement_runtime.require

        def remove_launcher_after_admission(*args, **kwargs):
            require(*args, **kwargs)
            if len(args) == 2:
                (Path(os.environ["TL_RUNTIME_HOME"]) / "bin/tl").unlink()

        improvement_runtime.require = remove_launcher_after_admission
if interruption := os.environ.get("MANUAL_TEST_INTERRUPT"):
    from board import parent_bells
    from parent import improvement_runtime, worker_notifications
    if interruption == "runner-result":
        execute = improvement_runtime.execute_manual
        def interrupt_after_runner(*args, **kwargs):
            execution = execute(*args, **kwargs)
            command = args[5].argv
            result = Path(command[command.index("--run-dir") + 1]) / "result.json"
            assert result.is_file() and execution.spawned
            os._exit(89)
        improvement_runtime.execute_manual = interrupt_after_runner
    elif interruption in ("waiting", "before-attempt"):
        def interrupt_after_save(*args):
            assert (args[-1] is None) == (interruption == "waiting")
            os._exit(89)
        worker_notifications.publish = interrupt_after_save
    else:
        deliver = parent_bells.deliver_result
        def interrupt_during_delivery(*args, **kwargs):
            if interruption == "after-send":
                assert deliver(*args, **kwargs) == ("notified", False)
            else:
                assert interruption == "after-claim"
            os._exit(89)
        parent_bells.deliver_result = interrupt_during_delivery
if address := os.environ.get("MANUAL_ACK_SOCKET"):
    import socket
    from parent import worker_notifications
    acknowledge = worker_notifications.acknowledge
    def gated_ack(*args, **kwargs):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gate:
            gate.connect(address)
            gate.sendall(b"observed")
            assert gate.recv(1) == b"C"
        return acknowledge(*args, **kwargs)
    worker_notifications.acknowledge = gated_ack
from parent.cli_impl import main
import runpy
result = runpy.run_path(BACKEND_FIXTURE)["exercise"](sys.argv[2:])
sys.exit(main(sys.argv[2:]) if result is None else result)
""".replace(
    "BACKEND_FIXTURE",
    repr(
        str(
            Path(__file__).resolve().parents[3]
            / "tests/support/agents_ops/worker_backend.py"
        )
    ),
)
MANUAL_SEED = pytest.StashKey[DirectorySeed]()
WORKER_PROMPT = OPS / "parent/worker_prompt.md"


def state_dir(p: ParentEnv) -> Path:
    return Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"


def store(p: ParentEnv) -> Any:
    return importlib.import_module("parent.state").Store(state_dir(p))


def task(p: ParentEnv) -> dict[str, Any]:
    return dict(store(p).read_data()["parents"]["o/r#1"]["tasks"]["10"])


def issue_body(p: ParentEnv, number: int) -> str:
    return str(p.state()["issues"][str(number)]["body"])


def update(p: ParentEnv, **values: Any) -> None:
    with store(p).locked() as registry:
        registry.parents["o/r#1"]["tasks"]["10"].update(values)
        registry.save()


def manual(
    p: ParentEnv,
    *args: str,
    ok: bool = True,
    runner: Path | None = None,
    parent: int | str = 1,
    **extra: str,
) -> subprocess.CompletedProcess[str]:
    if runner is None:
        runner = p.root / "fake-runner"
        runner.write_text(
            f"#!{sys.executable}\n"
            + Path(__file__).with_name("fake_manual_worker_runner.py").read_text()
        )
        runner.chmod(0o700)
    response = subprocess.run(
        [
            sys.executable,
            "-c",
            ENTRY,
            str(runner),
            "--repo",
            "o/r",
            "--parent",
            str(parent),
            *args,
        ],
        cwd=p.repo,
        env={
            **p.env,
            "MANUAL_STATE_DIR": str(state_dir(p)),
            "MANUAL_PARENT_KEY": f"o/r#{parent}",
            "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
            "MANUAL_RUNNER_PROMPTS": str(p.root / "runner-prompts.jsonl"),
            **extra,
        },
        text=True,
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert (response.returncode == 0) == ok, response.stderr + response.stdout
    return response


def run(
    p: ParentEnv, *extra: str, ok: bool = True, **env: str
) -> subprocess.CompletedProcess[str]:
    return manual(
        p,
        "fixture-run",
        "--child",
        "10",
        "--prompt-file",
        p.note(),
        *extra,
        ok=ok,
        runner=None,
        **env,
    )


def latest(p: ParentEnv) -> Path:
    return Path(state_dir(p), task(p)["worker_runs"][-1]["run_dir"])


def ended(p: ParentEnv) -> None:
    p.cli(
        "record-worker-ended",
        "--child",
        "10",
        "--delegation-id",
        task(p)["delegation_id"],
        "--evidence-file",
        p.note("runnerと全子孫の終了を照合した。"),
    )


def planning_answer(
    p: ParentEnv, action: str = "approve", text: str = "提案の範囲で進める。"
) -> subprocess.CompletedProcess[str]:
    return manual(
        p,
        "fixture-plan",
        "--child",
        "10",
        "--action",
        action,
        "--answer-file",
        p.note(text),
    )


def resume_answer(
    p: ParentEnv, *extra: str, ok: bool = True
) -> subprocess.CompletedProcess[str]:
    return manual(
        p,
        "fixture-run",
        "--child",
        "10",
        "--resume",
        "--restart-evidence-file",
        p.note("終了と同じsessionを確認した。"),
        *extra,
        ok=ok,
    )


@pytest.fixture
def reserved(parent_env: ParentEnv, request: pytest.FixtureRequest) -> ParentEnv:
    p = parent_env
    if MANUAL_SEED not in request.config.stash:
        p.agreed()
        p.child("worker")
        p.cli(*delegation_args(p.worktree("worker")))
        cache = request.getfixturevalue("tmp_path_factory").mktemp("manual-worker-seed")
        request.config.stash[MANUAL_SEED] = DirectorySeed.capture(
            p.root, cache / "snapshot"
        )
    else:
        request.config.stash[MANUAL_SEED].restore(p.root)
        run_git(p.repo, "worktree", "repair")
    return p


def test_manual_completion_preserves_worker_exit_after_publication_handoff(
    reserved: ParentEnv,
) -> None:
    p = reserved
    before = store(p).read_data()["parents"]["o/r#1"]
    result = run(p, MANUAL_PUBLICATION_HANDOFF="1")
    value = json.loads(result.stdout)
    assert value["exit_code"] == 0 and value["runner_summary"]["result"] == "completed"
    assert value["log_publication"]["error"] == "log_owner_mismatch"
    assert not (state_dir(p) / "unsafe-publication").exists()
    owner = store(p).read_data()["parents"]["o/r#1"]
    assert owner["session"] == "codex:successor"
    assert owner["generation"] == before["generation"] + 1
    assert owner["tasks"]["10"]["worker_ended"]


@pytest.mark.parametrize("version,model", [(1, None), (2, WORKER_DEFAULT_MODEL)])
def test_launch_is_durable_private_and_preserves_registry(
    reserved: ParentEnv, version: int, model: str | None
) -> None:
    p = reserved
    assert task(p)["worker_runs"] == []
    for command in ("status", "reconcile"):
        assert "worker_runs" not in p.cli(command).stdout
    previous = {
        "delegation_id": "f" * 32,
        "run_dir": str(p.root / "private-old-run"),
        "kind": "registered",
        "recorded_at": "2026-10-29T00:00:00+00:00",
    }
    update(p, extension={"kept": [1, 2]}, worker_runs=[previous])
    before = copy.deepcopy(task(p))
    if version == 2:
        p.cli("state-migrate")
    extra: tuple[str, ...] = ()
    reason = "未解決の幾何アルゴリズムを設計するため。"
    if model:
        # Explicit Astra is refused before reserving the run.
        registry = store(p).read_data()
        assert (
            "configured Sol"
            in run(p, "--model", WORKER_ALTERNATE_MODEL, ok=False).stderr
        )
        assert store(p).read_data() == registry
        assert not (p.root / "runner-calls.jsonl").exists()
        reason_file = p.root / "model-reason.md"
        reason_file.write_text(reason)
        extra = ("--model", model, "--model-reason-file", str(reason_file))
    result = run(p, *extra)
    after = task(p)
    assert {
        k: v
        for k, v in after.items()
        if k
        not in {
            "worker_runs",
            "model",
            "model_reason",
            "preflight",
            "worker_ended",
            "manual_followup",
        }
    } == {k: v for k, v in before.items() if k not in {"worker_runs", "preflight"}}
    assert after["preflight"]["phase"] == "implementing"
    assert after["worker_runs"][-1]["preflight"]["phase"] == "implementing"
    [kept, record] = after["worker_runs"]
    assert kept == previous
    assert set(record) == {
        "delegation_id",
        "run_dir",
        "kind",
        "recorded_at",
        "model",
        "model_reason",
        "preflight",
    }
    expected = model or WORKER_DEFAULT_MODEL
    assert after["model"] == record["model"] == expected
    assert after["model_reason"] == record["model_reason"]
    if model:
        assert after["model_reason"] == reason
    calls = json.loads((p.root / "runner-calls.jsonl").read_text())
    assert calls[calls.index("--model") + 1] == expected
    result_record = json.loads((latest(p) / "result.json").read_text())
    settings = result_record["contract"]["settings"]
    assert (
        settings["selected"]["model"]
        == result_record["runtime"]["effective"]["model"]["value"]
        == expected
    )
    assert settings["selected"]["effort"] == "max"
    assert settings["selection_sources"]["model"] == "task"
    assert Path(settings["source"]).name == "agents.conf" and settings["sha256"]
    collector = importlib.import_module("worker_status.collector")
    observed, availability = collector.latest_run(after, {}, 10, state_dir(p), False)
    assert availability == "recorded" and observed["directory"] == latest(p)
    assert (
        record["delegation_id"] == before["delegation_id"]
        and record["kind"] == "initial"
    )
    assert not Path(record["run_dir"]).is_absolute()
    assert datetime.fromisoformat(record["recorded_at"]).utcoffset() == timedelta(0)
    summary = json.loads(result.stdout)
    assert summary["runner_summary"]["result"] == "completed"
    assert summary["exit_code"] == 0
    assert summary["followup"]["state"] == "done"
    assert store(p).read_data()["version"] == version
    for command in ("status", "reconcile", "sync"):
        output = p.cli(command).stdout
        assert "worker_runs" not in output and record["run_dir"] not in output
        assert reason not in output
    assert record["run_dir"] not in json.dumps(p.state())
    assert json.loads(result.stdout).get("final_file") == str(latest(p) / "final.md")
    # A second initial launch must not create a new session for this reservation.
    assert "resume" in run(p, ok=False).stderr
    assert len(task(p)["worker_runs"]) == 2


def test_run_paths_in_evidence_are_private_across_redelegation(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p)
    record = task(p)["worker_runs"][0]
    sibling = "worker-runs/sibling-private-run"
    with store(p).locked() as registry:
        registry.parents["o/r#1"]["tasks"]["11"] = {
            "worker_runs": [{**record, "run_dir": sibling}]
        }
        registry.save()
    evidence = (
        f"Inspected {latest(p)}, {record['run_dir']} and {state_dir(p) / sibling}."
    )
    update(p, restart_evidence=evidence, extension={"private_evidence": [evidence]})
    for command in ("status", "reconcile"):
        output = p.cli(command).stdout
        assert record["run_dir"] not in output and "[private run]" in output
        assert sibling not in output
    assert task(p)["restart_evidence"] == evidence
    ended(p)
    response = p.cli(
        *delegation_args(Path(task(p)["worktree"])),
        "--restart-evidence-file",
        p.note(evidence),
    )
    assert "worker_runs" not in response.stdout
    assert record["run_dir"] not in response.stdout
    assert sibling not in response.stdout
    current = task(p)
    assert current["worker_runs"] == [record]
    assert "model" not in current and "model_reason" not in current
    assert current["delegation_id"] != record["delegation_id"]
    assert not any(
        run["delegation_id"] == current["delegation_id"]
        for run in current["worker_runs"]
    )
    # A new delegation retains the Sol policy; its old run keeps its own.
    run(
        p,
        "--model",
        WORKER_DEFAULT_MODEL,
        "--model-reason-file",
        p.note("統合設計のため。"),
    )
    assert task(p)["model"] == WORKER_DEFAULT_MODEL
    assert [r["model"] for r in task(p)["worker_runs"]] == [
        WORKER_DEFAULT_MODEL,
        WORKER_DEFAULT_MODEL,
    ]
    for command in ("status", "reconcile"):
        assert "worker_runs" not in p.cli(command).stdout
    before = p.state()
    assert "private" in p.cli("note", "--body-file", p.note(evidence), ok=False).stderr
    assert p.state() == before


def test_manual_initial_worker_rejects_continuation_models(reserved: ParentEnv) -> None:
    p = reserved
    for model, diagnostic in (
        (OLD_SOL, "continuation-only"),
        (OLD_ASTRA, "configured Sol"),
    ):
        result = run(p, "--model", model, ok=False)
        assert diagnostic in result.stderr
        assert task(p)["worker_runs"] == []
    assert not (p.root / "runner-calls.jsonl").exists()


def test_legacy_reservation_gains_run_tracking_only_when_redelegated(
    reserved: ParentEnv,
) -> None:
    p = reserved
    with store(p).locked() as registry:
        registry.parents["o/r#1"]["tasks"]["10"].pop("worker_runs", None)
        registry.save()
    legacy = task(p)
    assert "worker_runs" not in legacy
    for command in ("status", "reconcile"):
        assert "worker_runs" not in p.cli(command).stdout
    assert task(p) == legacy
    ended(p)
    response = p.cli(
        *delegation_args(Path(legacy["worktree"])),
        "--restart-evidence-file",
        p.note("旧委任の終了を確認し、run記録方式で再委任する。"),
    )
    current = task(p)
    assert current["worker_runs"] == []
    assert current["delegation_id"] != legacy["delegation_id"]
    assert "worker_runs" not in response.stdout


@pytest.mark.parametrize(
    "variant",
    [
        "missing",
        "other_owner",
        "inactive",
        "ended",
        "agent",
        "legacy",
        "branch",
        "stopped",
        "managed",
    ],
)
def test_launch_rejects_invalid_reservation_before_runner(
    reserved: ParentEnv, variant: str
) -> None:
    p = reserved
    if variant == "missing":
        update(p, delegated=False)
    elif variant == "other_owner":
        p.env["CLAUDE_CODE_SESSION_ID"] = "some-other-parent"
    elif variant == "inactive":
        p.cli("handoff", "--note-file", p.note())
    elif variant == "ended":
        ended(p)
    elif variant == "agent":
        update(p, agent="claude")
    elif variant == "legacy":
        update(p, delegation_id="legacy")
    elif variant == "branch":
        update(p, branch="codex/wrong")
    elif variant == "stopped":
        p.cli("stop", "--child", "10", "--spec", p.detail())
    elif variant == "requirements":
        gh = p.state()
        gh["issues"]["10"]["body"] = gh["issues"]["10"]["body"].replace(
            "動作する", "変更された動作"
        )
        p.save(gh)
    elif variant == "managed":
        with store(p).locked() as registry:
            registry.parents["o/r#1"]["dispatch"] = {"managed": True}
            registry.save()
    before = store(p).read_data()
    run(p, ok=False)
    assert not (p.root / "runner-calls.jsonl").exists()
    assert store(p).read_data() == before


def test_resume_reacquires_same_delegation_slot_with_evidence(
    reserved: ParentEnv,
) -> None:
    p = reserved
    p.cli(
        "configure-delegation",
        "--max-parallel-children",
        "1",
        "--reason-file",
        p.note(),
    )
    run(p)
    bodies = [issue_body(p, 10)]
    assert len(task(p)["preflight"]["turns"]) == 1
    assert task(p)["preflight"]["phase"] == "implementing"
    first = latest(p)
    original = task(p)["delegation_id"]
    ended(p)
    p.child("other")
    p.cli(*delegation_args(p.worktree("other"), child=11))
    assert "limit" in run(p, "--resume", ok=False).stderr
    assert (
        "limit"
        in run(p, "--resume", "--restart-evidence-file", p.note(), ok=False).stderr
    )
    assert len(task(p)["worker_runs"]) == 1 and "worker_ended" in task(p)
    with store(p).locked() as registry:
        other = registry.parents["o/r#1"]["tasks"]["11"]
    p.cli(
        "record-worker-ended",
        "--child",
        "11",
        "--delegation-id",
        other["delegation_id"],
        "--evidence-file",
        p.note(),
    )
    gh = p.state()
    gh["prs"] = [p.pr(100, 10, branch="codex/worker")]
    p.save(gh)
    result = run(p, "--resume", "--restart-evidence-file", p.note())
    bodies.append(issue_body(p, 10))
    assert json.loads(result.stdout)["exit_code"] == 0
    assert task(p)["delegation_id"] == original and "worker_ended" in task(p)
    assert [r["kind"] for r in task(p)["worker_runs"]] == ["initial", "resume"]
    calls = [
        json.loads(line)
        for line in (p.root / "runner-calls.jsonl").read_text().splitlines()
    ]
    assert calls[-1][:3] == ["resume", "--resume-from", str(first)]
    # Both turns get the managed workers' standard rules, not just the parent's
    # file: e.g. report in the final message instead of parent-issue comments.
    prompts = [
        json.loads(line)
        for line in (p.root / "runner-prompts.jsonl").read_text().splitlines()
    ]
    assert len(prompts) == len(bodies) == 2
    for entry, body in zip(prompts, bodies, strict=True):
        assert entry["prompt_file"] == "-"
        text = entry["prompt"]
        assert text.startswith(WORKER_PROMPT.read_text(encoding="utf-8"))
        assert "PARENT_RESULT" in text
        assert "親issue: #1\n担当issue: #10\n" in text
        assert f"branch: {task(p)['branch']}\n" in text
        assert f"## 担当issueの原文\n\n{body}\n" in text
        assert text.endswith("## 親の具体的な指示\n\n確認済みの証拠・次の操作。\n")
    assert (
        json.loads((first / "result.json").read_text())["runtime"]
        == json.loads((latest(p) / "result.json").read_text())["runtime"]
    )
    plan = json.loads(p.cli("status").stdout)["launch_plan"]
    assert plan["active_reservations"] == []


def test_resume_rechecks_capacity_before_committing_reservation(
    reserved: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = reserved
    p.cli(
        "configure-delegation",
        "--max-parallel-children",
        "1",
        "--reason-file",
        p.note(),
    )
    run(p)
    ended(p)
    before = task(p)
    p.child("other")
    competing_tree = p.worktree("other")
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    api = importlib.import_module("parent.manual_workers")
    monkeypatch.setattr(api, "RUNNER", p.root / "fake-runner")
    admission = importlib.import_module("parent.improvement_runtime")
    execute = admission.execute_manual

    def delegate_then_execute(*args: Any, **kwargs: Any) -> Any:
        p.cli(*delegation_args(competing_tree, child=11))
        return execute(*args, **kwargs)

    monkeypatch.setattr(admission, "execute_manual", delegate_then_execute)
    registry = store(p)
    gh = importlib.import_module("parent.github").GitHub("o/r", store=registry)
    with pytest.raises(api.WorkerCapacityUnavailable, match="reservation limit"):
        api.run_worker(
            gh,
            registry,
            1,
            "claude:" + p.env["CLAUDE_CODE_SESSION_ID"],
            child=10,
            prompt=Path(p.note()),
            resume=True,
            restart_evidence="前回runの終了確認済み",
        )
    assert task(p) == before
    assert json.loads(p.cli("status").stdout)["launch_plan"]["active_reservations"] == [
        11
    ]


def test_resume_uses_latest_run_without_implicitly_releasing_slot(
    reserved: ParentEnv,
) -> None:
    model = WORKER_DEFAULT_MODEL
    p = reserved
    run(
        p,
        "--model",
        model,
        "--model-reason-file",
        p.note("親が難易度から選択した。"),
    )
    first = latest(p)
    # Simulate a pre-selection registry. The saved runner contract is authoritative.
    with store(p).locked() as registry:
        saved = registry.parents["o/r#1"]["tasks"]["10"]
        saved.pop("model")
        saved.pop("model_reason")
        saved["worker_runs"][-1].pop("model")
        saved["worker_runs"][-1].pop("model_reason")
        registry.save()
    run(p, "--resume")
    second = latest(p)
    run(p, "--resume", "--model", model)
    assert task(p)["model"] == model
    calls = [
        json.loads(line)
        for line in (p.root / "runner-calls.jsonl").read_text().splitlines()
    ]
    assert calls[-1][:3] == ["resume", "--resume-from", str(second)]
    for call in calls:
        assert call[call.index("--model") + 1] == model
    assert (
        json.loads((first / "result.json").read_text())["runtime"]["session_id"]
        == json.loads((latest(p) / "result.json").read_text())["runtime"]["session_id"]
    )
    opposite = (
        WORKER_ALTERNATE_MODEL
        if model == WORKER_DEFAULT_MODEL
        else WORKER_DEFAULT_MODEL
    )
    before = store(p).read_data()
    before_calls = (p.root / "runner-calls.jsonl").read_bytes()
    assert "cannot change" in run(p, "--resume", "--model", opposite, ok=False).stderr
    assert store(p).read_data() == before
    assert (p.root / "runner-calls.jsonl").read_bytes() == before_calls
    assert task(p)["worker_runs"][-1]["kind"] == "resume"
    assert "worker_ended" in task(p)
    result = latest(p) / "result.json"
    record = json.loads(result.read_text())
    record["result"] = "running"
    result.write_text(json.dumps(record))
    assert "termination" in run(p, "--resume", ok=False).stderr
    assert len(task(p)["worker_runs"]) == 3
    assert first != latest(p)


@pytest.mark.parametrize(
    "mode", ["running", "ended", "invocation_only", "legacy_ended"]
)
def test_register_existing_run_is_idempotent_and_keeps_external_paths_private(
    reserved: ParentEnv, mode: str
) -> None:
    p = reserved
    path = p.root / "private-existing-run"
    path.mkdir()
    legacy = mode == "legacy_ended"
    config = importlib.import_module("lib.agent_settings").DEFAULT_CONFIG
    if legacy:
        config = previous_config(p.root / "previous.conf")
    contract = {
        "task_id": task(p)["delegation_id"],
        "cwd": task(p)["worktree"],
        "branch": task(p)["branch"],
        "mode": "write",
        "settings": importlib.import_module("lib.agent_settings").resolve(
            config,
            "codex",
            None,
            WORKER_DEFAULT_MODEL if mode == "invocation_only" else None,
            None,
            "write",
        ),
    }
    (path / "invocation.json").write_text(
        json.dumps({"schema_version": 1, "contract": contract})
    )
    if mode != "invocation_only":
        (path / "result.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "contract": contract,
                    "result": "running" if mode == "running" else "completed",
                    "run_id": path.name,
                    "session_root": str(path),
                    "turn_end_reason": "completed",
                    "exit_code": 0,
                    "task_success": None,
                    "cleanup_complete": True,
                    "runtime": {"session_id": "offline-private-session"},
                }
            )
        )
        (path / "session.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "session_id": "offline-private-session",
                    "latest_run": str(path),
                }
            )
        )
    if mode in {"ended", "legacy_ended"}:
        ended(p)
    args = ("record-worker-run", "--child", "10", "--run-dir", str(path))
    before = copy.deepcopy(task(p))
    assert before.pop("worker_runs") == []
    output = manual(p, *args)
    manual(p, *args)
    [record] = task(p)["worker_runs"]
    assert record["run_dir"] == str(path) and record["kind"] == "registered"
    assert {
        k: v
        for k, v in task(p).items()
        if k not in {"worker_runs", "model", "model_reason"}
    } == before
    expected = {
        "invocation_only": WORKER_DEFAULT_MODEL,
        "legacy_ended": OLD_SOL,
    }.get(mode, WORKER_DEFAULT_MODEL)
    assert task(p)["model"] == record["model"] == expected
    assert task(p)["model_reason"] is record["model_reason"] is None
    assert str(path) not in output.stdout + output.stderr + p.cli("status").stdout
    assert str(path) not in json.dumps(p.state())
    if mode in {"ended", "legacy_ended"}:
        before_registry = store(p).read_data()
        if legacy:
            for model_args in ((), ("--model", expected)):
                result = run(
                    p,
                    "--replace-session",
                    "--restart-evidence-file",
                    p.note(),
                    *model_args,
                    ok=False,
                )
                assert "continuation-only" in result.stderr
                assert store(p).read_data() == before_registry
        assert (
            "cannot change"
            in run(
                p,
                "--resume",
                "--model",
                WORKER_ALTERNATE_MODEL,
                "--restart-evidence-file",
                p.note(),
                ok=False,
            ).stderr
        )
        assert (
            store(p).read_data() == before_registry
        )  # The released slot stays released.
        run(p, "--resume", "--model", expected, "--restart-evidence-file", p.note())
        calls = json.loads((p.root / "runner-calls.jsonl").read_text())
        assert (
            "--model" not in calls
        )  # Preserve the legacy default's override provenance.
        if legacy:
            settings = json.loads((latest(p) / "result.json").read_text())["contract"][
                "settings"
            ]
            assert settings["model_continuation"] == "CODEX_CONTINUATION_MODELS"
    # A settings-less legacy record must not be guessed as today's default.
    broken = p.root / "legacy-unknown-model"
    broken.mkdir()
    unknown = copy.deepcopy(contract)
    unknown.pop("settings")
    (broken / "invocation.json").write_text(
        json.dumps({"schema_version": 1, "contract": unknown})
    )
    before_registry = store(p).read_data()
    manual(p, "record-worker-run", "--child", "10", "--run-dir", str(broken), ok=False)
    assert store(p).read_data() == before_registry


@pytest.mark.parametrize(
    "field",
    ["task_id", "cwd", "branch", "conflicting_invocation", "malformed", "missing"],
)
def test_registration_rejects_wrong_contract_without_saving(
    reserved: ParentEnv, field: str
) -> None:
    p = reserved
    run(p)
    path = latest(p)
    record_path = path / "result.json"
    record = json.loads(record_path.read_text())
    if field in {"task_id", "cwd", "branch"}:
        record["contract"][field] = "wrong"
        record_path.write_text(json.dumps(record))
    elif field == "conflicting_invocation":
        invocation = json.loads((path / "invocation.json").read_text())
        invocation["contract"]["task_id"] = "wrong"
        (path / "invocation.json").write_text(json.dumps(invocation))
    elif field == "malformed":
        record_path.write_text('{"schema_version":1,"schema_version":1}')
    else:
        path = p.root / "no-record"
    before = store(p).read_data()
    result = manual(
        p, "record-worker-run", "--child", "10", "--run-dir", str(path), ok=False
    )
    assert str(path) not in result.stdout + result.stderr
    assert store(p).read_data() == before


def test_runner_failure_preserves_record_and_exit_code(reserved: ParentEnv) -> None:
    p = reserved
    result = run(p, ok=False, MANUAL_RUNNER_EXIT="7")
    output = json.loads(result.stdout)
    assert output["exit_code"] == result.returncode == 7
    assert output["runner_summary"]["exit_code"] == 7
    assert len(task(p)["worker_runs"]) == 1 and "worker_ended" in task(p)
    assert output["final_file"] == str(latest(p) / "final.md")


@pytest.mark.parametrize("missing", ["launcher", "runner", "late-launcher"])
def test_runner_environment_refuses_before_reserving_or_capturing(
    reserved: ParentEnv, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    p = reserved
    before = task(p)
    # agent_exec.sh starts `tl agent-runtime` with the launcher of this launch.
    home = create_home(p.root / "tl-runtime")
    required = home / "bin/tl"
    if missing == "launcher":
        required.unlink()
    runner = p.root / "runner/agent_exec.sh"
    runner.parent.mkdir()
    shutil.copy2(OPS / "lib/agent_exec.sh", runner)
    if missing == "runner":
        required = runner
        required.chmod(0o600)
    fixture_root = p.root / "publication-fixture"
    fixture_root.mkdir()
    logs = LogEnv(fixture_root, monkeypatch)
    logs.ready(legacy=True)
    shutil.copytree(logs.state / "worker-logs", state_dir(p) / "worker-logs")

    def state_files() -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in state_dir(p).rglob("*.json")}

    saved = state_files()
    result = manual(
        p,
        "fixture-run",
        "--child",
        "10",
        "--prompt-file",
        p.note(),
        ok=False,
        runner=runner,
        TL_RUNTIME_HOME=str(home),
        MANUAL_ENVIRONMENT_TEST=missing,
    )
    assert result.returncode == 2
    assert f"requires an executable file: {required}" in result.stderr
    assert task(p) == before and not (state_dir(p) / "worker-runs").exists()
    assert state_files() == saved


@pytest.mark.parametrize("exit_evidence", ["pid_identity", "reaped"])
def test_cancel_unstarted_launch_closes_log_and_retries_same_delegation(
    reserved: ParentEnv, exit_evidence: str
) -> None:
    p = reserved
    failed = run(p, ok=False, MANUAL_PREFLIGHT_FAILURE="1")
    output = json.loads(failed.stdout)
    assert output["exit_code"] == failed.returncode == 2
    assert output["launch_state"] == "runtime_unconfirmed"
    current = task(p)
    directory = latest(p)
    assert output["run_dir"] == str(directory) and not directory.exists()
    assert "worker_ended" not in current
    log = Path(current["preflight"]["turns"][-1]["log"]["journal"])
    assert json.loads(log.read_text())["stage"] == "awaiting_final"
    assert run(p, ok=False).returncode == 2
    assert task(p) == current
    inspection = json.loads(p.cli("worker-diagnostics", "--child", "10").stdout)
    assert inspection["run_dir"] == str(directory)
    assert inspection["result"] == "runtime_unconfirmed"

    launcher = current["manual_launcher"]
    if exit_evidence == "pid_identity":
        # Existing reservations have a launcher identity but no wait receipt.
        assert launcher["process"] is not None
        launcher.pop("exit_code")
    else:
        # The launcher can exit before its PID identity is sampled.
        assert launcher["exit_code"] == 2
        launcher["process"] = None
    update(p, manual_launcher=launcher)
    result = p.cli("cancel-worker-launch", "--child", "10", "--run-dir", str(directory))
    cancelled = json.loads(result.stdout)
    assert cancelled["result"] == "cancelled_unstarted"
    assert cancelled["log_publication"]["stage"] == "not_started"
    updated = task(p)
    assert updated["worker_runs"] == [] and "manual_launcher" not in updated
    assert updated["preflight"]["turns"][-1]["cancelled"]

    restarted = json.loads(run(p).stdout)
    assert (
        restarted["delegation_id"]
        == current["delegation_id"]
        == cancelled["delegation_id"]
    )
    assert restarted["run_dir"] != str(directory) and not directory.exists()
    assert restarted["runner_summary"]["result"] == "completed"
    status = p.cli("worker-log-status", "--child", "10", "--turn", "1", ok=False)
    (old,) = json.loads(status.stdout)["logs"]
    assert (old["state"], old["stage"], old["error"]) == (
        "worker_failed",
        "not_started",
        "runner_not_started",
    )


@pytest.mark.parametrize(
    ("evidence", "error"),
    [
        ("live", "manual launcher is still alive"),
        ("unknown", "manual launcher liveness is unconfirmed"),
        ("directory", "run directory exists"),
        ("receipt", "could not confirm unstarted worker log"),
        ("publication", "could not confirm unstarted worker log"),
    ],
)
def test_cancel_worker_launch_requires_death_and_absent_directory(
    reserved: ParentEnv, evidence: str, error: str
) -> None:
    p = reserved
    run(p, ok=False, MANUAL_PREFLIGHT_FAILURE="1")
    directory = latest(p)
    launcher = task(p)["manual_launcher"]
    log = Path(task(p)["preflight"]["turns"][-1]["log"]["journal"])
    if evidence == "directory":
        directory.mkdir(parents=True)
    elif evidence in {"receipt", "publication"}:
        saved = json.loads(log.read_text())
        if evidence == "receipt":
            saved["receipt"] = {"record": {"result": "completed"}}
        else:
            saved["base"] = "a" * 40
        log.write_text(json.dumps(saved))
    else:
        launcher.pop("exit_code")
        identity = importlib.import_module("lib.opsproc").process_identity(os.getpid())
        assert identity is not None
        launcher["process"] = identity if evidence == "live" else None
        update(p, manual_launcher=launcher)
    before = task(p)
    original = log.read_bytes()
    result = p.cli(
        "cancel-worker-launch", "--child", "10", "--run-dir", str(directory), ok=False
    )
    assert result.returncode == 2 and error in result.stderr
    assert task(p) == before and log.read_bytes() == original


@pytest.mark.parametrize("failure", ["command", "http403", "transport", "value", "os"])
def test_admission_failure_cancels_only_reserved_run_without_github(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    p = reserved
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    manual_api = importlib.import_module("parent.manual_workers")
    admission = importlib.import_module("parent.improvement_runtime")
    errors = importlib.import_module("issues.cli")
    opsproc = importlib.import_module("opsproc")
    failures = {
        "command": opsproc.CommandError("admission command failed"),
        "http403": errors.GitHubHTTPError("user", 403, "sustained rate limit"),
        "transport": errors.GitHubTransportError(
            "user", 3, "transport", "connection lost"
        ),
        "value": ValueError("invalid admission input"),
        "os": OSError("admission input unavailable"),
    }
    runner = p.root / "never-start"
    marker = p.root / "unexpected-runner"
    runner.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
    )
    runner.chmod(0o700)
    monkeypatch.setattr(manual_api, "RUNNER", runner)
    registry = store(p)
    gh = importlib.import_module("parent.github").GitHub("o/r", store=registry)
    original = admission.execute_manual
    requests: list[str] = []
    reserved_path: list[Path] = []
    calls_after_preparation: list[int] = []

    def failed_admission(*args: Any, **kwargs: Any) -> Any:
        command = args[5].argv
        reserved_path.append(Path(command[command.index("--run-dir") + 1]))
        calls_after_preparation.append(len(p.calls()))
        # A concurrent stop/evidence update must survive targeted cancellation.
        with registry.locked():
            current = registry.parents["o/r#1"]["tasks"]["10"]
            current.update(stopped=True, verification={"evidence": "concurrent proof"})
            if failure == "command":
                current["worker_ended"] = {
                    "delegation_id": current["delegation_id"],
                    "evidence": "concurrent end proof",
                }
            registry.save()

        def unavailable(endpoint: str, **_kwargs: Any) -> Any:
            requests.append(endpoint)
            raise failures[failure]

        monkeypatch.setattr(gh, "get", unavailable)
        return original(*args, **kwargs)

    monkeypatch.setattr(admission, "execute_manual", failed_admission)
    code, result = manual_api.run_worker(
        gh,
        registry,
        1,
        "claude:" + p.env["CLAUDE_CODE_SESSION_ID"],
        child=10,
        prompt=Path(p.note()),
        resume=False,
        restart_evidence=None,
    )
    assert code == (127 if failure == "os" else 2)
    assert result["launch_state"] == "rejected_before_start"
    assert requests == ["user"] and len(p.calls()) == calls_after_preparation[0]
    assert not marker.exists() and not reserved_path[0].exists()
    current = task(p)
    assert current["worker_runs"] == []
    assert current["preflight"]["turns"][-1]["cancelled"]
    assert (
        current["stopped"] and current["verification"]["evidence"] == "concurrent proof"
    )
    assert len(current["launch_failures"]) == 1
    if failure == "command":
        assert current["worker_ended"]["evidence"] == "concurrent end proof"


def test_post_spawn_persistence_failure_keeps_reservation(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = reserved
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)
    manual_api = importlib.import_module("parent.manual_workers")
    runner = p.root / "fake-launcher"
    runner.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.buffer.read()\n")
    runner.chmod(0o700)
    monkeypatch.setattr(manual_api, "RUNNER", runner)
    registry = store(p)
    gh = importlib.import_module("parent.github").GitHub("o/r", store=registry)
    original_save = registry.save

    def failed_save() -> None:
        if registry.parents["o/r#1"]["tasks"]["10"].get("manual_launcher"):
            raise OSError("post-spawn persistence unavailable")
        original_save()

    monkeypatch.setattr(registry, "save", failed_save)
    with pytest.raises(
        ValueError, match="launcher started but admission persistence failed"
    ):
        manual_api.run_worker(
            gh,
            registry,
            1,
            "claude:" + p.env["CLAUDE_CODE_SESSION_ID"],
            child=10,
            prompt=Path(p.note()),
            resume=False,
            restart_evidence=None,
        )
    current = task(p)
    assert len(current["worker_runs"]) == 1
    assert "launch_failures" not in current and "worker_ended" not in current
    assert not current["preflight"]["turns"][-1].get("cancelled")


def test_record_result_rejects_cancelled_only_history(reserved: ParentEnv) -> None:
    p = reserved
    run(p)
    gh = p.state()
    gh["prs"] = [p.pr(100, 10, branch="codex/worker")]
    p.save(gh)
    # A retained runtime must not act as a silent fallback when its instruction
    # is absent from the non-cancelled history.
    with store(p).locked() as registry:
        registry.parents["o/r#1"]["tasks"]["10"]["preflight"]["turns"][0][
            "cancelled"
        ] = True
        registry.save()
    before = store(p).read_data()
    body = issue_body(p, 10)
    rejected = manual(
        p,
        "record-result",
        "--child",
        "10",
        "--evidence-file",
        p.note("保存済みの古いruntimeを成果に流用しない。"),
        ok=False,
    )
    assert "no non-cancelled worker turn" in rejected.stderr
    assert store(p).read_data() == before and issue_body(p, 10) == body


@pytest.mark.parametrize(
    "mode", ["missing", "mismatch", "latest_running", "earlier_running", "completed"]
)
def test_review_request_uses_current_registry_run(
    reserved: ParentEnv, mode: str
) -> None:
    p = reserved
    tree = Path(task(p)["worktree"])
    (tree / "feature.txt").write_text("implemented\n")
    run_git(tree, "add", "feature.txt")
    run_git(tree, "commit", "-m", "worker implementation")
    if mode != "missing":
        run(p)
    if mode in {"missing", "mismatch"}:
        ended(p)  # A manual end marker alone must not bypass runner inspection.
    if mode in {"latest_running", "earlier_running"}:
        first = latest(p)
        run(p, "--resume")
    if mode in {"mismatch", "latest_running", "earlier_running"}:
        path = (first if mode == "earlier_running" else latest(p)) / "result.json"
        record = json.loads(path.read_text())
        if mode == "mismatch":
            record["contract"]["task_id"] = "b" * 32
        else:
            record["result"] = "running"
        path.write_text(json.dumps(record))
    gh = p.state()
    gh["prs"] = [p.pr(100, 10, run_git(tree, "rev-parse", "HEAD"), "codex/worker")]
    p.save(gh)
    response = manual(
        p,
        "review-request",
        *p.review_flags(),
        "--prs",
        "100",
        "--instruction-file",
        p.note(),
        "--evidence-file",
        p.note(),
        "--wait",
        AGENT_AUTO_MERGE="0",
        ok=mode == "completed",
    )
    if mode == "completed":
        assert json.loads(response.stdout)["status"] == "parent_wait"
        assert (
            json.loads(p.cli("status").stdout)["launch_plan"]["active_reservations"]
            == []
        )
        assert str(latest(p)) not in response.stdout + json.dumps(p.state())
    else:
        assert not (state_dir(p) / "progressions").exists()


@pytest.mark.parametrize("option", ["--effort", "--worker-runs"])
def test_removed_or_unsupported_overrides_are_not_cli_options(
    parent_env: ParentEnv, option: str
) -> None:
    command = "review-request" if option == "--worker-runs" else "delegate"
    required = (
        (
            "--prs",
            "100",
            "--instruction-file",
            parent_env.note(),
            "--evidence-file",
            parent_env.note(),
        )
        if command == "review-request"
        else ("--child", "10")
    )
    result = parent_env.cli(command, *required, option, "override", ok=False)
    assert result.returncode == 2
    assert f"unrecognized arguments: {option}" in result.stderr


@pytest.mark.parametrize("action", ["approve", "investigate"])
def test_preflight_decision_paths(reserved: ParentEnv, action: str) -> None:
    p = reserved
    headings = (
        "確認した根拠",
        "指示との不一致",
        "実装案",
        "テスト設計",
        "制約・未確認事項",
        "親に決めてほしい点",
    )
    mismatch = (
        "親の旧指示は [skip ci]、現行規則と矛盾。"
        if action == "approve"
        else "saved_train_trajectoriesの実データ形式を現行loaderが拒否。"
    )
    contents = (
        "READMEと既存loaderを確認。",
        mismatch,
        "判断後に最小変更。",
        "既存unitを拡張。",
        "GPU予算未指定、起動しない。",
        "指示・データの不一致をどう扱うか。",
    )
    body = "\n\n".join(
        f"## {h}\n\n{c}" for h, c in zip(headings, contents, strict=True)
    )
    run(p, "--planning", MANUAL_PLANNING_FINAL=body)
    first = latest(p)
    answer = (
        "現行CI規則を使い、提案の範囲で実装する。"
        if action == "approve"
        else "実データのkeyとshapeを再確認し、再提出する。"
    )
    decision_id = json.loads(planning_answer(p, action, answer).stdout)["decision_id"]
    assert (
        json.loads(planning_answer(p, action, answer).stdout)["decision_id"]
        == decision_id
    )
    assert "worker_ended" in task(p)
    extra = p.root / "additional.md"
    extra.write_bytes("\n対象外の学習は起動しない。\r\n".encode())
    resume_answer(p, "--additional-instruction-file", str(extra))
    current = task(p)
    assert current["preflight"]["phase"] == (
        "implementing" if action == "approve" else "planning"
    )
    assert current["worker_runs"][-1]["preflight"]["decision_id"] == decision_id
    assert (
        current["preflight"]["turns"][-1]["snapshot"]["previous_turn_id"]
        == current["preflight"]["turns"][0]["snapshot"]["turn_id"]
    )
    prompts = [
        json.loads(line)["prompt"]
        for line in (p.root / "runner-prompts.jsonl").read_text().splitlines()
    ]
    assert answer in prompts[-1] and "## 親の追加指示" in prompts[-1]
    assert len(prompts) == 2
    assert all("PARENT_RESULT" in prompt for prompt in prompts)
    log_rows = [
        json.loads(Path(t["log"]["journal"]).read_text())
        for t in current["preflight"]["turns"]
    ]
    assert log_rows[0]["source"]["public_key"] == log_rows[1]["source"]["public_key"]
    assert log_rows[1]["files"]["instruction.md"] == answer
    assert "## 親の計画判断" not in log_rows[1]["files"]["instruction.md"]
    meta = json.loads(log_rows[1]["files"]["meta.json"])
    assert meta["instruction"]["additional_instructions"] == [
        "\n対象外の学習は起動しない。\r\n"
    ]
    assert meta["turn"]["phase"] == current["preflight"]["phase"]
    assert meta["worker"]["selected"] == {
        "model": WORKER_DEFAULT_MODEL,
        "effort": "max",
    }
    assert meta["decision"] == {"action": action, "source_sequence": 1}
    assert (
        json.loads((first / "result.json").read_text())["runtime"]
        == json.loads((latest(p) / "result.json").read_text())["runtime"]
    )


def test_parent_can_verify_artifacts_independent_of_planning_phase(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p, "--planning")
    tree = Path(task(p)["worktree"])
    (tree / "feature.txt").write_text("implementation\n")
    run_git(tree, "add", "feature.txt")
    run_git(tree, "commit", "-m", "implementation")
    gh = p.state()
    gh["prs"] = [p.pr(100, 10, run_git(tree, "rev-parse", "HEAD"), "codex/worker")]
    p.save(gh)
    item = json.loads(p.cli("reconcile").stdout)["tasks"][0]
    assert not item["artifacts_accepted"]
    manual(
        p,
        "record-result",
        "--child",
        "10",
        "--evidence-file",
        p.note("実差分とテストを親が確認した。"),
    )
    assert json.loads(p.cli("reconcile").stdout)["tasks"][0]["artifacts_accepted"]
    manual(
        p,
        "review-request",
        *p.review_flags(),
        "--prs",
        "100",
        "--instruction-file",
        p.note(),
        "--evidence-file",
        p.note(),
        "--wait",
        AGENT_AUTO_MERGE="0",
    )
    assert len(task(p)["worker_runs"]) == 1


def test_readonly_status_preserves_approved_worker_and_dependency(
    reserved: ParentEnv,
) -> None:
    p = reserved
    p.child("downstream", deps=[10])
    run(p, "--planning")
    planning_answer(p)
    resume_answer(p)
    tree = Path(task(p)["worktree"])
    (tree / "feature.txt").write_text("approved implementation\n")
    run_git(tree, "add", "feature.txt")
    run_git(tree, "commit", "-m", "approved implementation")
    gh = p.state()
    gh["prs"] = [p.pr(100, 10, run_git(tree, "rev-parse", "HEAD"), "codex/worker")]
    p.save(gh)
    ended(p)
    before = store(p).read_data()
    for identity in ("", "other-viewer"):
        response = p.cli(
            "status", extra={"CLAUDE_CODE_SESSION_ID": identity, "CODEX_SESSION_ID": ""}
        )
        visible = json.loads(response.stdout)
        assert not visible["current_session_is_owner"]
        assert visible["tasks"]["10"]["worker_phase"]["phase"] == "implementing"
        downstream = next(
            item for item in visible["launch_plan"]["tasks"] if item["child"] == 11
        )
        assert "dependency_planning_unapproved" not in {
            reason["code"] for reason in downstream["reasons"]
        }
        assert downstream["stacked_on"][0]["pr"] == 100
        assert store(p).read_data() == before


def test_input_change_is_observed_without_forced_replanning(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p, "--planning")
    planning_answer(p)
    resume_answer(p)
    first = task(p)["delegation_id"]
    data = p.state()
    data["issues"]["10"]["body"] += "\n\n## 説明\n順序を整理した。\n"
    p.save(data)
    status = json.loads(p.cli("status").stdout)["tasks"]["10"]["worker_phase"]
    assert status["inputs_changed"] and status["phase"] == "implementing"
    run(p, "--resume")
    assert task(p)["delegation_id"] == first
    assert len(task(p)["worker_runs"]) == 3


@pytest.mark.parametrize("started", [False, True])
def test_legacy_phase_records_are_optional_for_continuation(
    reserved: ParentEnv, started: bool
) -> None:
    p = reserved
    if started:
        run(p)
    with store(p).locked() as registry:
        registry.parents["o/r#1"]["tasks"]["10"].pop("preflight")
        registry.save()
    before = store(p).read_data()
    p.cli("status")
    assert store(p).read_data() == before
    run(p, *(["--resume"] if started else []))
    assert task(p)["preflight"]["decisions"] == []


def test_named_helpers_share_issue_but_have_separate_runtime_and_commit(
    reserved: ParentEnv,
) -> None:
    p = reserved
    primary = task(p)
    remote = p.state()
    remote["prs"].append(p.pr(100, 10, branch=primary["branch"]))
    p.save(remote)
    tree = p.worktree("quality")
    args = (
        "delegate",
        "--reserve-only",
        "--child",
        "10",
        "--agent",
        "codex",
        "--branch",
        "codex/quality",
        "--worktree",
        str(tree),
    )
    p.cli(*args, "--worker", "quality")
    assert "dedicated" in p.cli(*args, "--worker", "duplicate", ok=False).stderr
    assert "--worker is required" in run(p, ok=False).stderr
    run(p, "--worker", "quality")
    saved = task(p)
    assert saved["delegation_id"] == primary["delegation_id"]
    assert not saved["worker_runs"]
    helper = saved["helpers"]["quality"]
    assert helper["worker_ended"]["delegation_id"] == helper["delegation_id"]
    assert helper["worker_runs"][-1]["model"] == WORKER_DEFAULT_MODEL
    wait = json.loads(
        manual(p, "fixture-observe", "--child", "10", "--worker", "quality").stdout
    )
    assert wait["delegation_id"] == helper["delegation_id"]
    another = p.worktree("verify")
    p.cli(*delegation_args(another), "--worker", "verify")
    run(p, "--worker", "verify")
    run(p, "--worker", "quality", "--resume")
    assert len(task(p)["helpers"]["quality"]["worker_runs"]) == 2
    assert len(task(p)["helpers"]["verify"]["worker_runs"]) == 1
    assert len(p.state()["prs"]) == 1
    # Two helpers may legitimately touch the same path. Only the integration
    # checkout sees the conflict, and its owner can resolve it before merging.
    integration = Path(primary["worktree"])
    for checkout, value in ((tree, "measurement"), (another, "verification")):
        (checkout / "evidence.txt").write_text(value)
        run_git(checkout, "add", "evidence.txt")
        run_git(checkout, "commit", "-m", value)
    run_git(integration, "cherry-pick", run_git(tree, "rev-parse", "HEAD"))
    conflict = subprocess.run(
        ["git", "cherry-pick", run_git(another, "rev-parse", "HEAD")],
        cwd=integration,
        capture_output=True,
    )
    assert conflict.returncode == 1 and "evidence.txt" in run_git(
        integration, "diff", "--name-only", "--diff-filter=U"
    )
    (integration / "evidence.txt").write_text("measurement and verification")
    run_git(integration, "add", "evidence.txt")
    run_git(integration, "cherry-pick", "--continue")
    assert (tree / "evidence.txt").read_text() == "measurement"
    assert (another / "evidence.txt").read_text() == "verification"


def test_retired_creator_handoff_reuses_branch_without_resuming_astra(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p)
    old_run = latest(p)
    previous = task(p)
    # Materialize the old runner contract as it existed before the Sol-only pin.
    settings = importlib.import_module("lib.agent_settings").resolve(
        previous_config(p.root / "old.conf", worker_model=OLD_ASTRA),
        "codex",
        None,
        OLD_ASTRA,
        None,
        "write",
    )
    for filename in ("result.json", "invocation.json"):
        file = old_run / filename
        saved = json.loads(file.read_text())
        saved["contract"]["settings"] = settings
        file.write_text(json.dumps(saved))
    update(p, model=OLD_ASTRA)
    remote = p.state()
    remote["prs"].append(p.pr(100, 10, branch=previous["branch"]))
    p.save(remote)
    assert run(p, "--resume", ok=False).returncode != 0
    args = delegation_args(Path(previous["worktree"]))
    result = manual(
        p,
        *args,
        "--handoff-from-astra",
        previous["delegation_id"],
        "--restart-evidence-file",
        p.note("同じPRの未処理majorをSolに引き継ぐ。"),
    )
    assert json.loads(result.stdout)["action"] == "launch"
    run(p)
    current = task(p)
    assert (
        current["model"] == WORKER_DEFAULT_MODEL
        and current["delegation_id"] != previous["delegation_id"]
    )
    assert current["astra_handoff"]["from"] == previous["delegation_id"]
    assert current["astra_handoff"]["prs"] == [100]
    assert latest(p) != old_run and old_run.is_dir()
    assert len(current["worker_runs"]) == 2
    assert current["worker_runs"][-1]["kind"] == "initial"


def test_from_commit_prepares_and_starts_separate_manual_workers(
    parent_env: ParentEnv,
) -> None:
    from tests.e2e.agents_ops.test_worker_followup import FAKE_SERVICE

    p = parent_env
    p.agreed()
    p.child("worker")
    p.child("another-worker")
    for name in ("data", "outputs", "ckpt", ".venv"):
        (p.repo / name).mkdir(exist_ok=True)
    python = p.repo / ".venv/bin/python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)

    # The CLI loads storage config from its own runtime. Point a private copy
    # at the test mirror and run the CLI as a development launch of that tree.
    ops = p.repo / ".agents/ops"
    shutil.copytree(OPS, ops, ignore=shutil.ignore_patterns("__pycache__", "target"))
    place_registry(p.repo)
    mount = p.root / "E"
    config = ops / "storage_tier/config.toml"
    config.write_text(
        "\n".join(
            f"mirror_mount = {json.dumps(str(mount))}"
            if line.startswith("mirror_mount =")
            else line
            for line in config.read_text().splitlines()
        )
        + "\n"
    )
    local_outputs = p.repo / ".worktree-outputs"
    mirror_outputs = mount / p.repo.relative_to("/") / local_outputs.name
    mirror_outputs.mkdir(parents=True)
    local_outputs.symlink_to(mirror_outputs, target_is_directory=True)

    # Worker log capture checks the prompt against the launched tree's HEAD.
    run_git(p.repo, "add", "--", ".agents/ops/parent/worker_prompt.md")
    run_git(p.repo, "commit", "-m", "record worker prompt in fixture")
    p.env["PYTHONPATH"] = str(ops)
    p.env.update(dev_source(p.repo))
    base = run_git(p.repo, "rev-parse", "HEAD")
    run_git(p.repo, "update-ref", "refs/remotes/origin/main", base)
    service = p.root / "bin/systemd-run"
    service.write_text(f"#!{sys.executable}\n" + FAKE_SERVICE)
    service.chmod(0o700)
    runner = p.root / "fake-runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        + Path(__file__).with_name("fake_manual_worker_runner.py").read_text()
    )
    runner.chmod(0o700)
    p.env.update(
        FAKE_SERVICE_ROOT=str(p.root),
        FAKE_SERVICE_HTTP_BOOTSTRAP=str(
            OPS.parents[1] / "tests/support/agents_ops/http_bootstrap"
        ),
        MANUAL_STATE_DIR=str(state_dir(p)),
        MANUAL_PARENT_KEY="o/r#1",
        MANUAL_RUNNER_CALLS=str(p.root / "runner-calls.jsonl"),
        MANUAL_RUNNER_PROMPTS=str(p.root / "runner-prompts.jsonl"),
        MANUAL_FINAL_SEQUENCE=json.dumps(
            ['完了。\nPARENT_RESULT {"schema_version":1,"state":"done","wait":null}']
        ),
    )
    calls = []
    extra = "Compare recorded observations."
    for child, worker in ((10, "primary"), (10, "quality"), (11, "primary")):
        args: tuple[str, ...] = ("delegate", "--child", str(child), "--worker", worker)
        if worker == "quality":
            args += ("--from", base, "--instruction-file", p.note(extra))
        first = json.loads(p.cli(*args).stdout)
        assert first["launch_state"] == "started"
        assert json.loads(p.cli(*args).stdout)["run_id"] == first["run_id"]
        calls.append(first["run_id"])
        checkout = p.repo / ".claude/worktrees" / f"parent-1-issue-{child}-{worker}"
        assert run_git(checkout, "rev-parse", "HEAD") == base
        assert (checkout / ".venv").resolve() == p.repo / ".venv"
        output = checkout / "outputs"
        assert output.readlink() == local_outputs / checkout.name
        assert output.resolve(strict=True) == mirror_outputs / checkout.name
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 3
    events = [
        json.loads(p.cli("receive-worker", "--timeout", "10").stdout)["event"]
        for _ in calls
    ]
    assert {(event["child"], event["worker"]) for event in events} == {
        (10, "primary"),
        (10, "quality"),
        (11, "primary"),
    }
    assert len({event["id"] for event in events}) == 3
    assert p.cli("receive-worker", "--timeout", "0", ok=False).returncode == 124
    prompts = [
        json.loads(line)["prompt"]
        for line in (p.root / "runner-prompts.jsonl").read_text().splitlines()
    ]
    assert extra not in prompts[0] and extra in prompts[1]
