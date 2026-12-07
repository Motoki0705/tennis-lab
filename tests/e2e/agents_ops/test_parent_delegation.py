"""Public delegation and receipt through a separate worker service."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

from tests.e2e.agents_ops.test_manual_worker_runs import (  # noqa: F401
    latest,
    reserved,
    state_dir,
    task,
    update,
)
from tests.e2e.agents_ops.test_parent_session import ParentEnv, parent_env  # noqa: F401
from tests.e2e.agents_ops.test_worker_followup import service as service
from tests.e2e.agents_ops.test_worker_receipt import connected, listening, message


def install_runner(p: ParentEnv) -> None:
    runner = p.root / "fake-runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        + Path(__file__).with_name("fake_manual_worker_runner.py").read_text()
    )
    runner.chmod(0o700)


@pytest.mark.parametrize("engine", ["claude", "codex"])
def test_delegate_returns_on_start_and_receive_delivers_once(
    service: ParentEnv,
    engine: str,
) -> None:
    p = service
    if engine == "codex":
        note = p.note("保存済みworktreeをCodexの手動親へ引き継ぐ。")
        p.cli("handoff", "--note-file", note)
        p.env.pop("CLAUDE_CODE_SESSION_ID")
        p.env["CODEX_SESSION_ID"] = "fixture-codex-parent"
        p.cli("handoff", "--accept", "--note-file", note)
    install_runner(p)
    report = {
        "schema_version": 2,
        "state": "done",
        "wait": None,
        "pr": 123,
        "head": "a" * 40,
        "verification": [{"status": "passed", "summary": "回帰1件通過"}],
    }
    with tempfile.TemporaryDirectory(prefix="worker-launch-") as short:
        address = Path(short) / "start.sock"
        with listening(address) as gate:
            env = {
                "MANUAL_STATE_DIR": str(state_dir(p)),
                "MANUAL_PARENT_KEY": "o/r#1",
                "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
                "MANUAL_RUNNER_PROMPTS": str(p.root / "runner-prompts.jsonl"),
                "MANUAL_STARTUP_SOCKET": str(address),
                "MANUAL_FINAL_SEQUENCE": json.dumps(
                    ["作業完了。\n\nPARENT_RESULT " + json.dumps(report)] * 3
                ),
            }
            if engine == "codex":
                env["FAKE_LAUNCH_CONFLICT"] = "1"
                refused = p.cli(
                    "delegate",
                    "--child",
                    "10",
                    extra={**env, "FAKE_LAUNCH_SERVICE_REFUSED": "1"},
                    ok=False,
                )
                failure = json.loads(refused.stdout)
                assert refused.returncode == 2
                assert failure["applied"] == "request_saved"
                (recovery,) = failure["next_actions"]
                assert recovery["command"] == "delegate" and recovery["repeat_request"]
                assert recovery["purpose"] and "delegate --child 10" in recovery["shell"]
            started = json.loads(p.cli("delegate", "--child", "10", extra=env).stdout)
            assert started["launch_state"] == "started"
            if engine == "codex":
                assert started["launch_id"] == failure["launch_id"]
            with connected(gate) as connection:
                assert message(connection) == b"started\n"
                repeated = json.loads(
                    p.cli("delegate", "--child", "10", extra=env).stdout
                )
                assert repeated["run_id"] == started["run_id"]
                timed = p.cli("receive-worker", "--timeout", "0", ok=False)
                assert (
                    timed.returncode == 124
                    and json.loads(timed.stdout)["event"] is None
                )
                connection.sendall(b"F")

        received = json.loads(p.cli("receive-worker", "--timeout", "15").stdout)
        event = received["event"]
        assert event["kind"] == "worker_result"
        assert (event["child"], event["pr"], event["head"]) == (10, 123, "a" * 40)
        assert event["verification"] == report["verification"]
        assert event["final_report"].startswith("作業完了。")
        assert received["next_actions"][0]["command"] == "review-request"
        assert p.cli("receive-worker", "--timeout", "0", ok=False).returncode == 124
        replayed = json.loads(
            p.cli("receive-worker", "--result-id", event["id"]).stdout
        )
        assert replayed["status"] == "already_received"
        assert replayed["event"] == event
    prompts = (p.root / "runner-prompts.jsonl").read_text().splitlines()
    assert len(prompts) == 1
    prompt = json.loads(prompts[0])["prompt"]
    assert "親の具体的な指示" not in prompt
    assert "担当issueの原文" in prompt
    assert "## Acceptance checklist" in prompt
    if engine == "codex":
        assert (p.root / "conflict-injected").is_file()
        del env["MANUAL_STARTUP_SOCKET"]
        reply = "報告を確認した。受入条件の回帰を追加で確認する。"
        command = (
            "delegate",
            "--child",
            "10",
            "--resume",
            "--instruction-file",
            p.note(reply),
        )
        anchored = (*command, "--result-id", event["id"])
        p.cli(*anchored, extra=env)  # The caller lost its startup reply.
        next_result = json.loads(p.cli("receive-worker", "--timeout", "15").stdout)[
            "event"
        ]
        continued = json.loads(p.cli(*anchored, extra=env).stdout)
        assert continued["launch_state"] == "started"
        assert continued["delegation_id"] == started["delegation_id"]
        assert continued["run_id"] != started["run_id"]
        assert next_result["id"] != event["id"]
        assert continued["run_dir"] == next_result["run_dir"]
        refused = p.cli(*command, extra=env, ok=None)
        assert refused.returncode == 2 and "--result-id" in refused.stdout
        assert len(task(p)["worker_runs"]) == 2
        assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 2
        saved = json.loads((Path(continued["run_dir"]) / "result.json").read_text())
        assert saved["previous_run"] == started["run_dir"]
        assert reply in (Path(continued["run_dir"]) / "prompt.md").read_text()


@pytest.mark.parametrize("exit_evidence", ["pid_identity", "reaped"])
def test_cancel_unstarted_launch_closes_log_and_retries_same_delegation(
    service: ParentEnv, exit_evidence: str
) -> None:
    p = service
    install_runner(p)
    env = {
        "MANUAL_STATE_DIR": str(state_dir(p)),
        "MANUAL_PARENT_KEY": "o/r#1",
        "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
    }
    command = ("delegate", "--child", "10")
    failed = p.cli(*command, ok=False, extra={**env, "MANUAL_PREFLIGHT_FAILURE": "1"})
    output = json.loads(failed.stdout)
    assert output["exit_code"] == failed.returncode == 2
    assert output["launch_state"] == "runtime_unconfirmed"
    current = task(p)
    directory = latest(p)
    assert output["run_dir"] == str(directory) and not directory.exists()
    assert "worker_ended" not in current
    log = Path(current["preflight"]["turns"][-1]["log"]["journal"])
    assert json.loads(log.read_text())["stage"] == "awaiting_final"
    assert p.cli(*command, extra=env, ok=False).returncode == 2
    assert task(p) == current
    inspection = json.loads(p.cli("worker-diagnostics", "--child", "10").stdout)
    assert inspection["run_dir"] == str(directory)
    assert inspection["result"] == "runtime_unconfirmed"

    launcher = current["manual_launcher"]
    if exit_evidence == "pid_identity":
        assert launcher["process"] is not None
        launcher.pop("exit_code")
    else:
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

    restarted = json.loads(p.cli(*command, extra=env).stdout)
    assert restarted["launch_id"] == output["launch_id"]
    assert (
        restarted["delegation_id"]
        == current["delegation_id"]
        == cancelled["delegation_id"]
    )
    assert restarted["run_dir"] != str(directory) and not directory.exists()
    event = json.loads(p.cli("receive-worker", "--timeout", "10").stdout)["event"]
    assert event["run_dir"] == restarted["run_dir"] and event["result"] == "done"
    status = p.cli("worker-log-status", "--child", "10", "--turn", "1", ok=False)
    (old,) = json.loads(status.stdout)["logs"]
    assert (old["state"], old["stage"], old["error"]) == (
        "worker_failed",
        "not_started",
        "runner_not_started",
    )
