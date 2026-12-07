"""Public delegation and receipt through a separate worker service."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

from tests.e2e.agents_ops.test_manual_worker_runs import (  # noqa: F401
    reserved,
    state_dir,
)
from tests.e2e.agents_ops.test_parent_session import ParentEnv, parent_env  # noqa: F401
from tests.e2e.agents_ops.test_wait_worker import connected, listening, message
from tests.e2e.agents_ops.test_worker_followup import service as service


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
    runner = p.root / "fake-runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        + Path(__file__).with_name("fake_manual_worker_runner.py").read_text()
    )
    runner.chmod(0o700)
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
                    ["作業完了。\n\nPARENT_RESULT " + json.dumps(report)] * 2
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
                assert failure["next_actions"] == [
                    {"command": "delegate", "repeat_request": True}
                ]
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
        continued = json.loads(
            p.cli(
                "delegate",
                "--child",
                "10",
                "--resume",
                "--result-id",
                event["id"],
                "--instruction-file",
                p.note(reply),
                extra=env,
            ).stdout
        )
        assert continued["launch_state"] == "started"
        assert continued["delegation_id"] == started["delegation_id"]
        assert continued["run_id"] != started["run_id"]
        next_result = json.loads(p.cli("receive-worker", "--timeout", "15").stdout)[
            "event"
        ]
        assert next_result["id"] != event["id"]
        saved = json.loads((Path(continued["run_dir"]) / "result.json").read_text())
        assert saved["previous_run"] == started["run_dir"]
        assert reply in (Path(continued["run_dir"]) / "prompt.md").read_text()
