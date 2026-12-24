"""Research output and cleanup contracts against offline CLIs, disposable git and real processes."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.runtime_dev import INJECTED, use_repository
from tests.support.d_capacity import GIB, set_available

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / ".agents/ops/lib/research_run.sh"
FAKE = Path(__file__).with_name("fake_agent_cli.py")


class Harness:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.work = root / "work"
        self.work.mkdir()
        self.env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "CODEX_HOME": str(root / "codex-home"),
            "CODEX_SQLITE_HOME": str(root / "codex-db"),
            "CLAUDE_CONFIG_DIR": str(root / "claude-home"),
            "FAKE_ARGS": str(root / "args.txt"),
            "FAKE_CWD": str(root / "cwd.txt"),
            "FAKE_ENV": str(root / "env.json"),
            "FAKE_CHILD": str(root / "child.pid"),
        }
        self.git("init", "-q", "-b", "test-branch")
        self.git(
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        )
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name in ("claude", "codex"):
            path = bin_dir / name
            path.write_bytes(FAKE.read_bytes())
            path.chmod(0o700)
        self.env["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]

    def git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=self.work,
            env=self.env,
            check=True,
            capture_output=True,
        )

    def cmd(
        self,
        name: str = "initial",
        *,
        agent: str = "codex",
        action: str = "run",
        prompt: str = "implementation task\n",
        extra: tuple[str, ...] = (),
    ) -> list[str]:
        prompt_path = self.root / f"{name}-prompt.md"
        prompt_path.write_text(prompt)
        return [
            "bash",
            str(RUNNER),
            action,
            "--profile",
            "event_vlm" if agent == "codex" else "research_knowledge",
            "--cwd",
            str(self.work if agent == "codex" else self.root),
            "--prompt-file",
            str(prompt_path),
            "--run-dir",
            str(self.root / name),
            *extra,
        ]

    def run(
        self, name: str = "initial", *, scenario: str = "success", **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.cmd(name, **kwargs),
            env={**self.env, "FAKE_SCENARIO": scenario},
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )

    def result(self, name: str = "initial") -> dict[str, Any]:
        value: dict[str, Any] = json.loads(
            (self.root / name / "result.json").read_text()
        )
        return value

    def args(self) -> list[str]:
        return (self.root / "args.txt").read_text().splitlines()

    def query(
        self, action: str, name: str = "initial", *, extra: tuple[str, ...] = ()
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(RUNNER), action, "--run-dir", str(self.root / name), *extra],
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )


def test_agent_exec_refuses_new_capacity_and_keeps_status_available(
    h: Harness, fake_d_drive: Path
) -> None:
    set_available(fake_d_drive, 20 * GIB - 1)
    refused = h.run()
    assert refused.returncode == 75
    assert "21474836479 bytes available" in refused.stderr
    assert not Path(h.env["FAKE_ARGS"]).exists()
    record = h.result()
    assert record["turn_end_reason"] == "capacity_blocked"
    assert not record["agent_spawned"]
    assert record["cleanup_complete"] is True
    status = h.query("status")
    assert status.returncode == 0
    assert json.loads(status.stdout)["agent_alive"] is False


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


@pytest.mark.parametrize("scenario", ["success", "web_search", "malformed"])
def test_event_receipts_match_exact_cli_bytes_and_utc_receive_times(
    h: Harness, scenario: str
) -> None:
    from datetime import UTC, datetime

    before = datetime.now(UTC)
    proc = h.run(scenario=scenario)
    after = datetime.now(UTC)
    assert proc.returncode == (1 if scenario == "malformed" else 0), proc.stderr
    raw = (h.root / "initial/events.jsonl").read_bytes()
    path = h.root / "initial/event-receipts.jsonl"
    receipts = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(receipts) == len([line for line in raw.splitlines() if line.strip()])
    end = 0
    for receipt in receipts:
        assert receipt["schema_version"] == 1
        assert receipt["event_start"] == end
        end = receipt["event_end"]
        line = raw[receipt["event_start"] : end].removesuffix(b"\n")
        assert receipt["sha256"] == hashlib.sha256(line).hexdigest()
        when = datetime.fromisoformat(receipt["received_at"])
        offset = when.utcoffset()
        assert offset is not None and offset.total_seconds() == 0
        assert before <= when <= after
    assert end == len(raw)
    assert path.stat().st_mode & 0o077 == 0
    if scenario == "web_search":
        assert b'"id":"item_1","type":"web_search","id":"exec-search"' in raw


@pytest.fixture
def output_schema(h: Harness) -> Path:
    path = h.root / "response.schema.json"
    path.write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
                "additionalProperties": False,
            },
            indent=2,
        )
    )
    return path


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_json_schema_is_pinned_passed_and_validated(
    h: Harness, output_schema: Path, agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_repository(monkeypatch, h.root)
    out = h.root / "accepted.json"
    proc = h.run(
        agent=agent, extra=("--json-schema", output_schema.name, "--out", str(out))
    )
    assert proc.returncode == 0, proc.stderr
    runtime = h.root / "initial"
    pinned = runtime / "output-schema.json"
    assert pinned.read_bytes() == output_schema.read_bytes()
    assert pinned.stat().st_mode & 0o077 == 0
    result = h.result()
    expected = hashlib.sha256(output_schema.read_bytes()).hexdigest()
    assert result["contract"]["json_schema_sha256"] == expected
    invocation = json.loads((runtime / "invocation.json").read_text())
    assert invocation["contract"] == result["contract"]
    args = h.args()
    if agent == "claude":
        assert json.loads(args[args.index("--json-schema") + 1]) == json.loads(
            output_schema.read_text()
        )
        assert "--output-schema" not in args
        assert "I'm writing" in (runtime / "events.jsonl").read_text()
    else:
        assert args[args.index("--output-schema") + 1] == str(pinned)
    assert json.loads((runtime / "final.md").read_text()) == {
        "message": "implementation task"
    }
    assert out.read_bytes() == (runtime / "final.md").read_bytes()


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize("declare_dialect", [False, True])
def test_schema_defaults_to_draft_seven_and_honors_its_dependencies(
    h: Harness, output_schema: Path, agent: str, declare_dialect: bool
) -> None:
    schema = json.loads(output_schema.read_text())
    if declare_dialect:
        schema["$schema"] = "http://json-schema.org/draft-07/schema#"
    # Draft 2020-12 ignores this draft-07 keyword.
    schema["dependencies"] = {
        "message": {"properties": {"message": {"const": "allowed"}}}
    }
    output_schema.write_text(json.dumps(schema))
    accepted = h.run(
        "accepted",
        agent=agent,
        prompt="allowed",
        extra=("--json-schema", str(output_schema)),
    )
    assert accepted.returncode == 0, accepted.stderr
    refused = h.run(
        "refused",
        agent=agent,
        prompt="denied",
        extra=("--json-schema", str(output_schema)),
    )
    assert refused.returncode == 1, refused.stderr
    assert h.result("refused")["turn_end_reason"] == "invalid_output"
    assert "does not match --json-schema" in h.result("refused")["error"]


@pytest.mark.parametrize("draft", ["2019-09", "2020-12"])
def test_claude_incompatible_schema_dialect_is_rejected_before_launch(
    h: Harness, output_schema: Path, draft: str
) -> None:
    schema = json.loads(output_schema.read_text())
    schema["$schema"] = f"https://json-schema.org/draft/{draft}/schema"
    output_schema.write_text(json.dumps(schema))
    proc = h.run(agent="claude", extra=("--json-schema", str(output_schema)))
    assert proc.returncode == 2
    assert "Claude CLI (Ajv default)" in proc.stderr and "draft-07" in proc.stderr
    assert schema["$schema"] in proc.stderr
    assert not (h.root / "initial").exists() and not (h.root / "args.txt").exists()


def test_fake_claude_reproduces_draft_202012_refusal_before_first_event(
    h: Harness,
) -> None:
    proc = subprocess.run(
        [
            str(h.root / "bin/claude"),
            "--json-schema",
            '{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object"}',
        ],
        env=h.env,
        input="",
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 1 and proc.stdout == ""
    assert (
        'no schema with key or ref "https://json-schema.org/draft/2020-12/schema"'
        in proc.stderr
    )


def test_unanticipated_cli_schema_refusal_is_failed_with_stderr_evidence(
    h: Harness, output_schema: Path
) -> None:
    out = h.root / "accepted.json"
    proc = h.run(
        agent="claude",
        scenario="schema_cli_error",
        extra=("--json-schema", str(output_schema), "--out", str(out)),
    )
    assert proc.returncode == 1, proc.stderr
    result = h.result()
    assert result["result"] == "failed" and result["turn_end_reason"] == "cli_error"
    assert result["cli_exit_code"] == 1 and result["task_success"] is None
    assert (
        result["runtime"]["session_id"] is None and result["cleanup_complete"] is True
    )
    assert (
        'no schema with key or ref "https://json-schema.org/draft/2020-12/schema"'
        in result["error"]
    )
    assert (h.root / "initial/stderr.log").read_text().strip() in result["error"]
    assert (h.root / "initial/events.jsonl").read_bytes() == b""
    assert not out.exists() and not (h.root / "initial/final.md").exists()


@pytest.mark.parametrize(
    ("agent", "scenario"),
    [
        ("claude", "schema_missing"),
        ("claude", "schema_mismatch"),
        ("claude", "schema_null"),
        ("claude", "schema_retries"),
        ("codex", "schema_missing"),
        ("codex", "schema_mismatch"),
        ("codex", "schema_preamble"),
        ("codex", "different_final"),
    ],
)
def test_invalid_structured_output_never_completes_or_copies_out(
    h: Harness, output_schema: Path, agent: str, scenario: str
) -> None:
    out = h.root / "accepted.json"
    proc = h.run(
        agent=agent,
        scenario=scenario,
        extra=("--json-schema", str(output_schema), "--out", str(out)),
    )
    assert proc.returncode == 1, proc.stderr
    result = h.result()
    assert (
        result["result"] == "failed" and result["turn_end_reason"] == "invalid_output"
    )
    assert not out.exists()
    assert (h.root / "initial/events.jsonl").is_file()


@pytest.mark.parametrize(
    "schema",
    [
        "{broken",
        '{"type":"object","type":"object"}',
        "[]",
        '{"type":42}',
        '{"$schema":"https://example.invalid/unknown"}',
    ],
)
def test_invalid_schema_fails_before_launch(
    h: Harness, output_schema: Path, schema: str
) -> None:
    output_schema.write_text(schema)
    proc = h.run(extra=("--json-schema", str(output_schema)))
    assert proc.returncode == 2
    assert not (h.root / "initial").exists() and not (h.root / "args.txt").exists()


def test_unpinned_schema_reference_fails_without_fetch(
    h: Harness, output_schema: Path
) -> None:
    output_schema.write_text('{"$ref":"https://example.invalid/unpinned"}')
    proc = h.run(extra=("--json-schema", str(output_schema)))
    assert proc.returncode == 1, proc.stderr
    assert h.result()["turn_end_reason"] == "invalid_output"
    assert "not pinned/resolvable" in h.result()["error"]


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_parent_identity_removed_and_public_output_contains_no_local_identity(
    h: Harness, agent: str
) -> None:
    h.env.update(
        CLAUDE_CODE_SESSION_ID="private-parent-session",
        CLAUDECODE="1",
        CODEX_THREAD_ID="private-parent-thread",
        CODEX_SESSION_ID="private-root-session",
    )
    proc = h.run(agent=agent)
    assert proc.returncode == 0, proc.stderr
    environment = json.loads((h.root / "env.json").read_text())
    assert (
        not {
            "CLAUDE_CODE_SESSION_ID",
            "CLAUDECODE",
            "CODEX_THREAD_ID",
            "CODEX_SESSION_ID",
        }
        & environment.keys()
    )
    assert environment["AGENT_RUNTIME_TASK_ID"] == h.result()["prompt_sha256"]
    assert environment["AGENT_RUNTIME_RUN_DIR"] == str(h.root / "initial")
    public = proc.stdout + h.query("status").stdout
    assert "private-" not in public and str(h.root) not in public
    assert "session_id" not in public and "runtime_errors" not in public


@pytest.mark.parametrize("agent", ["codex", "claude"])
@pytest.mark.parametrize("kind", ["missing", "file", "broken_link", "symlink_loop"])
def test_invalid_read_dir_is_rejected_before_launch(
    h: Harness, agent: str, kind: str
) -> None:
    invalid = h.root / "invalid"
    if kind == "file":
        invalid.write_text("input file\n")
    elif kind == "broken_link":
        invalid.symlink_to(h.root / "missing", target_is_directory=True)
    elif kind == "symlink_loop":
        invalid.symlink_to(invalid, target_is_directory=True)
    proc = h.run(
        agent=agent,
        extra=("--read-dir", str(h.root), "--read-dir", str(invalid)),
    )
    assert proc.returncode == 2 and "--read-dir" in proc.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "initial").exists()


@pytest.mark.parametrize(
    ("scenario", "reason", "code"),
    [
        ("malformed", "invalid_output", 1),
        ("malformed_and_wait", "invalid_output", 1),
        ("duplicate_keys", "invalid_output", 1),
        ("missing_completion", "invalid_output", 1),
        ("different_final", "invalid_output", 1),
        ("quota", "usage_limit", 1),
        ("exit_error", "cli_error", 7),
        ("wrong_model", "metadata_error", 1),
        ("wrong_effort", "metadata_error", 1),
        ("missing_transcript", "metadata_error", 1),
        ("corrupt_transcript", "metadata_error", 1),
        ("invalid_usage", "invalid_output", 1),
        ("leftover", "descendants_reaped", 1),
        ("detached_leftover", "descendants_reaped", 1),
    ],
)
def test_failed_turns_preserve_evidence_and_never_claim_task_success(
    h: Harness, scenario: str, reason: str, code: int
) -> None:
    proc = h.run(scenario=scenario)
    assert proc.returncode == code, proc.stderr
    result = h.result()
    assert result["turn_end_reason"] == reason
    assert result["result"] == "failed" and result["task_success"] is None
    if scenario == "malformed_and_wait":
        # The runner sent this signal after a parser failure. It is cleanup,
        # rather than a CLI signal that caused the turn to fail.
        assert result["cli_exit_signal"] == signal.SIGTERM
        assert result["cli_exit_code"] == -signal.SIGTERM
    elif scenario == "exit_error":
        assert result["cli_exit_signal"] is None
    assert (h.root / "initial/events.jsonl").exists()
    assert (h.root / "initial/stderr.log").exists()
    assert result["runtime"]["session_id"]
    if scenario in {"leftover", "detached_leftover"}:
        assert not process_alive(int((h.root / "child.pid").read_text()))


@pytest.mark.parametrize(
    ("agent", "scenario", "signum"),
    [
        ("codex", "signal_before_session", signal.SIGTERM),
        ("codex", "web_search_signal", signal.SIGTERM),
        ("codex", "runtime_error_signal", signal.SIGTERM),
        ("codex", "signal_after_completion", signal.SIGKILL),
        ("claude", "schema_retries_signal", signal.SIGTERM),
    ],
)
def test_cli_signal_takes_precedence_over_incomplete_failed_or_completed_output(
    h: Harness, output_schema: Path, agent: str, scenario: str, signum: int
) -> None:
    out = h.root / "accepted.json"
    proc = h.run(
        agent=agent,
        scenario=scenario,
        extra=("--json-schema", str(output_schema), "--out", str(out)),
    )
    assert proc.returncode == 128 + signum, proc.stderr
    result = h.result()
    assert result["result"] == "failed" and result["task_success"] is None
    assert result["turn_end_reason"] == "cli_signal"
    assert result["cli_exit_code"] == -signum
    assert result["cli_exit_signal"] == signum
    assert result["cleanup_complete"] is True
    assert f"signal {signum}" in result["error"]
    assert not out.exists()
    assert json.loads(proc.stdout)["turn_end_reason"] == "cli_signal"
    raw = (h.root / "initial/events.jsonl").read_bytes()
    if scenario == "web_search_signal":
        assert b'"type":"web_search"' in raw
    elif scenario == "signal_before_session":
        assert raw == b"" and result["runtime"]["session_id"] is None


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_whitespace_final_is_not_a_completed_turn(h: Harness, agent: str) -> None:
    proc = h.run(agent=agent, prompt=" \n")
    assert proc.returncode == 1 and "empty final message" in proc.stderr
    assert h.result()["turn_end_reason"] == "invalid_output"


def test_stdin_entry(h: Harness) -> None:
    cmd = h.cmd()
    cmd[cmd.index("--prompt-file") + 1] = "-"
    proc = subprocess.run(
        cmd,
        env=h.env,
        text=True,
        input="stdin task\n",
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert Path(h.result()["final_path"]).read_text() == "stdin task\n"


def process_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rindex(")") + 2 :].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def wait_child(h: Harness, name: str = "initial") -> int:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if (h.root / "child.pid").exists() and (h.root / name / "result.json").exists():
            result = h.result(name)
            # A child can start before the runner persists its process/session.
            # Crash only after those identities are available for stop recovery.
            if result["process"] is not None and result["runtime"]["session_id"]:
                return int((h.root / "child.pid").read_text())
        time.sleep(0.05)
    raise AssertionError(
        "fake child and recorded runner identities did not become ready"
    )


@pytest.mark.parametrize("scenario", ["hang", "closed_stdout", "detached"])
def test_timeout_reaps_uncooperative_descendants(h: Harness, scenario: str) -> None:
    proc = h.run(scenario=scenario, extra=("--timeout", "1"))
    assert proc.returncode == 124, proc.stderr
    assert h.result()["turn_end_reason"] == "timeout"
    assert h.result()["cli_exit_signal"] == signal.SIGKILL
    assert not process_alive(int((h.root / "child.pid").read_text()))


@pytest.mark.parametrize("operation", ["stop", "signal", "repeated-signal"])
def test_stop_and_signal_recovery(h: Harness, operation: str) -> None:
    repeated = h.root / "second-stop-signal"
    if operation == "repeated-signal":
        # Keep the real entry, capture and process-group cleanup. A profile
        # hook schedules another ordinary stop exactly after capture returns,
        # before the caller can persist the terminal result.
        hook = h.root / "stop-hook"
        hook.mkdir()
        (hook / "sitecustomize.py").write_text(
            "import os, signal, sys\n"
            "from pathlib import Path\n"
            "def stop_after_capture(frame, event, value):\n"
            "    if event == 'return' and frame.f_code.co_name == 'capture' and "
            "Path(frame.f_code.co_filename).name in "
            "{'research_run.py', 'research_run_impl.py'}:\n"
            "        sys.setprofile(None)\n"
            f"        Path({str(repeated)!r}).touch()\n"
            "        os.kill(os.getpid(), signal.SIGTERM)\n"
            "if 'lib.research_run' in sys.orig_argv:\n"
            "    sys.setprofile(stop_after_capture)\n"
        )
        # Only the runner's own launch loads the hook; tl drops PYTHONPATH.
        h.env[INJECTED] = str(hook)
    proc = subprocess.Popen(
        h.cmd(extra=("--timeout", "15")),
        env={**h.env, "FAKE_SCENARIO": "hang"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        child = wait_child(h)
        running = h.query("status")
        assert running.returncode == 0
        assert json.loads(running.stdout)["agent_alive"]
        if operation in {"signal", "repeated-signal"}:
            proc.send_signal(signal.SIGINT)
        else:
            stopped = h.query("stop")
            assert stopped.returncode == 0, stopped.stderr
        proc.communicate(timeout=120)
        if operation == "repeated-signal":
            assert repeated.exists(), "the post-capture stop signal was not injected"
            del h.env[INJECTED]
        assert not process_alive(child)
        result = h.result()
        assert result["turn_end_reason"] == "stopped" and result["result"] == "failed"
        assert result["cli_exit_signal"] == signal.SIGKILL
        assert result["task_success"] is None
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=120)


@pytest.mark.parametrize("filename", ["result.json"])
@pytest.mark.parametrize(
    "content",
    ['{"schema_version":999}', "{broken", '{"schema_version":1,"schema_version":1}'],
)
def test_corrupt_or_unknown_records_are_not_replaced(
    h: Harness, filename: str, content: str
) -> None:
    assert h.run().returncode == 0
    path = h.root / "initial" / filename
    path.write_text(content)
    proc = h.query("stop")
    assert proc.returncode == 2
    assert path.read_text() == content
    assert not (h.root / "rejected").exists()


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_missing_usage_is_explicit_and_not_zero(h: Harness, agent: str) -> None:
    proc = h.run(agent=agent, scenario="no_usage")
    assert proc.returncode == 0, proc.stderr
    usage = h.result()["runtime"]["usage"]
    assert (
        usage["status"] == "unavailable" and usage["value"] is None and usage["reason"]
    )


def test_final_records_survive_reusing_an_external_output_path(h: Harness) -> None:
    alias = h.root / "latest.md"
    assert h.run(extra=("--out", str(alias))).returncode == 0
    initial = h.result()
    proc = h.run("continued", prompt="follow-up\n", extra=("--out", str(alias)))
    assert proc.returncode == 0, proc.stderr
    assert alias.read_text() == "follow-up\n"
    assert Path(initial["final_path"]).read_text() == "implementation task\n"
    assert Path(h.result("continued")["final_path"]).read_text() == "follow-up\n"


def test_missing_executable_saves_a_failed_attempt(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(ROOT / ".agents/ops"))
    runtime: Any = importlib.import_module("lib.research_run_impl")
    monkeypatch.setattr(runtime, "enable_child_subreaper", lambda: None)
    monkeypatch.setattr(
        runtime, "command", lambda *args: [str(h.root / "missing-executable")]
    )
    result = runtime.run(runtime.parser().parse_args(h.cmd()[2:]))
    assert result["exit_code"] == 127 and result["turn_end_reason"] == "startup_failed"
    assert result["runtime"]["session_id"] is None
    assert h.result()["result"] == "failed"


@pytest.mark.parametrize(
    "scenario,reason",
    [
        ("reconnect", "completed"),
        ("reconnect_unfinished", "runtime_error"),
        ("fatal_completed", "runtime_error"),
        ("reconnect_late", "runtime_error"),
    ],
)
def test_routing_retry_does_not_override_real_failure(
    h: Harness, scenario: str, reason: str
) -> None:
    run = h.run(scenario=scenario)
    record = h.result()
    assert record["turn_end_reason"] == reason
    assert (run.returncode == 0) is (reason == "completed")
    assert record["runtime"]["runtime_errors"]


def lost_research_run(h: Harness, *, pid: int | None = None) -> tuple[Path, Path]:
    """Recreate loss of the supervisor immediately before its final save."""
    assert h.run().returncode == 0
    record = h.result()
    if pid is not None:
        runtime = importlib.import_module("lib.research_run_impl")
        record["process"] = runtime.process_identity(pid)
    record.update(
        result="running",
        cleanup_complete=False,
        turn_end_reason=None,
        exit_code=None,
        finished_at=None,
    )
    result = h.root / "initial/result.json"
    result.write_text(json.dumps(record))
    proof = h.root / "cleanup-confirmation.json"
    proof.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": record["run_id"],
                "runner": record["runner"],
                "process": record["process"],
                "cleanup_complete": True,
                "evidence": "Supervisor reports no live descendants",
            }
        )
    )
    return result, proof


@pytest.mark.parametrize(
    "mutation",
    [
        "run_id",
        "runner",
        "process",
        "cleanup_complete",
        "evidence",
        "version",
        "duplicate",
    ],
)
def test_supervisor_confirmation_must_match_the_lost_run(
    h: Harness, mutation: str
) -> None:
    result, proof = lost_research_run(h)
    original = result.read_bytes()
    confirmation = json.loads(proof.read_text())
    if mutation in {"runner", "process"}:
        confirmation[mutation]["start_ticks"] = "0"
    elif mutation == "version":
        confirmation["schema_version"] = 999
    elif mutation != "duplicate":
        confirmation[mutation] = {
            "run_id": "other-run",
            "cleanup_complete": 1,
            "evidence": "  ",
        }[mutation]
    text = json.dumps(confirmation)
    if mutation == "duplicate":
        text = text.replace(
            '"schema_version": 1', '"schema_version": 1, "schema_version": 1'
        )
    proof.write_text(text)
    refused = h.query("stop", extra=("--cleanup-confirmation", str(proof)))
    assert refused.returncode == 2, refused.stderr
    assert result.read_bytes() == original


def test_lost_runner_requires_supervisor_cleanup_confirmation(h: Harness) -> None:
    _, proof = lost_research_run(h)
    # Neither an empty CLI group nor a repeated stop proves all descendants exited.
    for _ in range(2):
        stopped = h.query("stop")
        assert stopped.returncode == 0, stopped.stderr
        assert json.loads(stopped.stdout)["agent_group_alive"] is False
        record = h.result()
        assert record["result"] == "failed" and record["task_success"] is None
        assert record["runner_lost"] and record["turn_end_reason"] == "cleanup_failed"
        assert record["cleanup_complete"] is False
    confirmed = h.query("stop", extra=("--cleanup-confirmation", str(proof)))
    assert confirmed.returncode == 0, confirmed.stderr
    assert h.result()["cleanup_complete"] is True
    assert h.result()["turn_end_reason"] == "stopped"


def test_existing_or_reused_process_identity_prevents_unsafe_actions(
    h: Harness,
) -> None:
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        result, _ = lost_research_run(h, pid=process.pid)
        record = h.result()
        record["process"]["start_ticks"] = "0"
        result.write_text(json.dumps(record))
        refused = h.query("stop")
        assert (
            refused.returncode == 2 and "identity cannot be verified" in refused.stderr
        )
        assert process.poll() is None and h.result() == record


def test_cleanup_confirmation_cannot_override_live_processes(h: Harness) -> None:
    """An otherwise valid confirmation can only be accepted after the agent exits."""
    # A pipe keeps the CLI alive until the test explicitly releases it.
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        result, proof = lost_research_run(h, pid=process.pid)
        original = result.read_bytes()
        flags = ("--cleanup-confirmation", str(proof))
        refused = h.query("stop", extra=flags)
        assert refused.returncode == 2 and "live agent" in refused.stderr
        assert process.poll() is None
        assert result.read_bytes() == original
    accepted = h.query("stop", extra=flags)
    assert accepted.returncode == 0, accepted.stderr
    assert h.result()["cleanup_complete"] is True


@pytest.mark.parametrize(
    "location",
    [
        "home",
        "relative",
        "default",
        "ignored",
        "sessions",
        "date",
        "archive",
        "nested_git",
    ],
)
def test_codex_transcripts_stay_outside_git(h: Harness, location: str) -> None:
    checkout = h.work / "knowledge/runs/E001"
    home = Path(h.env["CODEX_HOME"])
    if location == "default":
        h.env["HOME"] = str(checkout)
        del h.env["CODEX_HOME"]
    elif location in {"home", "ignored", "relative"}:
        if location == "ignored":
            (h.work / ".gitignore").write_text("knowledge/\n")
        target = checkout / "codex"
        h.env["CODEX_HOME"] = str(
            target.relative_to(h.work) if location == "relative" else target
        )
    elif location == "nested_git":
        h.git("init", "-q", str(home / "sessions/2026"))
    else:
        link = (
            home
            / {
                "sessions": "sessions",
                "date": "sessions/2026/10",
                "archive": "archived_sessions",
            }[location]
        )
        link.parent.mkdir(parents=True)
        link.symlink_to(checkout, target_is_directory=True)
    result = h.run()
    assert result.returncode == 2 and "CODEX_HOME" in result.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "initial").exists()
    assert not checkout.exists()


@pytest.mark.parametrize(
    "location", ["home", "relative", "default", "projects", "project"]
)
def test_claude_transcripts_stay_outside_git(h: Harness, location: str) -> None:
    checkout = h.work / "knowledge/runs/E001"
    if location == "default":
        h.env["HOME"] = str(checkout)
        del h.env["CLAUDE_CONFIG_DIR"]
    elif location in {"home", "relative"}:
        target = checkout / "claude"
        h.env["CLAUDE_CONFIG_DIR"] = str(
            target.relative_to(h.root) if location == "relative" else target
        )
    else:
        link = Path(h.env["CLAUDE_CONFIG_DIR"]) / "projects"
        if location == "project":
            link /= "-tmp-input"
        link.parent.mkdir(parents=True)
        link.symlink_to(checkout, target_is_directory=True)
    result = h.run(agent="claude")
    assert result.returncode == 2 and "CLAUDE_CONFIG_DIR" in result.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "initial").exists()
    assert not checkout.exists()


def test_read_dirs_do_not_change_codex_profile_arguments(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Resolve relative transcript storage against the child cwd, while input
    # directories are resolved against the caller and do not grant write access.
    use_repository(monkeypatch, h.root)
    h.env["CODEX_HOME"] = "../storage"
    home = h.root / "storage"
    home.mkdir()
    sessions = h.root / "private-sessions"
    sessions.mkdir()
    (home / "sessions").symlink_to(sessions, target_is_directory=True)
    inputs = h.root / "inputs"
    inputs.mkdir()
    (h.root / "linked").symlink_to(inputs, target_is_directory=True)
    proc = h.run(extra=("--read-dir", "linked", "--read-dir", str(inputs)))
    assert proc.returncode == 0, proc.stderr
    contract = h.result()["contract"]
    assert contract["runtime_home"] == str(home)
    assert any(sessions.rglob("*.jsonl"))
    assert contract["read_dirs"] == [str(inputs)]
    args = h.args()
    assert args[args.index("--sandbox") + 1] == "read-only"
    assert not {"--read-dir", "--add-dir", str(inputs)}.intersection(args)


@pytest.mark.parametrize("timeout", ["0", "nan"])
def test_invalid_selection_does_not_launch(h: Harness, timeout: str) -> None:
    refused = h.run(extra=("--timeout", timeout))
    assert refused.returncode == 2 and "--timeout" in refused.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "initial").exists()


@pytest.mark.parametrize(
    "agent,model,effort",
    [("codex", "gpt-6.3-astra", "max"), ("claude", "claude-opus-5-5", "xhigh")],
)
def test_role_pins_and_runtime_evidence(
    h: Harness, agent: str, model: str, effort: str
) -> None:
    h.env.update(CODEX_MODEL="incorrect-default", CLAUDE_EFFORT="low")
    if agent == "claude":
        h.env["CLAUDE_CONFIG_DIR"] = "relative/claude-home"
    proc = h.run(agent=agent)
    assert proc.returncode == 0, proc.stderr
    record = h.result()
    selected = record["contract"]["settings"]["selected"]
    assert (selected["model"], selected["effort"]) == (model, effort)
    runtime = record["runtime"]
    assert runtime["effective"]["model"]["value"] == model
    if agent == "codex":
        assert runtime["effective"]["effort"]["value"] == effort
        assert runtime["effective"]["service_tier"]["status"] == "unavailable"
        assert runtime["turn_id"]
    else:
        home = str(h.root / "relative/claude-home")
        assert record["contract"]["runtime_home"] == home
        assert (
            json.loads((h.root / "env.json").read_text())["CLAUDE_CONFIG_DIR"] == home
        )
        assert "--no-session-persistence" in h.args()
        assert runtime["effective"]["effort"]["status"] == "unavailable"
        assert runtime["turn_id"] is None and runtime["turn_id_unavailable_reason"]
    assert record["task_success"] is None and record["result"] == "completed"
    assert all(
        path.stat().st_mode & 0o077 == 0 for path in (h.root / "initial").iterdir()
    )


@pytest.mark.parametrize(
    "location",
    [
        "absolute",
        "relative",
        "linked",
        "config.toml",
        "auth.json",
        "shell_snapshots",
        "memories/rollout_summaries",
        "sqlite",
        "sqlite/thread_history_1.sqlite",
        "state_5.sqlite",
        "db/state_5.sqlite",
        "db/logs_2.sqlite-wal",
        "db/sqlite",
        "db/sqlite/logs_2.sqlite-shm",
        "log",
        "history.jsonl",
        "session_index.jsonl",
    ],
)
def test_codex_state_cannot_be_redirected_into_git(h: Harness, location: str) -> None:
    target = h.work / "knowledge/runs/E001"
    if location == "absolute":
        h.env["CODEX_SQLITE_HOME"] = str(target)
    elif location == "relative":
        h.env["CODEX_SQLITE_HOME"] = "  knowledge/runs/E001  "
    else:
        home = Path(h.env["CODEX_HOME"])
        database = Path(h.env["CODEX_SQLITE_HOME"])
        if location == "linked":
            link = database
        elif location.startswith("db/"):
            link = database / location.removeprefix("db/")
        else:
            link = home / location
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
    result = h.run()
    assert result.returncode == 2 and "Git" in result.stderr
    assert not target.exists() and not (h.root / "initial").exists()
    assert not (h.root / "args.txt").exists()


@pytest.mark.parametrize("override", [False, True])
def test_codex_storage_pins_match_validated_paths(h: Harness, override: bool) -> None:
    home = Path(h.env["CODEX_HOME"])
    if override:
        h.env["CODEX_SQLITE_HOME"] = "../state db"
    else:
        del h.env["CODEX_SQLITE_HOME"]
    expected = str(h.root / "state db" if override else home)
    logs = {
        "CODEX_ROLLOUT_TRACE_ROOT": "trace",
        "CODEX_PLUGIN_METRICS_OUTPUT": "metrics.json",
        "CODEX_TUI_SESSION_LOG_PATH": "session.log",
    }
    h.env.update(logs)
    result = h.run()
    assert result.returncode == 0, result.stderr
    env = json.loads((h.root / "env.json").read_text())
    assert env["CODEX_SQLITE_HOME"] == expected and logs.keys().isdisjoint(env)
    invocation = json.loads((h.root / "initial/invocation.json").read_text())
    assert logs.keys() <= set(invocation["removed_environment_keys"])
    args = h.args()
    assert "sqlite_home=" + json.dumps(expected) in args
    assert "log_dir=" + json.dumps(str(home / "log")) in args
