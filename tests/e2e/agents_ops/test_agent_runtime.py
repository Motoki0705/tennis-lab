"""Persistent runner contract against offline CLIs, disposable git and real processes."""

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

from tests.support.agents_ops.model_pins import (
    CODEX_REVIEW_MODEL,
    OLD_ASTRA,
    OLD_SOL,
    WORKER_ALTERNATE_MODEL,
    WORKER_DEFAULT_MODEL,
    WORKER_SOL_MODEL,
    previous_config,
)
from tests.support.agents_ops.runtime_dev import INJECTED, use_repository
from tests.support.d_capacity import GIB, set_available

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / ".agents/ops/lib/agent_exec.sh"
CONFIG = ROOT / ".agents/ops/lib/agents.conf"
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
            "--agent",
            agent,
            "--cwd",
            str(self.work),
            "--prompt-file",
            str(prompt_path),
            "--run-dir",
            str(self.root / name),
            "--task-id",
            "task-key",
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
            timeout=20,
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
            timeout=15,
        )

    def cleanup_confirmation(self, name: str = "initial") -> Path:
        result = self.result(name)
        path = self.root / f"{name}-cleanup.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_id": result["run_id"],
                    "runner": result["runner"],
                    "process": result["process"],
                    "cleanup_complete": True,
                    "evidence": "test supervisor verified its entire process scope is empty",
                }
            )
        )
        return path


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


@pytest.mark.parametrize("legacy_default", [False, True])
def test_repair_resumes_same_model_session_then_returns_to_max(
    h: Harness, legacy_default: bool
) -> None:
    model = OLD_SOL if legacy_default else WORKER_DEFAULT_MODEL
    initial_options = (
        ("--config-file", str(previous_config(h.root / "previous.conf")))
        if legacy_default
        else ("--model", model)
    )
    assert h.run(extra=("--mode", "write", *initial_options)).returncode == 0
    initial = h.result()
    proc = h.run(
        "repair",
        action="resume",
        extra=(
            "--mode",
            "write",
            "--resume-from",
            str(h.root / "initial"),
            "--repair-id",
            "ci-1",
            "--repair-pr",
            "42",
            "--effort",
            "high",
            "--model",
            model,
        ),
    )
    assert proc.returncode == 0, proc.stderr
    repaired = h.result("repair")
    settings = repaired["contract"]["settings"]
    assert settings["selected"]["model"] == model
    if legacy_default:
        assert settings["overrides"] == {"effort": "high"}
        assert settings["selection_sources"]["model"] == "CODEX_MODEL"
        assert settings["model_continuation"] == "CODEX_CONTINUATION_MODELS"
    assert repaired["runtime"]["session_id"] == initial["runtime"]["session_id"]
    assert repaired["runtime"]["effective"]["effort"]["value"] == "high"
    assert repaired["contract"]["repair"] == {
        "schema_version": 1,
        "repair_id": "ci-1",
        "pr": 42,
    }
    proc = h.run(
        "normal",
        action="resume",
        extra=("--mode", "write", "--resume-from", str(h.root / "repair")),
    )
    assert proc.returncode == 0, proc.stderr
    normal = h.result("normal")
    assert normal["runtime"]["session_id"] == initial["runtime"]["session_id"]
    assert normal["runtime"]["effective"]["effort"]["value"] == "max"
    assert normal["runtime"]["effective"]["model"]["value"] == model
    duplicate = h.run(
        "duplicate",
        action="resume",
        extra=(
            "--mode",
            "write",
            "--resume-from",
            str(h.root / "normal"),
            "--repair-id",
            "ci-1",
            "--repair-pr",
            "42",
        ),
    )
    assert duplicate.returncode == 2 and "already has" in duplicate.stderr
    assert not (h.root / "duplicate").exists()


@pytest.mark.parametrize("override", [None, OLD_ASTRA], ids=["default", "alternate"])
def test_worker_resume_keeps_saved_model_after_pin_change(
    h: Harness, override: str | None
) -> None:
    old_model = override or OLD_SOL
    config = previous_config(h.root / "previous.conf", worker_model=old_model)
    options = ["--mode", "write", "--config-file", str(config)]
    if override is not None:
        options += ["--model", override]
    initial = h.run(extra=tuple(options))
    assert initial.returncode == 0, initial.stderr
    before = h.result()
    proc = h.run(
        "continued",
        action="resume",
        extra=("--mode", "write", "--resume-from", str(h.root / "initial")),
    )
    if old_model == OLD_ASTRA:
        assert proc.returncode == 2 and not (h.root / "continued").exists()
        return
    assert proc.returncode == 0, proc.stderr
    result = h.result("continued")
    saved = result["contract"]["settings"]
    assert result["runtime"]["session_id"] == before["runtime"]["session_id"]
    assert result["runtime"]["effective"]["model"]["value"] == old_model
    assert h.args()[h.args().index("--model") + 1] == old_model
    assert saved["selected"]["model"] == old_model
    assert saved["defaults"]["model"] == WORKER_DEFAULT_MODEL
    assert saved["overrides"] == ({} if override is None else {"model": override})
    assert (
        saved["selection_sources"]
        == before["contract"]["settings"]["selection_sources"]
    )
    assert saved["model_continuation"] == "CODEX_CONTINUATION_MODELS"


@pytest.mark.parametrize("model", [OLD_SOL, OLD_ASTRA])
def test_initial_worker_rejects_continuation_model(h: Harness, model: str) -> None:
    proc = h.run(extra=("--mode", "write", "--model", model))
    diagnostic = (
        "continuation-only"
        if model == OLD_SOL
        else "implementation model is not configured"
    )
    assert proc.returncode == 2 and diagnostic in proc.stderr
    assert not (h.root / "initial").exists() and not (h.root / "args.txt").exists()


def test_worker_resume_rejects_unlisted_saved_model(h: Harness) -> None:
    config = previous_config(h.root / "unlisted.conf", worker_model="retired-model")
    assert h.run(extra=("--config-file", str(config))).returncode == 0
    proc = h.run(
        "rejected",
        action="resume",
        extra=("--resume-from", str(h.root / "initial")),
    )
    assert (
        proc.returncode == 2 and "implementation model is not configured" in proc.stderr
    )
    assert not (h.root / "rejected").exists()


def test_worker_resume_keeps_a_selected_non_max_pair(h: Harness) -> None:
    """A worker started at an allowed non-max pair continues at that pair.

    The fake CLI reports max/high/xhigh, so xhigh stands for any non-max effort.
    """
    selected = ("--model", WORKER_SOL_MODEL, "--effort", "xhigh")
    assert h.run(extra=("--mode", "write", *selected)).returncode == 0
    proc = h.run(
        "continued",
        action="resume",
        extra=("--mode", "write", "--resume-from", str(h.root / "initial")),
    )
    assert proc.returncode == 0, proc.stderr
    result = h.result("continued")
    assert result["contract"]["settings"]["selected"]["effort"] == "xhigh"
    assert result["runtime"]["effective"]["model"]["value"] == WORKER_SOL_MODEL
    assert result["runtime"]["effective"]["effort"]["value"] == "xhigh"
    assert 'model_reasoning_effort="xhigh"' in h.args()
    changed = h.run(
        "changed",
        action="resume",
        extra=(
            "--mode",
            "write",
            "--resume-from",
            str(h.root / "continued"),
            "--effort",
            "max",
        ),
    )
    assert changed.returncode == 2 and not (h.root / "changed").exists()


@pytest.mark.parametrize(
    "mutation", ["initial", "readonly", "model", "effort", "missing_pr", "no_marker"]
)
def test_repair_exception_cannot_change_other_contracts(
    h: Harness, mutation: str
) -> None:
    assert h.run(extra=("--mode", "write")).returncode == 0
    options = ["--mode", "write", "--repair-id", "ci-1", "--repair-pr", "42"]
    action = "resume"
    if mutation == "initial":
        action = "run"
    else:
        options += ["--resume-from", str(h.root / "initial")]
    if mutation == "readonly":
        options[1] = "read-only"
    elif mutation == "model":
        options += ["--model", WORKER_ALTERNATE_MODEL]
    elif mutation == "effort":
        options += ["--effort", "max"]
    elif mutation == "missing_pr":
        options[4:6] = []
    elif mutation == "no_marker":
        options[2:6] = ["--effort", "high"]
    before = (h.root / "args.txt").read_bytes()
    proc = h.run("invalid-repair", action=action, extra=tuple(options))
    assert proc.returncode == 2, proc.stderr
    assert (h.root / "args.txt").read_bytes() == before
    assert not (h.root / "invalid-repair").exists()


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
        timeout=5,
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


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_resume_requires_same_schema_bytes_but_allows_new_path(
    h: Harness, output_schema: Path, agent: str
) -> None:
    first = h.run(agent=agent, extra=("--json-schema", str(output_schema)))
    assert first.returncode == 0, first.stderr
    copied = h.root / "same-schema.json"
    copied.write_bytes(output_schema.read_bytes())
    resumed = h.run(
        "continued",
        agent=agent,
        action="resume",
        prompt="次の返却\n",
        extra=("--resume-from", str(h.root / "initial"), "--json-schema", str(copied)),
    )
    assert resumed.returncode == 0, resumed.stderr
    assert h.result("continued")["contract"] == h.result()["contract"]
    assert json.loads((h.root / "continued/final.md").read_text()) == {
        "message": "次の返却"
    }
    assert ("--json-schema" if agent == "claude" else "--output-schema") in h.args()


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize("change", ["content", "whitespace", "removed", "added"])
def test_resume_refuses_schema_changes_before_launch(
    h: Harness, output_schema: Path, agent: str, change: str
) -> None:
    initial_schema = () if change == "added" else ("--json-schema", str(output_schema))
    assert h.run(agent=agent, extra=initial_schema).returncode == 0
    initial_args = h.args()
    if change == "content":
        data = json.loads(output_schema.read_text())
        data["description"] = "Changed contract"
        output_schema.write_text(json.dumps(data))
    elif change == "whitespace":
        output_schema.write_text(output_schema.read_text() + "\n")
    schema_args = () if change == "removed" else ("--json-schema", str(output_schema))
    proc = h.run(
        "continued",
        agent=agent,
        action="resume",
        extra=("--resume-from", str(h.root / "initial"), *schema_args),
    )
    assert proc.returncode == 2 and "json_schema" in proc.stderr
    assert h.args() == initial_args
    assert not (h.root / "continued").exists()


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


@pytest.mark.parametrize(
    ("agent", "extra", "model", "effort"),
    [
        ("codex", (), "gpt-6.3-astra", "max"),
        ("codex", ("--model", WORKER_DEFAULT_MODEL), WORKER_DEFAULT_MODEL, "max"),
        ("claude", (), "claude-opus-5-5", "xhigh"),
        ("claude", ("--effort", "high"), "claude-opus-5-5", "high"),
    ],
)
def test_role_pins_and_runtime_evidence(
    h: Harness, agent: str, extra: tuple[str, ...], model: str, effort: str
) -> None:
    h.env.update(CODEX_MODEL="wrong-inherited-default", CLAUDE_EFFORT="low")
    proc = h.run(agent=agent, extra=extra)
    assert proc.returncode == 0, proc.stderr
    result = h.result()
    settings = result["contract"]["settings"]
    assert settings["selected"]["model"] == model
    assert settings["selected"]["effort"] == effort
    assert settings["defaults"]["model"] == (
        WORKER_DEFAULT_MODEL if agent == "codex" else "claude-opus-5-5"
    )
    assert settings["selection_sources"]["model"] == (
        "task" if "--model" in extra else agent.upper() + "_MODEL"
    )
    assert result["runtime"]["effective"]["model"]["value"] == model
    if agent == "codex":
        assert h.args()[:4] == ["--disable", "daemon_auto_start", "exec", "--cd"]
        assert result["runtime"]["effective"]["effort"]["value"] == effort
        assert result["runtime"]["effective"]["service_tier"]["status"] == "unavailable"
        assert result["runtime"]["turn_id"]
    else:
        assert result["runtime"]["turn_id"] is None
        assert result["runtime"]["turn_id_unavailable_reason"]
        assert result["runtime"]["effective"]["effort"]["reason"]
    assert result["runtime"]["usage"]["value"]["input_tokens"] == 10
    assert result["task_success"] is None
    assert result["result"] == "completed" and result["turn_end_reason"] == "completed"
    assert result["contract"]["branch"] == "test-branch"
    assert result["contract"]["read_dirs"] == []
    assert result["prompt_sha256"]
    for path in (h.root / "initial").iterdir():
        assert path.stat().st_mode & 0o077 == 0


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
    assert environment["AGENT_RUNTIME_TASK_ID"] == "task-key"
    assert environment["AGENT_RUNTIME_RUN_DIR"] == str(h.root / "initial")
    public = proc.stdout + h.query("status").stdout
    assert "private-" not in public and str(h.root) not in public
    assert "session_id" not in public and "runtime_errors" not in public


@pytest.mark.parametrize("agent", ["codex", "claude"])
@pytest.mark.parametrize("mode", ["read-only", "write"])
def test_resume_preserves_identity_settings_and_new_prompt(
    h: Harness, agent: str, mode: str
) -> None:
    extra = (
        ("--mode", mode, "--model", WORKER_DEFAULT_MODEL)
        if agent == "codex"
        else ("--mode", mode)
    )
    first = h.run(agent=agent, extra=extra)
    assert first.returncode == 0, first.stderr
    initial = h.result()
    resumed = h.run(
        "continued",
        agent=agent,
        action="resume",
        prompt="fix the implementation\n",
        extra=("--resume-from", str(h.root / "initial"), "--mode", mode),
    )
    assert resumed.returncode == 0, resumed.stderr
    second = h.result("continued")
    assert second["runtime"]["session_id"] == initial["runtime"]["session_id"]
    assert second["contract"] == initial["contract"]
    assert second["prompt_sha256"] != initial["prompt_sha256"]
    assert Path(second["final_path"]).read_text() == "fix the implementation\n"
    assert ("resume" if agent == "codex" else "--resume") in h.args()
    assert initial["runtime"]["session_id"] in h.args()
    if agent == "codex":
        assert second["runtime"]["turn_id"] != initial["runtime"]["turn_id"]
        assert h.args()[h.args().index("--model") + 1] == WORKER_DEFAULT_MODEL
        if mode == "read-only":
            assert h.args().index("--sandbox") < h.args().index("resume")
    stale = h.run(
        "stale",
        agent=agent,
        action="resume",
        extra=("--resume-from", str(h.root / "initial"), "--mode", mode),
    )
    assert stale.returncode == 2 and "not the latest" in stale.stderr


@pytest.mark.parametrize(
    "change",
    ["task", "worktree", "branch", "settings", "mode", "model", "external_turn"],
)
def test_resume_refuses_changed_contract_before_launch(h: Harness, change: str) -> None:
    assert h.run().returncode == 0
    extra: tuple[str, ...] = ("--resume-from", str(h.root / "initial"))
    if change == "task":
        extra += ("--task-id", "other-task")
    elif change == "worktree":
        other = h.root / "other"
        h.git("worktree", "add", "--detach", str(other), "HEAD")
        extra += ("--cwd", str(other))
    elif change == "branch":
        h.git("checkout", "-qb", "other-branch")
    elif change == "settings":
        config = h.root / "other.conf"
        config.write_text(
            CONFIG.read_text().replace(
                'CODEX_SERVICE_TIER="default"', 'CODEX_SERVICE_TIER="priority"'
            )
        )
        extra += ("--config-file", str(config))
    elif change == "mode":
        extra += ("--mode", "write")
    elif change == "model":
        extra += ("--model", WORKER_ALTERNATE_MODEL)
    else:
        transcript = next((h.root / "codex-home/sessions").rglob("*.jsonl"))
        with transcript.open("a") as stream:
            stream.write(
                json.dumps(
                    {"type": "turn_context", "payload": {"turn_id": "external-turn"}}
                )
                + "\n"
            )
    (h.root / "args.txt").unlink()
    proc = h.run("rejected", action="resume", extra=extra)
    assert proc.returncode == 2, proc.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "rejected").exists()


@pytest.mark.parametrize("agent", ["codex", "claude"])
@pytest.mark.parametrize("mode", ["read-only", "write"])
def test_read_dirs_are_normalized_recorded_and_preserved_on_resume(
    h: Harness, monkeypatch: pytest.MonkeyPatch, agent: str, mode: str
) -> None:
    first = h.root / "input one"
    second = h.root / "input two"
    first.mkdir()
    second.mkdir()
    (h.root / "input-link").symlink_to(first, target_is_directory=True)
    use_repository(monkeypatch, h.root)
    expected = sorted([str(first), str(second)])
    proc = h.run(
        agent=agent,
        extra=(
            "--mode", mode,
            "--read-dir", "input two",
            "--read-dir", "./input-link",
            "--read-dir", str(first),
        ),
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    resumed = h.run(
        "continued",
        agent=agent,
        action="resume",
        extra=(
            "--resume-from", str(h.root / "initial"),
            "--mode", mode,
            "--read-dir", "input one/../input one",
            "--read-dir", str(second),
        ),
    )  # fmt: skip
    assert resumed.returncode == 0, resumed.stderr
    assert h.result("continued")["contract"] == h.result()["contract"]
    for name in ("initial", "continued"):
        result = h.result(name)
        invocation = json.loads((h.root / name / "invocation.json").read_text())
        assert result["contract"]["read_dirs"] == expected
        assert invocation["contract"] == result["contract"]
        args = invocation["argv"]
        assert "--read-dir" not in args
        if agent == "claude":
            assert [
                args[i + 1] for i, flag in enumerate(args) if flag == "--add-dir"
            ] == expected
            assert args[args.index("--permission-mode") + 1] == (
                "dontAsk" if mode == "read-only" else "bypassPermissions"
            )
            if mode == "read-only":
                assert args[
                    args.index("--tools") + 1 : args.index("--permission-mode")
                ] == ["Read", "Grep", "Glob"]
        else:
            assert "--add-dir" not in args
            assert not set(expected) & set(args)
            if mode == "read-only":
                assert args[args.index("--sandbox") + 1] == "read-only"
            else:
                assert "--dangerously-bypass-approvals-and-sandbox" in args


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


@pytest.mark.parametrize("agent", ["codex", "claude"])
@pytest.mark.parametrize(
    "change", ["added", "omitted", "replaced", "retargeted", "deleted"]
)
def test_resume_refuses_changed_read_dirs_before_launch(
    h: Harness, agent: str, change: str
) -> None:
    first = h.root / "input"
    second = h.root / "other-input"
    first.mkdir()
    second.mkdir()
    selected = first
    if change == "retargeted":
        selected = h.root / "input-link"
        selected.symlink_to(first, target_is_directory=True)
    initial_dirs = () if change == "added" else ("--read-dir", str(selected))
    initial = h.run(agent=agent, extra=initial_dirs)
    assert initial.returncode == 0, initial.stderr
    current_dirs: tuple[str, ...] = ("--read-dir", str(selected))
    if change == "omitted":
        current_dirs = ()
    elif change == "replaced":
        current_dirs = ("--read-dir", str(second))
    elif change == "retargeted":
        selected.unlink()
        selected.symlink_to(second, target_is_directory=True)
    elif change == "deleted":
        first.rmdir()
    (h.root / "args.txt").unlink()
    proc = h.run(
        "rejected",
        agent=agent,
        action="resume",
        extra=("--resume-from", str(h.root / "initial"), *current_dirs),
    )
    assert proc.returncode == 2, proc.stderr
    assert ("--read-dir" if change == "deleted" else "read_dirs") in proc.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "rejected").exists()


@pytest.mark.parametrize("profile", ["review", "issue_judgement"])
def test_read_dirs_do_not_change_codex_profile_arguments(
    h: Harness, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra: tuple[str, ...] = ("--profile", profile)
    if profile == "review":
        from tests.e2e.agents_ops.test_review_model_selection import choice_files

        config, path, _ = choice_files(h, monkeypatch, CODEX_REVIEW_MODEL, mode="fixed")
        extra += ("--config-file", str(config), "--review-selection-file", str(path))
    initial = h.run(extra=extra)
    assert initial.returncode == 0, initial.stderr
    assert h.result()["contract"]["read_dirs"] == []
    expected = h.args()
    assert "--output-schema" not in expected and "--json-schema" not in expected
    assert "json_schema_sha256" not in h.result()["contract"]
    proc = h.run(
        "with-input",
        extra=(*extra, "--read-dir", str(h.root)),
    )
    assert proc.returncode == 0, proc.stderr
    expected[expected.index("--output-last-message") + 1] = str(
        h.root / "with-input" / "final.md"
    )
    assert h.args() == expected
    assert h.result("with-input")["contract"]["read_dirs"] == [str(h.root)]


@pytest.mark.parametrize(
    "extra",
    [
        ("--model", "unconfigured-model"),
        # An effort outside CODEX_ALLOWED_PAIRS, not merely a non-default one.
        ("--effort", "ultra"),
        ("--model", "gpt-5.6-sol", "--effort", "low"),
        ("--effort", ""),
        ("--timeout", "nan"),
        ("--timeout", "0"),
        ("--task-id", ""),
        ("--branch", "other-branch"),
        ("--profile", "review", "--model", WORKER_ALTERNATE_MODEL),
    ],
)
def test_invalid_selection_does_not_launch(h: Harness, extra: tuple[str, ...]) -> None:
    proc = h.run(extra=extra)
    assert proc.returncode == 2
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "initial").exists()


@pytest.mark.parametrize(
    "mutation", ["missing", "empty", "bad_effort", "duplicate", "shell"]
)
def test_configuration_is_literal_complete_and_validated_before_overrides(
    h: Harness, mutation: str
) -> None:
    text = CONFIG.read_text()
    if mutation == "missing":
        text = text.replace(f'CODEX_MODEL="{WORKER_DEFAULT_MODEL}"', "")
    elif mutation == "empty":
        text = text.replace('CODEX_SERVICE_TIER="default"', 'CODEX_SERVICE_TIER=""', 1)
    elif mutation == "bad_effort":
        text = text.replace('CODEX_EFFORT="max"', 'CODEX_EFFORT="invalid"', 1)
    elif mutation == "duplicate":
        text += f'\nCODEX_MODEL="{WORKER_ALTERNATE_MODEL}"\n'
    else:
        text += f"\ntouch {h.root / 'shell-executed'}\n"
    config = h.root / "invalid.conf"
    config.write_text(text)
    proc = h.run(
        extra=("--config-file", str(config), "--model", WORKER_ALTERNATE_MODEL)
    )
    assert proc.returncode == 2
    assert (
        not (h.root / "args.txt").exists() and not (h.root / "shell-executed").exists()
    )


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


@pytest.mark.parametrize("profile", [None, "review"])
def test_web_search_completes_and_resumes_without_losing_raw_events(
    h: Harness, profile: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake deliberately emits searches even when disabled, to retain support
    # for historical/unexpected CLI events without weakening output validation.
    extra: tuple[str, ...] = ("--profile", profile) if profile else ()
    if profile == "review":
        from tests.e2e.agents_ops.test_review_model_selection import choice_files

        config, path, _ = choice_files(h, monkeypatch, CODEX_REVIEW_MODEL, mode="fixed")
        extra += ("--config-file", str(config), "--review-selection-file", str(path))
    proc = h.run(scenario="web_search", extra=extra)
    assert proc.returncode == 0, proc.stderr
    initial = h.result()
    assert initial["turn_end_reason"] == "completed"
    raw = (h.root / "initial/events.jsonl").read_text()
    assert raw.count('"id":"item_1","type":"web_search","id":"exec-search"') == 2
    assert "web_search_id" not in raw
    proc = h.run(
        "continued",
        action="resume",
        scenario="web_search",
        extra=(*extra, "--resume-from", str(h.root / "initial")),
    )
    assert proc.returncode == 0, proc.stderr
    resumed = h.result("continued")
    assert resumed["runtime"]["session_id"] == initial["runtime"]["session_id"]
    assert resumed["runtime"]["turn_id"] != initial["runtime"]["turn_id"]
    assert resumed["runtime"]["effective"]["model"]["status"] == "observed"
    for name in ("initial", "continued"):
        argv = json.loads((h.root / name / "invocation.json").read_text())["argv"]
        if profile == "review":
            assert argv[argv.index('web_search="disabled"') - 1] == "-c"
            assert h.result(name)["contract"]["settings"]["web_search"] == "disabled"
        else:
            assert not any(arg.startswith("web_search=") for arg in argv)


@pytest.mark.parametrize("web_search", [None, "cached"])
def test_review_resume_rejects_missing_or_changed_search_contract_before_launch(
    h: Harness, web_search: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e.agents_ops.test_review_model_selection import choice_files

    config, path, _ = choice_files(h, monkeypatch, CODEX_REVIEW_MODEL, mode="fixed")
    extra = (
        "--profile",
        "review",
        "--config-file",
        str(config),
        "--review-selection-file",
        str(path),
    )
    assert h.run(extra=extra).returncode == 0
    previous = h.result()
    if web_search is None:
        del previous["contract"]["settings"]["web_search"]
    else:
        previous["contract"]["settings"]["web_search"] = web_search
    (h.root / "initial/result.json").write_text(json.dumps(previous))
    (h.root / "args.txt").unlink()
    proc = h.run(
        "rejected",
        action="resume",
        extra=(*extra, "--resume-from", str(h.root / "initial")),
    )
    assert proc.returncode == 2 and "saved contract" in proc.stderr
    assert not (h.root / "rejected").exists() and not (h.root / "args.txt").exists()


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


def test_resumed_runtime_must_report_the_same_session(h: Harness) -> None:
    assert h.run().returncode == 0
    proc = h.run(
        "bad-resume",
        action="resume",
        scenario="wrong_session",
        extra=("--resume-from", str(h.root / "initial")),
    )
    assert proc.returncode == 1
    assert "session differs" in h.result("bad-resume")["error"]
    assert h.result("bad-resume")["result"] == "failed"


def test_stdin_and_role_entry(h: Harness) -> None:
    cmd = h.cmd()
    cmd[cmd.index("--agent") : cmd.index("--agent") + 2] = ["--role", "implementation"]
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
    deadline = time.monotonic() + 8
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
            "{'agent_runtime.py', 'agent_runtime_impl.py'}:\n"
            "        sys.setprofile(None)\n"
            f"        Path({str(repeated)!r}).touch()\n"
            "        os.kill(os.getpid(), signal.SIGTERM)\n"
            "if 'lib.agent_runtime' in sys.orig_argv:\n"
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
        proc.communicate(timeout=10)
        if operation == "repeated-signal":
            assert repeated.exists(), "the post-capture stop signal was not injected"
            del h.env[INJECTED]
        assert not process_alive(child)
        result = h.result()
        assert result["turn_end_reason"] == "stopped" and result["result"] == "failed"
        assert result["cli_exit_signal"] == signal.SIGKILL
        assert result["task_success"] is None
        resumed = h.run(
            "continued",
            action="resume",
            extra=("--resume-from", str(h.root / "initial")),
        )
        assert resumed.returncode == 0, resumed.stderr
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=10)


@pytest.mark.parametrize("scenario", ["hang", "detached"])
def test_lost_runner_requires_supervisor_cleanup_confirmation(
    h: Harness, scenario: str
) -> None:
    proc = subprocess.Popen(
        h.cmd(extra=("--timeout", "15")),
        env={**h.env, "FAKE_SCENARIO": scenario},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child = None
    try:
        child = wait_child(h)
        proc.kill()
        proc.communicate(timeout=5)
        stopped = h.query("stop")
        assert stopped.returncode == 0, stopped.stderr
        result = h.result()
        assert result["result"] == "failed" and result["task_success"] is None
        assert result["turn_end_reason"] == "cleanup_failed"
        assert result["cleanup_complete"] is False
        assert not json.loads(stopped.stdout)["agent_group_alive"]
        assert process_alive(child) == (scenario == "detached")
        (h.root / "args.txt").unlink()
        refused = h.run(
            "refused",
            action="resume",
            extra=("--resume-from", str(h.root / "initial")),
        )
        assert refused.returncode == 2 and "cleanup is unconfirmed" in refused.stderr
        assert not (h.root / "args.txt").exists()
        assert not (h.root / "refused").exists()
        if process_alive(child):
            os.kill(child, signal.SIGKILL)
            deadline = time.monotonic() + 5
            while process_alive(child) and time.monotonic() < deadline:
                time.sleep(0.05)
        assert not process_alive(child)
        # Even disappearance of the known child/group is not a supervisor receipt.
        assert h.query("stop").returncode == 0
        assert h.result()["cleanup_complete"] is False
        confirmation = h.cleanup_confirmation()
        confirmed = h.query("stop", extra=("--cleanup-confirmation", str(confirmation)))
        assert confirmed.returncode == 0, confirmed.stderr
        assert h.result()["cleanup_complete"] is True
        assert h.result()["turn_end_reason"] == "stopped"
        resumed = h.run(
            "continued",
            action="resume",
            extra=("--resume-from", str(h.root / "initial")),
        )
        assert resumed.returncode == 0, resumed.stderr
        assert (
            h.result("continued")["runtime"]["session_id"]
            == result["runtime"]["session_id"]
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=10)
        if child is not None and process_alive(child):
            os.kill(child, signal.SIGKILL)


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_lost_runner_recovers_a_resumed_turn_before_same_session_resume(
    h: Harness, agent: str
) -> None:
    assert h.run(agent=agent).returncode == 0
    initial = h.result()
    proc = subprocess.Popen(
        h.cmd(
            "interrupted",
            agent=agent,
            action="resume",
            prompt="interrupted continuation\n",
            extra=("--resume-from", str(h.root / "initial"), "--timeout", "15"),
        ),
        env={**h.env, "FAKE_SCENARIO": "hang"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        child = wait_child(h, "interrupted")
        proc.kill()
        proc.communicate(timeout=5)
        assert h.query("stop", "interrupted").returncode == 0
        assert not process_alive(child)
        interrupted = h.result("interrupted")
        if agent == "codex":
            state = json.loads((h.root / "initial/session.json").read_text())
            assert interrupted["runtime"]["turn_id"] is not None
            assert state["last_turn_id"] == interrupted["runtime"]["turn_id"]
            assert state["last_turn_id"] != initial["runtime"]["turn_id"]
        confirmation = h.cleanup_confirmation("interrupted")
        stopped = h.query(
            "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
        )
        assert stopped.returncode == 0, stopped.stderr
        interrupted = h.result("interrupted")
        assert (
            interrupted["result"] == "failed"
            and interrupted["turn_end_reason"] == "stopped"
        )
        assert interrupted["runtime"]["session_id"] == initial["runtime"]["session_id"]
        resumed = h.run(
            "recovered",
            agent=agent,
            action="resume",
            prompt="recover the interrupted work\n",
            extra=("--resume-from", str(h.root / "interrupted")),
        )
        assert resumed.returncode == 0, resumed.stderr
        recovered = h.result("recovered")
        assert recovered["runtime"]["session_id"] == initial["runtime"]["session_id"]
        assert initial["runtime"]["session_id"] in h.args()
        assert recovered["contract"] == initial["contract"]
        assert h.result() == initial
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=10)


@pytest.fixture
def lost_turn(h: Harness) -> dict[str, Any]:
    """Crash after the CLI exits, before the runner saves its terminal records."""
    assert h.run().returncode == 0
    initial = h.result()
    continued = h.run(
        "interrupted",
        action="resume",
        prompt="interrupted continuation\n",
        extra=("--resume-from", str(h.root / "initial")),
    )
    assert continued.returncode == 0, continued.stderr
    result = h.result("interrupted")
    result.update(
        result="running",
        turn_end_reason=None,
        exit_code=None,
        cleanup_complete=False,
        runner={"pid": 2147483647, "boot_id": "test-boot", "start_ticks": "0"},
    )
    result["runtime"]["turn_id"] = None
    (h.root / "interrupted/result.json").write_text(json.dumps(result))
    path = h.root / "initial/session.json"
    state: dict[str, Any] = json.loads(path.read_text())
    state["last_turn_id"] = initial["runtime"]["turn_id"]
    path.write_text(json.dumps(state))
    return state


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
    h: Harness, lost_turn: dict[str, Any], mutation: str
) -> None:
    path = h.cleanup_confirmation("interrupted")
    confirmation = json.loads(path.read_text())
    if mutation in {"run_id", "evidence"}:
        confirmation[mutation] = "" if mutation == "evidence" else "other-run"
    elif mutation in {"runner", "process"}:
        confirmation[mutation]["start_ticks"] = "other-process"
    elif mutation == "cleanup_complete":
        confirmation[mutation] = 1
    elif mutation == "version":
        confirmation["schema_version"] = 999
    path.write_text(json.dumps(confirmation))
    if mutation == "duplicate":
        path.write_text(
            path.read_text().replace(
                '"schema_version": 1', '"schema_version": 1, "schema_version": 1'
            )
        )
    before = (h.root / "interrupted/result.json").read_bytes()
    refused = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(path))
    )
    assert refused.returncode == 2, refused.stderr
    assert (h.root / "interrupted/result.json").read_bytes() == before
    assert json.loads((h.root / "initial/session.json").read_text()) == lost_turn


@pytest.mark.parametrize(
    "mutation",
    [
        "prefix",
        "prompt",
        "model",
        "effort",
        "cwd",
        "external_turn",
        "event_session",
        "event_turn",
        "duplicate_turn_start",
        "missing_session_start",
        "corrupt",
        "corrupt_events",
        "missing_checkpoint",
    ],
)
def test_lost_runner_rejects_unverified_turn_evidence(
    h: Harness, lost_turn: dict[str, Any], mutation: str
) -> None:
    transcript = next((h.root / "codex-home/sessions").rglob("*.jsonl"))
    records = [json.loads(line) for line in transcript.read_text().splitlines()]
    events_path = h.root / "interrupted/events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    if mutation == "prefix":
        records[1]["payload"]["model"] = "modified-old-turn"
    elif mutation == "prompt":
        records[-1]["payload"]["content"][0]["text"] = "unrelated prompt"
    elif mutation in {"model", "effort", "cwd"}:
        records[-2]["payload"][mutation] = "unselected-value"
    elif mutation == "external_turn":
        context = {**records[-2]["payload"], "turn_id": "external-turn"}
        records.append({"type": "turn_context", "payload": context})
    elif mutation == "event_session":
        events[0]["thread_id"] = "external-session"
    elif mutation == "event_turn":
        events[1]["turn_id"] = "different-event-turn"
    elif mutation == "duplicate_turn_start":
        events.append(events[1])
    elif mutation == "missing_session_start":
        events = events[1:]
    elif mutation == "missing_checkpoint":
        result = h.result("interrupted")
        result.pop("transcript_before")
        (h.root / "interrupted/result.json").write_text(json.dumps(result))
    transcript.write_text("".join(json.dumps(record) + "\n" for record in records))
    events_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    if mutation == "corrupt":
        with transcript.open("a") as stream:
            stream.write('{"type":')
    elif mutation == "corrupt_events":
        with events_path.open("a") as stream:
            stream.write('{"type":')
    confirmation = h.cleanup_confirmation("interrupted")
    stopped = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
    )
    assert stopped.returncode == 0, stopped.stderr
    result = h.result("interrupted")
    assert result["cleanup_complete"] is True
    assert result["turn_end_reason"] == "metadata_error"
    assert result["recovery_error"]
    assert json.loads((h.root / "initial/session.json").read_text()) == lost_turn
    (h.root / "args.txt").unlink()
    resumed = h.run(
        "refused", action="resume", extra=("--resume-from", str(h.root / "interrupted"))
    )
    assert resumed.returncode == 2 and "turn evidence" in resumed.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "refused").exists()


@pytest.mark.parametrize("prompt_record", ["response_item", "event_msg"])
def test_lost_runner_recovers_turn_before_the_turn_start_event_is_saved(
    h: Harness, lost_turn: dict[str, Any], prompt_record: str
) -> None:
    path = h.root / "interrupted/events.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    if prompt_record == "event_msg":
        transcript = next((h.root / "codex-home/sessions").rglob("*.jsonl"))
        records = [json.loads(line) for line in transcript.read_text().splitlines()]
        message = records[-1]["payload"]["content"][0]["text"]
        records[-1] = {
            "type": "event_msg",
            "payload": {"type": "user_message", "message": message},
        }
        transcript.write_text("".join(json.dumps(record) + "\n" for record in records))
    confirmation = h.cleanup_confirmation("interrupted")
    stopped = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
    )
    assert stopped.returncode == 0, stopped.stderr
    result = h.result("interrupted")
    assert result["turn_end_reason"] == "stopped", result.get("recovery_error")
    assert result["runtime"]["turn_id"] != lost_turn["last_turn_id"]
    resumed = h.run(
        "recovered",
        action="resume",
        extra=("--resume-from", str(h.root / "interrupted")),
    )
    assert resumed.returncode == 0, resumed.stderr


def test_lost_runner_recovery_repairs_a_partial_session_save(
    h: Harness, lost_turn: dict[str, Any]
) -> None:
    assert h.query("stop", "interrupted").returncode == 0
    result = h.result("interrupted")
    (h.root / "initial/session.json").write_text(json.dumps(lost_turn))
    confirmation = h.cleanup_confirmation("interrupted")
    stopped = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
    )
    assert stopped.returncode == 0, stopped.stderr
    state = json.loads((h.root / "initial/session.json").read_text())
    assert state["last_turn_id"] == result["runtime"]["turn_id"]
    resumed = h.run(
        "recovered",
        action="resume",
        extra=("--resume-from", str(h.root / "interrupted")),
    )
    assert resumed.returncode == 0, resumed.stderr
    latest = (h.root / "initial/session.json").read_bytes()
    stale = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
    )
    assert stale.returncode == 2 and "latest" in stale.stderr
    assert (h.root / "initial/session.json").read_bytes() == latest


def test_lost_runner_recovers_web_search_before_same_session_resume(
    h: Harness, lost_turn: dict[str, Any]
) -> None:
    events = h.root / "interrupted/events.jsonl"
    with events.open("a") as stream:
        stream.write(
            '{"type":"item.started","item":{"id":"item_13",'
            '"type":"web_search","id":"exec-search","query":"",'
            '"action":{"type":"other"}}}\n'
        )
    confirmation = h.cleanup_confirmation("interrupted")
    stopped = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
    )
    assert stopped.returncode == 0, stopped.stderr
    assert h.result("interrupted")["runtime"]["turn_id"] != lost_turn["last_turn_id"]
    resumed = h.run(
        "recovered",
        action="resume",
        extra=("--resume-from", str(h.root / "interrupted")),
    )
    assert resumed.returncode == 0, resumed.stderr
    assert h.result("recovered")["runtime"]["session_id"] == lost_turn["session_id"]


def test_cleanup_confirmation_cannot_override_live_processes(
    h: Harness, lost_turn: dict[str, Any]
) -> None:
    sys.path.insert(0, str(ROOT / ".agents/ops"))
    runtime: Any = importlib.import_module("lib.agent_runtime_impl")
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(20)"], start_new_session=True
    )
    try:
        result = h.result("interrupted")
        result["process"] = runtime.process_identity(sleeper.pid)
        (h.root / "interrupted/result.json").write_text(json.dumps(result))
        confirmation = h.cleanup_confirmation("interrupted")
        refused = h.query(
            "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
        )
        assert refused.returncode == 2 and "live agent" in refused.stderr
        assert sleeper.poll() is None
        assert h.result("interrupted")["cleanup_complete"] is False
        assert json.loads((h.root / "initial/session.json").read_text()) == lost_turn
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


@pytest.mark.parametrize("mutation", ["missing", "version"])
def test_resume_checks_the_saved_supervisor_confirmation(
    h: Harness, lost_turn: dict[str, Any], mutation: str
) -> None:
    confirmation = h.cleanup_confirmation("interrupted")
    stopped = h.query(
        "stop", "interrupted", extra=("--cleanup-confirmation", str(confirmation))
    )
    assert stopped.returncode == 0, stopped.stderr
    result = h.result("interrupted")
    if mutation == "missing":
        result.pop("cleanup_confirmation")
    else:
        result["cleanup_confirmation"]["schema_version"] = 999
    (h.root / "interrupted/result.json").write_text(json.dumps(result))
    (h.root / "args.txt").unlink()
    refused = h.run(
        "refused", action="resume", extra=("--resume-from", str(h.root / "interrupted"))
    )
    assert refused.returncode == 2 and "confirmation" in refused.stderr
    assert not (h.root / "args.txt").exists()
    assert not (h.root / "refused").exists()


def test_live_session_lock_rejects_concurrent_resume(h: Harness) -> None:
    proc = subprocess.Popen(
        h.cmd(extra=("--timeout", "15")),
        env={**h.env, "FAKE_SCENARIO": "hang"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_child(h)
        rejected = h.run(
            "concurrent",
            action="resume",
            extra=("--resume-from", str(h.root / "initial")),
        )
        assert rejected.returncode == 2 and "live runner" in rejected.stderr
        assert not (h.root / "concurrent").exists()
    finally:
        proc.terminate()
        proc.communicate(timeout=10)


@pytest.mark.parametrize("filename", ["result.json", "session.json"])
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
    proc = h.run(
        "rejected", action="resume", extra=("--resume-from", str(h.root / "initial"))
    )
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
    h.git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--allow-empty",
        "-qm",
        "implementation",
    )
    proc = h.run(
        "continued",
        action="resume",
        prompt="follow-up\n",
        extra=("--resume-from", str(h.root / "initial"), "--out", str(alias)),
    )
    assert proc.returncode == 0, proc.stderr
    assert alias.read_text() == "follow-up\n"
    assert Path(initial["final_path"]).read_text() == "implementation task\n"
    assert Path(h.result("continued")["final_path"]).read_text() == "follow-up\n"


def test_resume_cannot_overwrite_a_previous_record(h: Harness) -> None:
    assert h.run().returncode == 0
    original = (h.root / "initial/result.json").read_bytes()
    proc = h.run(
        "continued",
        action="resume",
        extra=(
            "--resume-from",
            str(h.root / "initial"),
            "--out",
            str(h.root / "initial/result.json"),
        ),
    )
    assert proc.returncode == 2
    assert (h.root / "initial/result.json").read_bytes() == original


def test_missing_executable_saves_a_failed_attempt(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(ROOT / ".agents/ops"))
    runtime: Any = importlib.import_module("lib.agent_runtime_impl")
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


@pytest.mark.parametrize("operation", ["resume", "stop_reused_pid"])
def test_existing_or_reused_process_identity_prevents_unsafe_actions(
    h: Harness, operation: str
) -> None:
    sys.path.insert(0, str(ROOT / ".agents/ops"))
    runtime: Any = importlib.import_module("lib.agent_runtime_impl")
    assert h.run().returncode == 0
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(20)"], start_new_session=True
    )
    try:
        result = h.result()
        result["process"] = runtime.process_identity(sleeper.pid)
        if operation == "stop_reused_pid":
            result["result"] = "running"
            result["process"]["start_ticks"] = "0"
        (h.root / "initial/result.json").write_text(json.dumps(result))
        if operation == "resume":
            proc = h.run(
                "rejected",
                action="resume",
                extra=("--resume-from", str(h.root / "initial")),
            )
        else:
            proc = h.query("stop")
        assert proc.returncode == 2, proc.stderr
        assert sleeper.poll() is None
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


def test_resume_accepts_config_relocation_and_comment_only_changes(h: Harness) -> None:
    assert h.run().returncode == 0
    config = h.root / "relocated.conf"
    config.write_bytes(CONFIG.read_bytes() + b"\n# documentation update\n")
    resumed = h.run(
        "relocated",
        action="resume",
        extra=("--resume-from", str(h.root / "initial"), "--config-file", str(config)),
    )
    assert resumed.returncode == 0, resumed.stderr
    assert (
        h.result("relocated")["runtime"]["session_id"]
        == h.result()["runtime"]["session_id"]
    )
    assert h.result("relocated")["contract"]["settings"]["source"] == str(config)
