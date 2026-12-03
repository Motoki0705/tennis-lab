"""Production merge launch with local Git, fake GitHub and a fake user manager."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_parent_session import OPS, ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import prepared, progression_path
from tests.e2e.agents_ops.test_wait_worker import connected, listening
from tests.support.agents_ops.model_pins import (
    REVIEW_AGENT,
    REVIEW_FIXED_MODEL,
    pin,
    switched_review_config,
)
from tests.support.agents_ops.native_registry import place_registry
from tests.support.agents_ops.runtime_dev import dev_command, dev_source

ROOT = OPS.parents[1]
OPS_PATHS = [
    ".agents/ops",
    "src/__init__.py",
    "src/utils/__init__.py",
    "src/utils/training_queue.py",
]
POLL_PROBES = """
import os
import socket
from types import SimpleNamespace

def _test_wait(address):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(12)
        channel.connect(address)
        channel.sendall(b"waiting")
        assert channel.recv(1) == b"C"

if (address := os.environ.get("MERGE_GATE_TEST_WAITER")):
    time = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: _test_wait(address))

if (engine_socket := os.environ.get("MERGE_GATE_TEST_POLL")):
    class TestEngine(Engine):
        def __init__(self, *args, **kwargs):
            self.elapsed = 0
            super().__init__(
                *args, **kwargs, clock=lambda: time.time() + self.elapsed, sleep=self.pause
            )

        def pause(self, seconds):
            _test_wait(engine_socket)
            self.elapsed += seconds

    Engine = TestEngine
"""
REVIEWER_HANDSHAKE = r"""
import json, os, socket, sys
from pathlib import Path

with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
    channel.settimeout(12)
    channel.connect(os.environ["MERGE_GATE_TEST_REVIEW"])
    channel.sendall(b"reviewing")
    assert channel.recv(1) == b"C"
result = {"verdict": "approve", "summary": "Passed", "major": []}
session = "review-fixture"
"""
# Both fakes report 6 input tokens, 3 of them cached, and 4 output tokens.
FAKE_REVIEWERS = {
    "codex": REVIEWER_HANDSHAKE
    + r"""
Path(sys.argv[sys.argv.index("--output-last-message") + 1]).write_text(json.dumps(result))
context = {
    "turn_id": "test-turn",
    "cwd": str(Path.cwd()),
    "model": sys.argv[sys.argv.index("--model") + 1],
    "effort": next(
        json.loads(arg.removeprefix("model_reasoning_effort="))
        for arg in sys.argv if arg.startswith("model_reasoning_effort=")
    ),
}
transcript = Path(os.environ["CODEX_HOME"]) / "sessions" / (session + ".jsonl")
transcript.parent.mkdir(parents=True)
transcript.write_text("".join(json.dumps(event) + "\n" for event in (
    {"type": "session_meta", "payload": {"id": session}},
    {"type": "turn_context", "payload": context},
)))
for event in (
    {"type": "thread.started", "thread_id": session},
    {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(result)}},
    {
        "type": "turn.completed",
        "usage": {"input_tokens": 6, "cached_input_tokens": 3, "output_tokens": 4},
    },
):
    print(json.dumps(event), flush=True)
""",
    "claude": REVIEWER_HANDSHAKE
    + r"""
sys.stdin.read()
for event in (
    {
        "type": "system",
        "subtype": "init",
        "session_id": session,
        "model": sys.argv[sys.argv.index("--model") + 1],
    },
    {
        "type": "result",
        "subtype": "success",
        "session_id": session,
        "is_error": False,
        "result": json.dumps(result),
        "structured_output": result,
        "usage": {
            "input_tokens": 1,
            "cache_creation_input_tokens": 2,
            "cache_read_input_tokens": 3,
            "output_tokens": 4,
        },
    },
):
    print(json.dumps(event), flush=True)
""",
}


def executable(path: Path, code: str) -> None:
    path.write_text(f"#!{sys.executable}\n" + code)
    path.chmod(0o700)


@pytest.fixture
def primary(parent_env: ParentEnv) -> ParentEnv:
    p = parent_env
    p.env.pop("AGENTS_TEST_DIRECT_MERGE_GATE")
    p.env.update(
        CODEX_HOME=str(p.root / "codex-home"),
        GH_CONFIG_DIR=str(p.root / "gh-config"),
        XDG_CONFIG_HOME=str(p.root / "xdg-config"),
        TRAINING_QUEUE_DIR=str(p.root / "queue"),
        PARENT_LOCAL_JOBS_DIR=str(p.root / "local-jobs"),
        MERGE_GATE_TEST_LAUNCHES=str(p.root / "service-starts.jsonl"),
        MERGE_GATE_TEST_BOOTSTRAP=str(ROOT / "tests/support/agents_ops/http_bootstrap"),
    )
    # The controller and the poll probes must use the same review implementation.
    shutil.copytree(
        OPS,
        p.repo / ".agents/ops",
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "target"),
    )
    for source in OPS_PATHS[1:]:
        target = p.repo / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    impl = p.repo / ".agents/ops/review/merge_gate_impl.py"
    with impl.open("a") as stream:
        stream.write(POLL_PROBES)
    run_git(p.repo, "add", "-f", "--", *OPS_PATHS)
    run_git(p.repo, "commit", "-m", "install controller and poll probes")
    # Like a generation, the CLI and the controller run a frozen source tree
    # apart from the configured checkout, which git-sync may move.
    frozen = p.root / "frozen"
    for source in OPS_PATHS:
        target = frozen / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if source == ".agents/ops":
            shutil.copytree(
                p.repo / source, target, ignore=shutil.ignore_patterns("__pycache__")
            )
        else:
            shutil.copyfile(p.repo / source, target)
    place_registry(frozen)
    p.env["PYTHONPATH"] = str(frozen / ".agents/ops")
    p.env.update(dev_source(frozen, repo=p.repo))
    executable(
        p.root / "bin/systemd-run",
        Path(__file__).with_name("fake_merge_gate_service.py").read_text(),
    )
    executable(
        p.root / "bin/systemctl",
        """import sys
assert sys.argv[1:3] == ["--user", "show"]
if "--value" in sys.argv:
    assert sys.argv[3:] == ["--property=Version", "--value"]
    print("255")
else:
    assert sys.argv[4:] == ["--property=LoadState,ActiveState"]
    print("LoadState=not-found")
    print("ActiveState=inactive")
""",
    )
    return p


def launches(p: ParentEnv) -> list[dict[str, Any]]:
    path = Path(p.env["MERGE_GATE_TEST_LAUNCHES"])
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text().splitlines()]


def review_args(
    p: ParentEnv, runner: Path, model: str = REVIEW_FIXED_MODEL
) -> tuple[str, ...]:
    return (
        "review-request",
        "--prs",
        "100",
        *p.review_flags(model),
        "--instruction-file",
        p.note("変更をレビューする。"),
        "--evidence-file",
        p.note("現HEADの受入結果を確認した。"),
        "--agent-exec",
        str(runner),
    )


@pytest.mark.parametrize("reviewer", ["codex", "claude"])
def test_git_sync_during_merge_wait_neither_stops_the_controller_nor_the_waiter(
    primary: ParentEnv, reviewer: str
) -> None:
    p = primary
    prepared(p)
    frozen = Path(p.env["TL_RUNTIME_ROOT"])
    if reviewer != REVIEW_AGENT:
        # The other reviewer runs from the same pins with only REVIEW_AGENT switched.
        for root in (p.repo, frozen):
            switched_review_config(root / ".agents/ops/lib/agents.conf", reviewer)
        run_git(p.repo, "commit", "-qam", "switch the reviewer agent")
    executable(p.root / f"bin/{reviewer}", FAKE_REVIEWERS[reviewer])
    pending = p.state()
    pending["prs"][0]["statusCheckRollup"][0].update(status="QUEUED", conclusion="")
    p.save(pending)
    origin, producer = p.root / "origin.git", p.root / "producer"
    run_git(p.repo, "clone", "--bare", ".", str(origin))
    run_git(p.repo, "remote", "add", "origin", str(origin))
    run_git(p.repo, "clone", str(origin), str(producer))
    prompt = ".agents/ops/review/prompt_template.md"
    with (producer / prompt).open("a") as template:
        template.write("\nNew controller source on main.\n")
    run_git(producer, "add", "--", prompt)
    run_git(
        producer,
        "-c",
        "user.name=Producer",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "update controller source",
    )
    new = run_git(producer, "rev-parse", "HEAD")
    run_git(producer, "push", "origin", "main")

    with tempfile.TemporaryDirectory(prefix="merge-gate-test-") as short:
        review, poll, stopped = (
            Path(short) / name for name in ("review", "poll", "stopped")
        )
        p.env.update(
            MERGE_GATE_TEST_REVIEW=str(review),
            MERGE_GATE_TEST_POLL=str(poll),
            MERGE_GATE_TEST_STOPPED=str(stopped),
        )
        with (
            listening(review) as reviewing,
            listening(poll) as polling,
            listening(stopped) as done,
        ):
            # A saved reference to the checkout's runner starts the
            # agent-runtime entry of the controller's own launch.
            runner = p.repo / ".agents/ops/lib/agent_exec.sh"
            model = pin(f"REVIEW_{reviewer.upper()}_MODEL")
            result = json.loads(p.cli(*review_args(p, runner, model)).stdout)
            path = progression_path(p, result)
            (launch,) = launches(p)
            assert launch["command"][1:4] == ["--dev", str(frozen), "merge-gate"]
            assert Path(launch["cwd"]) == p.repo
            assert json.loads(path.read_text())["checkout"] == str(p.repo)
            for env, value in launch["env"].items():
                assert value == p.env.get(env), env
            with connected(reviewing) as channel:
                assert channel.recv(64) == b"reviewing"
                channel.sendall(b"C")
            with connected(polling) as controller:
                assert controller.recv(64) == b"waiting"
                events = json.loads(path.read_text())["events"]
                after = max((event["id"] for event in events), default=0)
                with subprocess.Popen(
                    [
                        *dev_command("parent", source=frozen),
                        "--repo",
                        "o/r",
                        "--parent",
                        "1",
                        "wait-merge",
                        "--run-id",
                        result["review_run_id"],
                        "--after",
                        str(after),
                        "--timeout",
                        "12",
                    ],
                    cwd=p.repo,
                    env=p.env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                ) as waiter:
                    try:
                        synced = subprocess.run(
                            dev_command(
                                "git-sync", "--repo", str(p.repo), source=frozen
                            ),
                            cwd=p.repo,
                            env=p.env,
                            text=True,
                            capture_output=True,
                            timeout=10,
                            check=False,
                        )
                        assert synced.returncode == 0, synced.stdout + synced.stderr
                        assert json.loads(synced.stdout)["head_after"] == new
                        assert waiter.poll() is None
                        ci = p.state()
                        ci["prs"][0]["statusCheckRollup"][0].update(
                            status="COMPLETED", conclusion="SUCCESS"
                        )
                        p.save(ci)
                        controller.sendall(b"C")
                        stdout, stderr = waiter.communicate(timeout=12)
                    finally:
                        if waiter.poll() is None:
                            waiter.kill()
            assert waiter.returncode == 0, stdout + stderr
            assert json.loads(stdout)["events"][-1]["id"] > after
            joined = json.loads(
                p.cli(
                    "wait-merge", "--run-id", result["review_run_id"], "--timeout", "10"
                ).stdout
            )
            assert joined["status"] == "completed", joined
            assert joined["review_usage"]["confirmed_launches"] == 1
            (usage,) = joined["review_usage"]["rounds"]
            # Claude's cache tokens count as input, as Codex's already do.
            assert {
                key: usage[key]
                for key in ("input_tokens", "cached_input_tokens", "output_tokens")
            } == {"input_tokens": 6, "cached_input_tokens": 3, "output_tokens": 4}
            assert len([call for call in p.calls() if call[:2] == ["pr", "merge"]]) == 1
            with connected(done) as notice:
                assert notice.recv(64) == b"0"
    assert len(launches(p)) == 1
    assert "New controller source" not in (frozen / prompt).read_text()


def test_start_failure_is_visible_and_continue_launches_a_fresh_unit(
    primary: ParentEnv,
) -> None:
    p = primary
    _, fake, calls = prepared(p)
    p.env["MERGE_GATE_TEST_FAIL_START"] = "1"
    result = p.cli(*review_args(p, fake), ok=False)
    assert result.returncode == 2
    assert "injected start failure" in result.stderr
    paused = json.loads(p.cli("wait-merge", "--timeout", "2").stdout)
    assert paused["status"] == "parent_wait"
    assert paused["events"][-1]["reason"] == "controller_start_failed"
    assert not calls.read_text()
    (first,) = launches(p)
    del p.env["MERGE_GATE_TEST_FAIL_START"]

    continued = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            paused["review_run_id"],
            "--instruction-file",
            p.note("実行環境を修復した。"),
            "--wait",
        ).stdout
    )
    assert continued["status"] == "completed", continued
    assert continued["review_run_id"] == paused["review_run_id"]
    assert len(calls.read_text().splitlines()) == 1
    resumed = launches(p)[-1]
    assert resumed["unit"] != first["unit"]
    assert resumed["command"][:4] == first["command"][:4]


def test_service_requires_auto_merge_opt_in_from_its_caller(
    primary: ParentEnv,
) -> None:
    p = primary
    _, fake, calls = prepared(p)
    del p.env["AGENT_AUTO_MERGE"]
    paused = json.loads(p.cli(*review_args(p, fake), "--wait").stdout)
    assert paused["events"][-1]["reason"] == "auto_merge_disabled", paused
    assert not calls.read_text()
    (launch,) = launches(p)
    assert launch["env"]["AGENT_AUTO_MERGE"] is None
