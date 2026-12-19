"""``tl lead worker``: Codex worker turns through the real common runner.

Contracts kept here:

- ``start`` makes ``<main>/.claude/worktrees/lead-<N>-<NAME>`` on branch
  ``lead/<N>/<NAME>`` from the base commit, initializes it, runs one runner turn
  with ``--run-dir .../turn-001`` and waits for it; the JSON reports the runner's
  end reason, selected/effective settings, the final message and the changes.
- ``--model/--effort`` are passed through untouched and recorded by the runner.
- ``send`` resumes the same runtime session from the latest turn.
- A second ``start`` of a worker that has a session is refused (use ``send``).
- ``--in-place`` / ``--read-only`` run in the lead's worktree without a new one.
- A runner failure is a failure (non-zero exit code); a runner pre-refusal is a
  ``refused`` result, leaves no turn behind and the same ``start`` then reuses
  the created worktree.
- An unreconciled previous turn makes ``send`` a refusal that says to ``stop``.
- ``result`` / ``list`` read records and git only; they launch no agent.
- One ``start``/``send`` of a worker runs at a time; a worker in the lead's
  worktree does not continue after the lead switched branch.

Layer: e2e through ``lead.cli.main`` in-process, so the one storage-tier step
(``workers.prepare_worktree``) can be replaced; everything else is real (git,
``tl --dev`` child launch of ``agent-runtime``, the runner, the offline
``fake_agent_cli.py`` as ``codex``). Reused: the agents_ops conftest isolation
(XDG state, fake D:, development launch). Cost: one or a few runner launches
per case, no sleeps, each case well under 5 s.
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib
import io
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.model_pins import WORKER_DEFAULT_MODEL, WORKER_SOL_MODEL
from tests.support.agents_ops.runtime_dev import use_repository

FAKE = Path(__file__).with_name("fake_agent_cli.py")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@dataclass
class Lead:
    root: Path
    repo: Path
    base: str
    head: str
    prepared: list[tuple[Path, Path]] = field(default_factory=list)

    def run(self, *argv: str) -> tuple[int, dict[str, Any]]:
        cli = importlib.import_module("lead.cli")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.main(list(argv))
        return code, json.loads(buffer.getvalue())

    def prompt(self, name: str, text: str) -> str:
        path = self.root / f"{name}.md"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def invocations(self) -> list[list[str]]:
        path = self.root / "invocations.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def worker_dir(self, name: str, issue: int = 7) -> Path:
        records = importlib.import_module("lead.records")
        return Path(records.issue_dir("o/r", issue)) / "workers" / name

    def worker(self, name: str) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(
            (self.worker_dir(name) / "worker.json").read_text()
        )
        return value


@pytest.fixture
def lead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lead:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "remote", "add", "origin", "https://github.com/o/r.git")
    (repo / ".gitignore").write_text(".claude/\n")
    ident = ("-c", "user.name=test", "-c", "user.email=test@example.com")
    _git(repo, "add", ".gitignore")
    _git(repo, *ident, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "a.txt").write_text("lead change\n")
    _git(repo, "add", "a.txt")
    _git(repo, *ident, "commit", "-qm", "lead head")
    head = _git(repo, "rev-parse", "HEAD")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    codex = bin_dir / "codex"
    codex.write_bytes(FAKE.read_bytes())
    codex.chmod(0o700)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args.txt"))
    monkeypatch.setenv("FAKE_CWD", str(tmp_path / "cwd.txt"))
    monkeypatch.setenv("FAKE_INVOCATIONS", str(tmp_path / "invocations.jsonl"))
    monkeypatch.delenv("FAKE_SCENARIO", raising=False)
    use_repository(monkeypatch, repo)
    state = Lead(tmp_path, repo.resolve(), base, head)
    workers = importlib.import_module("lead.workers")

    def prepare(main: Path, tree: Path) -> None:
        state.prepared.append((main, tree))

    monkeypatch.setattr(workers, "prepare_worktree", prepare)
    return state


def _start(lead: Lead, *extra: str, name: str = "alpha") -> tuple[int, dict[str, Any]]:
    prompt = lead.prompt(f"{name}-task", "Implement the parser.\n")
    return lead.run(
        "worker",
        "start",
        "--issue",
        "7",
        "--name",
        name,
        "--prompt-file",
        prompt,
        *extra,
    )


@pytest.mark.parametrize("ref", ["", "  "])
def test_explicit_empty_base_never_selects_head(lead: Lead, ref: str) -> None:
    code, answer = _start(lead, "--base", ref)
    assert code == 2 and answer["reason"] == "base_unknown"
    assert not lead.prepared and not lead.invocations()
    assert not (lead.worker_dir("alpha") / "worker.json").exists()


def test_worker_state_cannot_be_written_under_git(
    lead: Lead, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(lead.repo / "logs"))
    code, answer = _start(lead, "--in-place")
    assert code == 2 and answer["reason"] == "state_in_worktree"
    assert not (lead.repo / "logs").exists() and not lead.invocations()


def test_start_runs_in_its_own_worktree_from_the_base(lead: Lead) -> None:
    code, out = _start(lead, "--base", lead.base)

    tree = lead.repo / ".claude/worktrees/lead-7-alpha"
    assert code == 0, out
    assert out["status"] == "completed"
    assert (out["worker"], out["turn"], out["kind"]) == ("alpha", 1, "start")
    assert (out["worktree"], out["branch"]) == (str(tree), "lead/7/alpha")
    assert _git(tree, "rev-parse", "HEAD") == lead.base
    assert _git(tree, "branch", "--show-current") == "lead/7/alpha"
    assert lead.prepared == [(lead.repo, tree)]
    # The CLI ran in the new worktree with the preamble before the lead's text.
    assert Path(lead.root / "cwd.txt").read_text() == str(tree)
    final = out["final"]["text"]
    assert final.index("リードからの委任") < final.index("Implement the parser.")
    assert str(tree) in final
    assert out["selected"]["model"] == WORKER_DEFAULT_MODEL
    assert out["effective"]["model"] == out["selected"]["model"]
    assert out["changes"]["commits"] == 0 and out["changes"]["uncommitted"] == 0
    worker = lead.worker("alpha")
    run_dir = lead.worker_dir("alpha") / "turn-001"
    assert worker["version"] == 1
    assert (worker["mode"], worker["in_place"]) == ("write", False)
    assert worker["base_commit"] == lead.base
    assert [(t["turn"], t["kind"], t["run_dir"]) for t in worker["turns"]] == [
        (1, "start", str(run_dir))
    ]
    record = json.loads((run_dir / "result.json").read_text())
    assert record["contract"]["task_id"] == "lead-7-alpha"
    assert record["contract"]["branch"] == "lead/7/alpha"


def test_model_and_effort_are_passed_through(lead: Lead) -> None:
    code, out = _start(
        lead, "--in-place", "--model", WORKER_SOL_MODEL, "--effort", "high"
    )

    assert code == 0, out
    args = lead.invocations()[-1]
    assert args[args.index("--model") + 1] == WORKER_SOL_MODEL
    assert 'model_reasoning_effort="high"' in args
    expected = {"model": WORKER_SOL_MODEL, "effort": "high"}
    assert out["selected"] == expected
    assert out["effective"] == expected


def test_send_continues_the_same_session(lead: Lead) -> None:
    assert _start(lead)[0] == 0
    prompt = lead.prompt("follow-up", "Also handle empty input.\n")

    code, out = lead.run(
        "worker", "send", "--issue", "7", "--name", "alpha", "--prompt-file", prompt
    )

    assert code == 0, out
    assert (out["status"], out["turn"], out["kind"]) == ("completed", 2, "send")
    first, second = lead.invocations()
    assert "resume" not in first
    assert "resume" in second and "private-codex-session" in second
    assert out["final"]["text"] == "Also handle empty input.\n"
    directory = lead.worker_dir("alpha")
    record = json.loads((directory / "turn-002/result.json").read_text())
    assert record["session_root"] == str(directory / "turn-001")
    assert [t["kind"] for t in lead.worker("alpha")["turns"]] == ["start", "send"]


def test_send_after_an_unreconciled_turn_says_to_stop_first(lead: Lead) -> None:
    assert _start(lead, "--in-place")[0] == 0
    # The state a lead session that died with its runner leaves behind.
    path = lead.worker_dir("alpha") / "turn-001/result.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "result": "running"}))
    prompt = lead.prompt("follow-up", "continue\n")

    code, out = lead.run(
        "worker", "send", "--issue", "7", "--name", "alpha", "--prompt-file", prompt
    )

    assert code == 2
    assert (out["status"], out["reason"]) == ("refused", "runner_refused")
    assert "still running or unreconciled" in out["detail"]
    assert "tl lead worker stop" in out["next"]
    assert len(lead.worker("alpha")["turns"]) == 1
    assert not (lead.worker_dir("alpha") / "turn-002").exists()


def test_start_of_an_existing_worker_is_refused(lead: Lead) -> None:
    assert _start(lead)[0] == 0

    code, out = _start(lead)

    assert code == 2
    assert (out["status"], out["reason"]) == ("refused", "worker_exists")
    assert "tl lead worker send" in out["next"]
    assert len(lead.invocations()) == 1


@pytest.mark.parametrize(
    ("flag", "cli_mode_arg"),
    [
        ("--in-place", "--dangerously-bypass-approvals-and-sandbox"),
        ("--read-only", "read-only"),
    ],
)
def test_lead_worktree_modes_create_no_worktree(
    lead: Lead, flag: str, cli_mode_arg: str
) -> None:
    code, out = _start(lead, flag)

    assert code == 0, out
    assert not (lead.repo / ".claude").exists()
    assert lead.prepared == []
    assert Path(lead.root / "cwd.txt").read_text() == str(lead.repo)
    assert cli_mode_arg in lead.invocations()[-1]
    worker = lead.worker("alpha")
    assert (worker["worktree"], worker["branch"]) == (str(lead.repo), "main")
    assert worker["base_commit"] == lead.head
    expected = ("write", True) if flag == "--in-place" else ("read-only", False)
    assert (worker["mode"], worker["in_place"]) == expected


def test_runner_failure_returns_the_runner_exit_code(
    lead: Lead, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SCENARIO", "exit_error")

    code, out = _start(lead, "--in-place")

    assert code == 7
    assert out["status"] == "cli_error"
    assert out["runner"]["result"] == "failed"
    assert "exit_code" not in out


def test_pre_refusal_leaves_no_turn_and_start_reuses_the_worktree(lead: Lead) -> None:
    code, out = _start(lead, "--effort", "extreme")

    tree = lead.repo / ".claude/worktrees/lead-7-alpha"
    assert code == 2
    assert (out["status"], out["reason"]) == ("refused", "runner_refused")
    assert "effort" in out["detail"]
    assert lead.worker("alpha")["turns"] == []
    assert tree.is_dir() and lead.invocations() == []

    code, out = _start(lead)

    assert code == 0, out
    assert (out["status"], out["turn"], out["worktree"]) == ("completed", 1, str(tree))
    assert lead.prepared == [(lead.repo, tree)]


@pytest.mark.parametrize("place", ["isolated", "in-place"])
def test_retry_does_not_use_a_different_checkout(lead: Lead, place: str) -> None:
    mode = [] if place == "isolated" else ["--in-place"]
    assert _start(lead, *mode, "--effort", "invalid")[0] == 2
    work = Path(lead.worker("alpha")["worktree"])
    if place == "isolated":
        _git(work, "reset", "--soft", lead.base)
        code, result = _start(lead)
    else:
        other = lead.root / "other"
        _git(lead.repo, "worktree", "add", "--detach", str(other), lead.head)
        with contextlib.chdir(other):
            code, result = _start(lead, *mode)
    assert code == 2 and result["reason"] == "worktree_differs"
    assert not lead.invocations()


def test_result_and_list_only_read_records(lead: Lead) -> None:
    assert _start(lead)[0] == 0
    assert _start(lead, "--read-only", name="scout")[0] == 0
    tree = lead.repo / ".claude/worktrees/lead-7-alpha"
    (tree / "draft.txt").write_text("worker output\n")
    launched = len(lead.invocations())

    code, out = lead.run("worker", "result", "--issue", "7", "--name", "alpha")

    assert code == 0, out
    assert (out["status"], out["turn"]) == ("completed", 1)
    assert out["changes"]["uncommitted"] == 1
    assert "Implement the parser." in out["final"]["text"]

    code, listing = lead.run("worker", "list", "--issue", "7")

    assert code == 0
    rows = {row["name"]: row for row in listing["workers"]}
    assert set(rows) == {"alpha", "scout"}
    assert (rows["alpha"]["turns"], rows["alpha"]["last"]["status"]) == (1, "completed")
    assert rows["scout"]["mode"] == "read-only"

    # stop of a finished turn only reconciles the record.
    code, stopped = lead.run("worker", "stop", "--issue", "7", "--name", "alpha")

    assert code == 0, stopped
    assert stopped["status"] == "completed"
    assert stopped["stop"]["runner_alive"] is False
    assert len(lead.invocations()) == launched


def test_second_turn_of_a_worker_is_refused_while_one_runs(lead: Lead) -> None:
    """Two turns of one worker never run together (they share worker.json)."""
    lock = lead.worker_dir("alpha") / "turn.lock"
    lock.parent.mkdir(parents=True)
    handle = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)  # the turn that is still running

        code, out = _start(lead)
    finally:
        os.close(handle)

    assert (code, out["reason"]) == (2, "worker_busy")
    assert lead.invocations() == []
    assert not (lead.worker_dir("alpha") / "worker.json").exists()


def test_in_place_worker_does_not_continue_on_another_branch(lead: Lead) -> None:
    """The runner ties a session to its branch; say so before launching."""
    code, _ = _start(lead, "--in-place")
    assert code == 0
    _git(lead.repo, "checkout", "-q", "-b", "other")
    launched = len(lead.invocations())

    code, out = lead.run(
        "worker", "send", "--issue", "7", "--name", "alpha",
        "--prompt-file", lead.prompt("more", "Continue.\n"),
    )  # fmt: skip

    assert (code, out["reason"]) == (2, "worker_branch_changed")
    assert "main" in out["detail"] and "other" in out["detail"]
    assert len(lead.invocations()) == launched
    assert len(lead.worker("alpha")["turns"]) == 1
