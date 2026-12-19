"""Real lead and registry with isolated state and a read-only GitHub double."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"

FAKE_GH = r"""
import json, os, sys
args=sys.argv[1:]
with open(os.environ["LEAD_GH_CALLS"],"a") as calls:
    print(json.dumps(args),file=calls)
assert args[args.index("--method")+1]=="GET",args
if args[-1]==os.getenv("LEAD_FAIL_GET_PATH"):sys.exit(1)
issue=json.load(open(os.environ["LEAD_GH_STATE"]))["issues"][args[-1].split("/")[-1]]
print("HTTP/1.1 200 OK")
print()
print(json.dumps(issue))
"""


def run_git(directory: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=directory, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


@dataclass
class LeadEnv:
    root: Path
    repo: Path
    env: dict[str, str]
    state_path: Path
    calls_path: Path
    formats: Any

    def state(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.state_path.read_text()))

    def save(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, ensure_ascii=False))

    def calls(self) -> list[list[str]]:
        return [json.loads(line) for line in self.calls_path.read_text().splitlines()]

    def note(self, text: str = "確認済みの証拠・次の操作。") -> str:
        path = self.root / "note.md"
        path.write_text(text)
        return str(path)

    def cli(
        self,
        *args: str,
        issue: str = "1",
        repo: str = "o/r",
        ok: bool | None = True,
        extra: dict[str, str] | None = None,
        summary: str | None = "テストの要約",
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if (
            (args[0] == "start" or (args[0] == "handoff" and "--accept" in args))
            and "--summary" not in args
            and summary is not None
        ):
            args = (*args, "--summary", summary)
        command = list(args)
        if args[0] not in ("board", "display", "assignments"):
            command[1:1] = [issue, "--repo", repo]
        result = subprocess.run(
            [sys.executable, "-m", "lead", *command],
            cwd=self.repo,
            env={**self.env, **(extra or {})},
            input=stdin,
            text=True,
            capture_output=True,
            timeout=90,
            check=False,
        )
        if ok is True:
            assert result.returncode == 0, result.stderr + result.stdout
        elif ok is False:
            assert result.returncode != 0, result.stdout
        return result

    def migrate_board(self) -> None:
        access = importlib.import_module("board.access")
        storage = importlib.import_module("board.storage")
        storage.Store(storage.directory(self.env)).migrate_sessions(
            access.registry(self.env), initialize=True
        )


@pytest.fixture
def lead_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LeadEnv:
    monkeypatch.syspath_prepend(str(OPS))
    formats = importlib.import_module("issues.format")
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "init", "--initial-branch=main")
    # Seed capture/restore may copy or delete this repo immediately after Git
    # returns. Keep automatic maintenance inside the command's lifetime.
    run_git(repo, "config", "maintenance.autoDetach", "false")
    run_git(repo, "config", "gc.autoDetach", "false")
    run_git(repo, "config", "user.name", "Test Operator")
    run_git(repo, "config", "user.email", "test@example.invalid")
    (repo / "input.txt").write_text("base\n")
    run_git(repo, "add", "input.txt")
    run_git(repo, "commit", "-m", "baseline")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(f"#!{sys.executable}\n" + FAKE_GH)
    gh.chmod(0o755)
    for agent in ("claude", "codex"):
        path = bin_dir / agent
        path.write_text(
            "#!/bin/sh\necho 'a test must never launch an agent' >&2\nexit 97\n"
        )
        path.chmod(0o755)
    body = "検証する内容"
    issues = {
        str(n): {
            "id": 10000 + n,
            "number": n,
            "repository_url": "https://api.github.com/repos/o/r",
            "title": f"[開発] 親{n}",
            "body": body,
            "labels": [{"name": "issue:parent"}],
            "state": "open",
            "state_reason": None,
            "created_at": "2026-10-31T00:00:00Z",
        }
        for n in (1, 2)
    }
    state_path = tmp_path / "github.json"
    state_path.write_text(
        json.dumps(
            {
                "issues": issues,
                "parents": {},
                "comments": {"1": []},
                "prs": [],
                "next": 10,
                "default_branch": "main",
            }
        )
    )
    calls_path = tmp_path / "calls.jsonl"
    calls_path.touch()
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "CODEX_THREAD_ID",
            "CODEX_SESSION_ID",
            "CLAUDE_CODE_SESSION_ID",
            "CLAUDE_CODE_PARENT_SESSION_ID",
            "CLAUDE_CODE_AGENT_ID",
        }
        and not k.startswith("HERDR_")
    }
    env.update(
        PATH=str(bin_dir) + os.pathsep + env["PATH"],
        PYTHONPATH=str(OPS),
        PYTHONDONTWRITEBYTECODE="1",
        XDG_STATE_HOME=str(tmp_path / "private-state"),
        CLAUDE_CODE_SESSION_ID="private-session-a-unique",
        LEAD_GH_STATE=str(state_path),
        LEAD_GH_CALLS=str(calls_path),
        # Processes started outside this test process (agy TUI fixtures) are
        # development launches configured for the fixture repository.
        TL_REPO_ROOT=str(repo),
    )
    # Lead operations must never reach the host Herdr executable. Display
    # integration tests explicitly replace this sentinel with their fake CLI.
    herdr = bin_dir / "herdr"
    herdr.write_text(
        "#!/bin/sh\necho 'unexpected Herdr access from lead fixture' >&2\nexit 99\n"
    )
    herdr.chmod(0o755)
    return LeadEnv(tmp_path, repo, env, state_path, calls_path, formats)
