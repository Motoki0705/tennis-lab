"""Content contracts and the workflow CLI, using executable agy/gh fakes only."""

from __future__ import annotations

import functools
import hashlib
import html
import importlib
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tests.support.agents_ops.directory_seed import DirectorySeed
from tests.support.agents_ops.runtime_dev import use_repository
from tests.support.agents_ops.unsplit_checklists import (
    WITH_CANDIDATES,
    WITH_DESCRIPTION,
    historical_issue,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / ".agents/ops"), str(ROOT / ".agents/ops/lib")]
cli: Any = importlib.import_module("issue_supplement.cli")
pipeline: Any = importlib.import_module("issue_supplement.pipeline")
github: Any = importlib.import_module("issue_supplement.github")
publication: Any = importlib.import_module("issue_supplement.publication")
issue_format: Any = importlib.import_module("issues.format")
policy: Any = importlib.import_module("lib.json_values")
judgements: Any = importlib.import_module("issue_supplement.archive")


@pytest.fixture(scope="module")
def original() -> str:
    return str(
        historical_issue(
            {
                "目的・背景": (
                    "#17 を https://example.invalid/guide で確認する。@reviewer と 2.5 秒を比較する。\n\n"
                    "> 人間の引用はそのまま。\n> 続きも保つ。\n\n"
                    "<!-- metadata: a  b -->\n\n"
                    "```python\n## 見出しの例\nvalue = 17\n```\n\n"
                    "インラインは `model_v2` と `` `nested` ``。\n\n"
                    "1. 準備する。\n2. 確認する。"
                ),
                "全体のスコープ": "- [ ] 推論を確認する。\n- [x] 記録を保存する。",
                "全体方針・合意事項": "要件合意はまだない。",
                "全体の完了条件": "- [ ] 出力の内容を確認する。",
                "進捗概要": "未着手。",
                "依存関係・進め方": "先行依存なし。",
            }
        )
    )


@pytest.mark.parametrize(
    "token",
    [
        "ghp_" + "a" * 36,
        "ghs_" + "a" * 36,
        "github_pat_" + "a" * 82,
        "ya29." + "a" * 60,
        "1//" + "a" * 50,
        "1/" + "a" * 40,
    ],
)
def test_github_and_google_token_shapes_are_rejected(token: str) -> None:
    assert "token_like_output" in publication.publication_errors("本文 " + token)


@pytest.mark.parametrize(
    "text",
    [
        "conversation_id=private-conversation",
        '"session_id": "private-conversation"',
        "session ID: private-conversation",
    ],
)
def test_public_diagnostics_redact_the_session_value_as_well_as_its_key(
    text: str,
) -> None:
    assert "private-conversation" not in publication.public_text(text)


class Clock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def now(self) -> float:
        return self.seconds

    def sleep(self, seconds: float) -> None:
        self.seconds += seconds


@pytest.mark.parametrize("changing", [False, True])
def test_stability_observes_a_full_minute_or_fails_after_ten_minutes(
    changing: bool,
) -> None:
    clock = Clock()
    client = SimpleNamespace(
        issue=lambda _: {
            "body": str(
                int(clock.seconds // 10) if changing else int(clock.seconds >= 10)
            )
        }
    )
    if changing:
        with pytest.raises(ValueError, match="body_stability_timeout"):
            pipeline.stable_issue(client, 1, clock=clock.now, sleep=clock.sleep)
        assert clock.seconds == 600
    else:
        assert pipeline.stable_issue(client, 1, clock=clock.now, sleep=clock.sleep) == {
            "body": "1"
        }
        assert clock.seconds == 70


def test_stability_deadline_includes_time_spent_reading_github() -> None:
    clock = Clock()

    def issue(_: int) -> dict[str, str]:
        if clock.seconds:
            clock.seconds += 601
        return {"body": "unchanged"}

    with pytest.raises(ValueError, match="body_stability_timeout"):
        pipeline.stable_issue(
            SimpleNamespace(issue=issue), 1, clock=clock.now, sleep=clock.sleep
        )


@dataclass
class SupplementEnv:
    root: Path
    repo: Path
    original: str
    supplemented: str
    agy: Path

    def state(self) -> dict[str, Any]:
        return json.loads((self.root / "github.json").read_text())  # type: ignore[no-any-return]

    def save(self, state: dict[str, Any]) -> None:
        (self.root / "github.json").write_text(json.dumps(state))

    def set_checklist(self, text: str) -> None:
        self.original = self.original.replace(issue_format.NO_CHILDREN, text)
        self.supplemented = self.supplemented.replace(issue_format.NO_CHILDREN, text)
        state = self.state()
        state["issue"]["body"] = self.original
        self.save(state)

    def fail_history(
        self,
        reads_from_now: int = 1,
        *,
        repeat: bool = False,
        invalid_response: bool = False,
    ) -> None:
        state = self.state()
        state["history_failure"] = {
            "read": state.get("history_reads", 0) + reads_from_now,
            "repeat": repeat,
            "invalid_response": invalid_response,
        }
        self.save(state)

    def require_final(self) -> dict[str, Any]:
        reader = importlib.import_module("issues.github").GitHub("o/r")
        api = importlib.import_module("issues.supplement_state")
        issue: dict[str, Any] = reader.issue(1)
        if (
            api.supplement_state(
                [row["name"] for row in issue["labels"]],
                issue["created_at"],
                api.read_enabled_since(reader),
                body=issue["body"],
            )
            == "pending"
        ):
            raise ValueError("pending")
        return issue

    def turns(self, *outputs: dict[str, Any]) -> None:
        (self.root / "turns.json").write_text(
            json.dumps([{"structured_output": output} for output in outputs])
        )

    def writer(
        self, content: str | None = None, *, after: str = "## 目的・背景"
    ) -> dict[str, Any]:
        return {
            "supplements": [
                {
                    "after": after,
                    "content": content
                    if content is not None
                    else "背景の根拠は [guide](https://example.invalid/background) にある。7秒の例。",
                }
            ],
            "notes": "private-log conversation_id=private-conversation /home/private-person/token.json",
        }

    def run(self, command: str, *, attempt: int = 1, manual: bool = False) -> int:
        args = [
            command,
            "--repo",
            "o/r",
            "--enabled-since",
            self.state()["enabled_since"]
            if self.state().get("variable_status") != 404
            else "",
            "--issue-number",
            "1",
            "--attempt",
            str(attempt),
            "--bundle",
            str(self.root / f"handoff-{attempt}.json"),
            "--summary",
            str(self.root / "summary.md"),
        ]
        if command == "supplement":
            args += [
                "--run-dir",
                str(self.root / f"private-{attempt}"),
                "--agy",
                str(self.agy),
            ]
        if manual:
            args += ["--manual"]
        return int(cli.main(args))

    def bundle(self, attempt: int = 1) -> dict[str, Any]:
        return json.loads((self.root / f"handoff-{attempt}.json").read_text())  # type: ignore[no-any-return]

    def calls(self, name: str) -> list[Any]:
        path = self.root / f"{name}-calls.jsonl"
        return (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )

    def mutations(self) -> list[Any]:
        return [
            call
            for call in self.calls("gh")
            if call["method"] != "GET" and call["endpoint"] != "graphql"
        ]


PASS = {"verdict": "pass", "differences": []}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture(scope="module")
def controller_seed(tmp_path_factory: pytest.TempPathFactory) -> DirectorySeed:
    root = tmp_path_factory.mktemp("supplement-controller")
    repo = root / "repo"
    package = repo / ".agents/ops/issue_supplement"
    shutil.copytree(
        ROOT / ".agents/ops/issue_supplement",
        package,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # The model's fixed checkout must include any shipped agy hook assets.
    # Including the shared path reproduces the exclusive-create failure if it returns.
    for relative in (".agents/hooks.json",):
        if (source := ROOT / relative).is_file():
            target = repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    (repo / ".gitignore").write_text("*.ignored\n")
    (repo / "history.txt").write_text("previous commit\n")
    git(repo, "init", "-q", "-b", "main")
    # Seed capture can start as soon as Git returns from the last commit.
    git(repo, "config", "maintenance.autoDetach", "false")
    git(repo, "config", "gc.autoDetach", "false")
    git(repo, "config", "user.name", "test")
    git(repo, "config", "user.email", "test@example.org")
    git(repo, "remote", "add", "origin", "https://github.com/o/r.git")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "previous")
    (repo / "history.txt").write_text("current commit\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "current")
    return DirectorySeed.capture(repo, root / "snapshot")


@pytest.fixture
def supplement_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    controller_seed: DirectorySeed,
) -> SupplementEnv:
    profile_home = tmp_path / "user-home"
    profile_home.mkdir()
    monkeypatch.setenv("HOME", str(profile_home))
    repo = tmp_path / "repo"
    controller_seed.restore(repo)
    package = repo / ".agents/ops/issue_supplement"
    context = importlib.import_module("runtime.context")
    workspace = importlib.import_module("issue_supplement.workspace")
    monkeypatch.setattr(
        workspace,
        "current",
        lambda: context.RuntimeContext("dev", repo, repo, tmp_path / "runtime"),
    )
    monkeypatch.setattr(pipeline, "PACKAGE", package)
    monkeypatch.setattr(cli, "PACKAGE", package)
    for name, source in (
        ("agy", "fake_supplement_agy.py"),
        ("gh", "fake_supplement_gh.py"),
    ):
        executable = tmp_path / name
        executable.write_text(
            f"#!{sys.executable}\n"
            + Path(__file__).with_name(source).read_text().split("\n", 1)[1]
        )
        executable.chmod(0o755)
    (tmp_path / "fake_agy_tools.py").write_text(
        Path(__file__).with_name("fake_agy_tools.py").read_text()
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SUPPLEMENT_FAKE_ROOT", str(tmp_path))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "github-output"))
    clock = Clock()
    monkeypatch.setattr(
        pipeline,
        "stable_issue",
        functools.partial(pipeline.stable_issue, clock=clock.now, sleep=clock.sleep),
    )
    env = SupplementEnv(
        tmp_path,
        repo,
        original,
        original.replace(
            "## 目的・背景",
            "## 目的・背景\n\n<details>\n<summary>Geminiによる補足・背景情報</summary>\n\n背景の根拠は [guide](https://example.invalid/background) にある。7秒の例。\n\n</details>\n",
            1,
        ),
        tmp_path / "agy",
    )
    env.save(
        {
            "enabled_since": "2026-10-30T00:00:00Z",
            "comments": [],
            "edits": [],
            "issue": {
                "id": 10,
                "number": 1,
                "repository_url": "https://api.github.com/repos/o/r",
                "title": "[補足追加] 本文を確認する",
                "body": original,
                "labels": [{"name": "issue:parent"}, {"name": "enhancement"}],
                "created_at": "2026-10-31T00:00:00Z",
                "user": {"login": "o"},
                "state": "open",
            },
        }
    )
    env.turns(env.writer(), PASS)
    return env


def labels(env: SupplementEnv) -> set[str]:
    return {item["name"] for item in env.state()["issue"]["labels"]}


@pytest.mark.parametrize(
    ("target", "turn", "exit_code", "reason"),
    [
        ("invariants", 0, 0, "controller_checkout_changed"),
        ("prompt", 0, 0, "controller_checkout_changed"),
        ("schema", 0, 0, "controller_checkout_changed"),
        ("new", 0, 0, "controller_checkout_changed"),
        ("ignored", 0, 0, "controller_checkout_changed"),
        ("head", 0, 0, "controller_checkout_changed"),
        ("staged", 0, 0, "controller_checkout_changed"),
        ("invariants", 1, 0, "controller_checkout_changed"),
        ("invariants", 0, 3, "controller_checkout_changed"),
        ("rendered_prompt", 0, 0, "model_input_changed"),
        ("rendered_schema", 0, 0, "model_input_changed"),
    ],
)
def test_model_tampering_fails_before_any_body_write(
    supplement_env: SupplementEnv,
    target: str,
    turn: int,
    exit_code: int,
    reason: str,
) -> None:
    env = supplement_env
    (env.root / "attacks.json").write_text(
        json.dumps([{"target": target, "turn": turn, "exit": exit_code}])
    )
    assert env.run("supplement") == 1
    bundle = env.bundle()
    assert bundle["status"] == "failed" and bundle["body"] is None
    assert reason in {item["rule"] for item in bundle["report"]["reasons"]}
    assert len(env.calls("agy")) == turn + 1
    assert env.run("fail") == 0
    assert "supplement:failed" in labels(env)
    assert env.state()["issue"]["body"] == env.original
    assert not any(call["method"] == "PATCH" for call in env.calls("gh"))
    assert all(not Path(call["cwd"]).exists() for call in env.calls("workspace"))
    assert git(env.repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    exported = (env.root / "summary.md").read_text() + (
        env.root / "handoff-1.json"
    ).read_text()
    assert str(env.root) not in exported and "private-conversation" not in exported


@pytest.mark.parametrize("relative_paths", [False, True])
def test_workspace_changes_are_discarded_between_turns_and_do_not_affect_results(
    supplement_env: SupplementEnv,
    monkeypatch: pytest.MonkeyPatch,
    relative_paths: bool,
) -> None:
    env = supplement_env
    if relative_paths:
        use_repository(monkeypatch, env.root)
        env.root = Path(".")
    (env.root / "attacks.json").write_text(
        json.dumps([{"target": "workspace", "turn": 0}])
    )
    head = git(env.repo, "rev-parse", "HEAD")
    assert env.run("supplement") == env.run("apply") == 0
    assert env.state()["issue"]["body"] == env.supplemented
    workspaces = env.calls("workspace")
    assert len(workspaces) == 2
    assert len({call["cwd"] for call in workspaces}) == 2
    for call in workspaces:
        cwd = Path(call["cwd"])
        assert cwd != env.repo and cwd != Path.cwd()
        assert not cwd.exists()
        assert call["head"] == head
        assert len(call["history"]) == 2
        assert call["shown"] == "current commit"
        assert call["remote"] == "https://github.com/o/r.git"
        assert not call["dirty"] and not call["previous_turn_file"]
        assert Path(call["log"]).is_absolute()
        assert all(
            not Path(call[key]).is_relative_to(cwd)
            for key in ("schema", "prompt", "log")
        )
    assert not git(env.repo, "status", "--porcelain")
    assert git(env.repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_uncommitted_prompt_is_rejected_before_calling_the_model(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    (env.repo / ".agents/ops/issue_supplement/prompts/writer.md").write_text(
        "changed\n"
    )
    assert env.run("supplement") == 1
    assert "dirty_controller_checkout" in {
        item["rule"] for item in env.bundle()["report"]["reasons"]
    }
    assert not env.calls("agy") and not env.mutations()


def test_stale_initialized_submodule_does_not_block_supplement_but_staged_gitlink_fails(
    supplement_env: SupplementEnv,
    tmp_path: Path,
) -> None:
    env = supplement_env
    sub_src = tmp_path / "submodule-src"
    sub_src.mkdir()
    git(sub_src, "init", "-q", "-b", "main")
    git(sub_src, "config", "user.name", "test")
    git(sub_src, "config", "user.email", "test@example.org")
    (sub_src / "asset.txt").write_text("v1\n")
    git(sub_src, "add", ".")
    git(sub_src, "commit", "-q", "-m", "v1")
    v1 = git(sub_src, "rev-parse", "HEAD")
    (sub_src / "asset.txt").write_text("v2\n")
    git(sub_src, "add", ".")
    git(sub_src, "commit", "-q", "-m", "v2")

    git(
        env.repo,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        str(sub_src),
        "third_party/sub",
    )
    git(env.repo, "commit", "-q", "-m", "add submodule at v2")

    # Simulate a self-hosted runner whose workspace retained an initialized
    # submodule at an older commit and untracked files under submodules: false.
    git(env.repo / "third_party/sub", "checkout", "-q", v1)
    (env.repo / "third_party/sub/untracked.txt").write_text("leftover\n")

    assert env.run("supplement") == 0
    assert env.bundle()["status"] == "ready"
    assert env.run("apply") == 0
    assert labels(env) == {"issue:parent", "enhancement", "supplement:done"}
    assert git(env.repo, "worktree", "list", "--porcelain").count("worktree ") == 1

    # Staging a gitlink change in the superproject index must still be rejected.
    state = env.state()
    state["issue"]["body"] = env.original
    state["issue"]["labels"] = [{"name": "issue:parent"}, {"name": "enhancement"}]
    env.save(state)
    (env.root / "agy-calls.jsonl").unlink()
    git(env.repo, "add", "third_party/sub")
    assert env.run("supplement", attempt=2) == 1
    assert "dirty_controller_checkout" in {
        item["rule"] for item in env.bundle(2)["report"]["reasons"]
    }
    assert env.calls("agy") == []


@pytest.mark.parametrize(
    "checklist",
    [
        pytest.param("未分割（子issue未作成）", id="canonical"),
        pytest.param(WITH_DESCRIPTION, id="issue-1796"),
        pytest.param(WITH_CANDIDATES, id="issue-1797"),
    ],
)
def test_success_applies_only_verified_body_and_publishes_allowlisted_data(
    supplement_env: SupplementEnv,
    checklist: str,
) -> None:
    env = supplement_env
    env.set_checklist(checklist)
    assert env.run("supplement") == 0
    assert env.state()["issue"]["body"] == env.original and env.mutations() == []
    assert env.run("apply") == 0
    assert env.state()["issue"]["body"] == env.supplemented
    assert labels(env) == {"issue:parent", "enhancement", "supplement:done"}
    assert len(env.calls("agy")) == 2
    assert all("--resume" not in call for call in env.calls("agy"))
    summary = (env.root / "summary.md").read_text()
    exported = (env.root / "handoff-1.json").read_text()
    for private in (
        "private-conversation",
        "private-log",
        "/home/private-person",
        "notes",
        "conversation_id",
        str(env.root),
    ):
        assert private not in summary + exported
    assert '"total_tokens": 120' in exported
    assert (env.root / "private-1/input.json").is_file()
    assert (env.root / "private-1").stat().st_mode & 0o777 == 0o700
    assert env.mutations()[0]["payload"] == {"body": env.supplemented}
    calls = env.calls("gh")
    patch = next(i for i, call in enumerate(calls) if call["method"] == "PATCH")
    assert "/comments?" in calls[patch - 1]["endpoint"]
    assert len(env.state()["edits"]) == 2  # creation version plus our first edit
    assert not any("actions/variables" in call["endpoint"] for call in env.calls("gh"))


@pytest.mark.parametrize(
    "checklist",
    [
        pytest.param("- [ ] #<番号> 未作成", id="invalid-row"),
        pytest.param(WITH_DESCRIPTION + "\n\n- [ ] #11 タスク", id="mixed"),
    ],
)
def test_invalid_child_checklist_reports_fix_without_agent_or_body_write(
    supplement_env: SupplementEnv, checklist: str
) -> None:
    env = supplement_env
    env.set_checklist(checklist)
    assert env.run("supplement") == 1
    bundle = env.bundle()
    assert bundle["status"] == "failed" and bundle["body"] is None
    assert bundle["report"]["turns"] == []
    reasons = bundle["report"]["reasons"]
    assert len(reasons) == 1 and reasons[0]["rule"] == "invalid_source"
    diagnostic = reasons[0]["detail"]
    assert checklist.splitlines()[-1] in diagnostic
    assert issue_format.NO_CHILDREN in diagnostic
    assert "- [ ] #123 タスク名" in diagnostic
    assert "修正:" in diagnostic
    assert diagnostic in html.unescape((env.root / "summary.md").read_text())
    assert env.calls("agy") == [] and env.mutations() == []
    assert env.run("fail") == 0
    assert labels(env) == {"issue:parent", "enhancement", "supplement:failed"}
    assert env.state()["issue"]["body"] == env.original
    assert env.state()["edits"] == []
    assert not any(call["method"] == "PATCH" for call in env.mutations())


@pytest.mark.parametrize("ending", ["success", "error", "timeout"])
def test_hook_recovery_records_commands_and_keeps_failures_private(
    supplement_env: SupplementEnv,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    env = supplement_env
    profile = Path(os.environ["HOME"]) / ".gemini/antigravity-cli/settings.json"
    profile.parent.mkdir(parents=True)
    profile.write_text('{"agentMode":"plan"}')
    files = [env.repo / name for name in git(env.repo, "ls-files").splitlines()]
    before = {
        path: (path.stat().st_mode, hashlib.sha256(path.read_bytes()).digest())
        for path in [*files, profile]
    }
    writer = {
        "structured_output": env.writer(),
        "commands": ["python3 -c private-command-text", "cat private-input.txt"],
        "exit_code": 3 if ending == "error" else 0,
        "pause": ending == "timeout",
    }
    (env.root / "turns.json").write_text(
        json.dumps([writer, {"structured_output": PASS}])
    )
    if ending == "timeout":
        monkeypatch.setattr(cli, "generate", functools.partial(cli.generate, timeout=5))
    assert env.run("supplement") == (0 if ending == "success" else 1)
    public = (env.root / "handoff-1.json").read_text() + (
        env.root / "summary.md"
    ).read_text()
    for secret in ("private-command-text", "private-input.txt", str(env.root)):
        assert secret not in public
    commands = env.bundle()["report"]["turns"][0]["commands"]
    assert commands["attempted_count"] == 2
    assert commands["denied_count"] == commands["hook_denied_count"] == 1
    capture = json.loads(
        (env.root / "private-1/writer-1.log.commands.json").read_text()
    )
    assert [entry["command"] for entry in capture["commands"]] == writer["commands"]
    if ending == "success":
        assert env.run("apply") == 0
        assert env.state()["issue"]["body"] == env.supplemented
    else:
        failure = json.loads((env.root / "private-1/failure.json").read_text())
        assert failure["reason"] == ("timeout" if ending == "timeout" else "cli_error")
        assert any(
            action.get("command") == writer["commands"][0]
            for action in failure["denied_actions"]
        )
        assert env.state()["issue"]["body"] == env.original and not env.mutations()
    assert {
        path: (path.stat().st_mode, hashlib.sha256(path.read_bytes()).digest())
        for path in before
    } == before
    assert not (env.repo / ".agents/hooks.json").exists()
    assert git(env.repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_missing_hook_decision_keeps_failure_and_denials_private(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    (env.root / "turns.json").write_text(
        json.dumps(
            [
                {
                    "structured_output": env.writer(),
                    "commands": ["python3 -c private-denied-command"],
                    "unhooked_command": "ls -la private-path",
                }
            ]
        )
    )
    assert env.run("supplement") == 1
    failure = json.loads((env.root / "private-1/failure.json").read_text())
    assert failure["reason"] == "command_hook_mismatch"
    assert (
        failure["denied_actions"][0]["command"] == "python3 -c private-denied-command"
    )
    assert (env.root / "private-1/writer-1.log.commands.json").is_file()
    public = (env.root / "handoff-1.json").read_text() + (
        env.root / "summary.md"
    ).read_text()
    assert "private-path" not in public and "private-denied-command" not in public
    assert "agy_command_hook_mismatch" in public
    assert env.state()["issue"]["body"] == env.original and not env.mutations()


@pytest.mark.parametrize("fault", ["missing", "denied_execution", "step", "path"])
def test_unverified_read_never_applies_a_body_or_publishes_its_path(
    supplement_env: SupplementEnv,
    fault: str,
) -> None:
    env = supplement_env
    (env.root / "turns.json").write_text(
        json.dumps(
            [
                {
                    "structured_output": env.writer(),
                    "read_fault": fault,
                }
            ]
        )
    )
    assert env.run("supplement") == 1
    failure = json.loads((env.root / "private-1/failure.json").read_text())
    assert failure["reason"] == "command_hook_mismatch"
    capture = json.loads(
        (env.root / "private-1/writer-1.log.commands.json").read_text()
    )
    assert len(capture["reads"]) == 1
    assert capture["hook_verification_errors"]
    if fault != "missing":
        assert failure["denied_actions"][0]["action"] == "read_file"
        assert failure["denied_actions"][0]["path"] == "../private-read-input.txt"
    public = (env.root / "handoff-1.json").read_text() + (
        env.root / "summary.md"
    ).read_text()
    assert "private-read-input.txt" not in public and "private-other.txt" not in public
    assert "agy_command_hook_mismatch" in public
    assert env.run("apply") == 1
    assert env.state()["issue"]["body"] == env.original and not env.mutations()


def test_unsafe_user_settings_keep_original_body_and_finalize_failed(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    profile_home = Path(os.environ["HOME"])
    assert profile_home == env.root / "user-home"
    settings = profile_home / ".gemini/antigravity-cli/settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"agentMode": "auto"}))
    assert env.run("supplement") == 1
    bundle = env.bundle()
    assert bundle["status"] == "failed" and bundle["body"] is None
    assert "agy_unsafe_user_settings" in {
        reason["rule"] for reason in bundle["report"]["reasons"]
    }
    assert not env.calls("agy") and not env.mutations()
    assert env.run("fail") == 0
    assert "supplement:failed" in labels(env)
    assert env.state()["issue"]["body"] == env.original
    assert not any(call["method"] == "PATCH" for call in env.calls("gh"))
    assert "agy_unsafe_user_settings" in (env.root / "summary.md").read_text()


@pytest.mark.parametrize("failure", ["invariant", "verifier"])
def test_a_single_repair_receives_the_actual_failure_and_can_succeed(
    supplement_env: SupplementEnv, failure: str
) -> None:
    env = supplement_env
    if failure == "invariant":
        env.turns(env.writer(after="原文に存在しないanchor"), env.writer(), PASS)
        expected = 3
    else:
        rejected = {
            "verdict": "fail",
            "differences": [
                {
                    "kind": "addition",
                    "original": "",
                    "supplemented": "学習も対象。",
                    "explanation": "学習が追加された。",
                }
            ],
        }
        env.turns(
            env.writer("学習も対象。"),
            rejected,
            env.writer(),
            PASS,
        )
        expected = 4
    assert env.run("supplement") == 0
    assert len(env.calls("agy")) == expected
    last_writer = (env.root / "private-1/writer-2.md").read_text()
    assert "previous_supplements" in last_writer and "violations" in last_writer
    assert (
        "supplement_anchor_must_be_unique_in_original"
        if failure == "invariant"
        else "学習が追加された。"
    ) in last_writer
    assert env.run("apply") == 0 and "supplement:done" in labels(env)


@pytest.mark.parametrize(
    "failure", ["invariant", "verifier", "contradictory_verdict", "empty_rejection"]
)
def test_exhausted_repairs_keep_original_body_and_record_failure(
    supplement_env: SupplementEnv, failure: str
) -> None:
    env = supplement_env
    if failure == "invariant":
        env.turns(
            env.writer(after="存在しないanchor 3"),
            env.writer(after="存在しないanchor 4"),
        )
        expected = 2
    else:
        difference = {
            "kind": "change",
            "original": "先行依存なし。",
            "supplemented": "先行依存なし。",
            "explanation": "private-log conversation_id=private-conversation",
        }
        rejected = {
            "verdict": "pass" if failure == "contradictory_verdict" else "fail",
            "differences": [] if failure == "empty_rejection" else [difference],
        }
        env.turns(env.writer(), rejected, env.writer(), rejected)
        expected = 4
    assert env.run("supplement") == 1
    assert env.bundle()["status"] == "failed" and env.bundle()["body"] is None
    assert env.run("fail") == 0
    assert env.state()["issue"][
        "body"
    ] == env.original and "supplement:failed" in labels(env)
    assert all("body" not in call["payload"] for call in env.mutations())
    assert len(env.calls("agy")) == expected
    assert "repair_exhausted" in (env.root / "summary.md").read_text()
    assert "private-conversation" not in (env.root / "handoff-1.json").read_text()


@pytest.mark.parametrize(
    "bad_turn",
    [
        {"status": "SUCCESS"},
        {"structured_output": {"body": "legacy supplement", "notes": ""}},
        {"structured_output": {"supplements": [], "notes": "", "body": "extra"}},
    ],
)
def test_missing_structured_output_or_bad_schema_never_reaches_verifier(
    supplement_env: SupplementEnv, bad_turn: dict[str, Any]
) -> None:
    env = supplement_env
    (env.root / "turns.json").write_text(json.dumps([bad_turn]))
    assert env.run("supplement") == 1
    assert len(env.calls("agy")) == 1
    assert env.run("fail") == 0 and "supplement:failed" in labels(env)
    assert env.state()["issue"]["body"] == env.original


@pytest.mark.parametrize(
    "unsafe",
    [
        "ghs_" + "a" * 36,
        "ya29." + "a" * 60,
        "/home/private-person/token.json",
        "conversation_id=private-conversation",
    ],
)
def test_unsafe_candidate_is_never_exported_even_on_failure(
    supplement_env: SupplementEnv, unsafe: str
) -> None:
    env = supplement_env
    env.turns(env.writer("補足 " + unsafe))
    assert env.run("supplement") == 1
    exported = (env.root / "handoff-1.json").read_text()
    assert unsafe not in exported and env.bundle()["source"] is None
    assert unsafe not in (env.root / "summary.md").read_text()
    assert env.run("fail") == 0 and "supplement:failed" in labels(env)
    assert env.state()["issue"]["body"] == env.original


def comment(body: str, *, login: str = "o", cid: int = 99) -> dict[str, Any]:
    return {"id": cid, "user": {"login": login}, "body": body}


def evidence_issue(state: dict[str, Any]) -> dict[str, Any]:
    return {
        **state["issue"],
        "id": 99,
        "number": 9,
        "labels": [{"name": "parent-evidence"}],
        "body": '<!-- parent-evidence:v1 {"parent": 1, "repo": "o/r"} -->',
    }


def legacy_marker(event: dict[str, Any]) -> str:
    return (
        "<!-- parent-session:v1 "
        + json.dumps(event, ensure_ascii=True, sort_keys=True)
        + " -->"
    )


def agreement(text: str = "合意した内容", **changes: Any) -> str:
    value = {
        key: text
        for key in ("purpose", "scope", "behavior", "acceptance", "human_confirmation")
    }
    return str(
        legacy_marker(
            {
                "parent": 1,
                "event": "agreed",
                "revision": 1,
                "agreement": value,
                "agreement_sha256": policy.digest(value),
                **changes,
            }
        )
    )


def execution_basis(**changes: Any) -> str:
    inputs = {
        "schema_version": 1,
        "repo": "o/r",
        "parent_issue": 1,
        "issue": {},
        "comments": [],
        "context": {},
    }
    basis = {
        "schema_version": 1,
        "kind": "autonomous_decision",
        "purpose": "目的",
        "scope": "範囲",
        "behavior": "動作",
        "acceptance": "検証",
        "rationale": "着手可能",
        "sources": ["https://github.com/o/r/issues/1"],
        "input_sha256": policy.digest(inputs),
        "policy_version": "autonomous-start/v1",
    }
    return str(
        legacy_marker(
            {
                "parent": 1,
                "event": "execution_basis",
                "basis": basis,
                "basis_sha256": policy.digest(basis),
                "generation": 1,
                "revision": 1,
                "inputs": inputs,
                "ignored_comments": [],
                **changes,
            }
        )
    )


def judgement(disposition: str = "startable") -> str:
    return str(
        judgements.comment_body(
            "o/r",
            1,
            {
                "disposition": disposition,
                "rationale": "根拠",
                "facts": ["確認済み"],
                "missing_information": [],
                "resume_condition": "確認済み",
                "next_action": "着手する",
                "sources": ["https://github.com/o/r/issues/1"],
                "target_parent": 1,
            },
        )
    )


@pytest.mark.parametrize("record", [agreement(), execution_basis(), judgement()])
@pytest.mark.parametrize("medium", ["legacy_parent_comment", "evidence_issue"])
def test_existing_execution_records_skip_without_agent_calls_or_body_writes(
    supplement_env: SupplementEnv, record: str, medium: str
) -> None:
    env = supplement_env
    state = env.state()
    if medium == "legacy_parent_comment":
        state["comments"] = [comment(record)]
    else:
        state["evidence_issues"] = [evidence_issue(state)]
        state["evidence_comments"] = [comment(record)]
    env.save(state)
    assert env.run("supplement") == 0 and env.bundle()["status"] == "skipped"
    assert env.calls("agy") == []
    assert env.run("apply") == 0
    assert (
        "supplement:skipped" in labels(env)
        and env.state()["issue"]["body"] == env.original
    )


@pytest.mark.parametrize(
    "record",
    [
        comment("引用\n" + agreement()),
        comment(agreement(), login="someone-else"),
        comment(judgement("human_hold")),
    ],
)
def test_marker_quotes_other_publishers_and_hold_are_not_execution_evidence(
    supplement_env: SupplementEnv, record: dict[str, Any]
) -> None:
    env = supplement_env
    state = env.state()
    state["comments"] = [record]
    env.save(state)
    assert env.run("supplement") == 0 and env.bundle()["status"] == "ready"
    assert len(env.calls("agy")) == 2


@pytest.mark.parametrize(
    "corruption",
    [
        "conflict",
        "cross-medium",
        "unmarked",
        "publisher",
        "missing-marker",
        "duplicate-marker",
        "duplicate-binding",
    ],
)
def test_ambiguous_archived_history_never_starts_or_skips(
    supplement_env: SupplementEnv,
    corruption: str,
) -> None:
    env = supplement_env
    state = env.state()
    evidence = evidence_issue(state)
    state["evidence_issues"] = [evidence]
    if corruption == "conflict":
        state["comments"] = [
            comment(agreement()),
            comment(agreement("別の合意"), cid=100),
        ]
    elif corruption == "cross-medium":
        state["comments"] = [comment(agreement())]
        state["evidence_comments"] = [comment(agreement(), cid=100)]
    elif corruption == "unmarked":
        state["evidence_comments"] = [comment("本文だけ残っている")]
    elif corruption == "publisher":
        state["evidence_comments"] = [comment(agreement(), login="someone-else")]
    elif corruption == "missing-marker":
        evidence["body"] = ""
    elif corruption == "duplicate-marker":
        evidence["body"] += "\n" + evidence["body"]
    else:
        state["evidence_issues"].append({**evidence, "id": 100, "number": 10})
    env.save(state)
    assert env.run("prepare") == 1
    assert not env.calls("agy") and not env.mutations()
    assert env.run("fail") == 0
    assert labels(env) == {"issue:parent", "enhancement", "supplement:failed"}
    assert env.state()["issue"]["body"] == env.original
    assert "invalid_execution_record" in (env.root / "summary.md").read_text()


def saved_notice(text: str, **overrides: Any) -> tuple[str, str]:
    spec = {
        "schema_version": 1,
        "kind": "question",
        "key": "check",
        "summary": "確認 <要求>",
        "details": {"question": "どちら？", "resume_condition": "回答後"},
        "evidence": ["https://github.com/o/r/issues/1#issuecomment-1"],
        "resolves": [],
        **overrides,
    }
    common = {
        "parent": 1,
        "key": spec["key"],
        "notification_sha256": policy.digest(spec),
    }
    saved = legacy_marker(
        {**common, "event": "notification_record", "notification": spec}
    )
    url = "https://github.com/o/r/issues/9#issuecomment-2"
    shown = text + f"\n\n[判断・通知の保存記録]({url})"
    notice = legacy_marker(
        {
            **common,
            "event": "notification",
            "record_url": url,
            "body_sha256": policy.digest(shown),
        }
    )
    return saved + "\n\n" + text, notice + "\n\n" + shown


QUESTION = (
    "確認 &lt;要求&gt;\n\n判断してほしいこと: どちら？\n\n再開条件: 回答後"
    "\n\n証拠:\n- https://github.com/o/r/issues/1#issuecomment-1"
)


def test_archived_notice_checks_both_media_and_global_comment_order(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    saved, display = saved_notice(QUESTION)
    state["evidence_issues"] = [evidence_issue(state)]
    state["evidence_comments"] = [comment(saved, cid=2)]
    state["comments"] = [comment(agreement(), cid=1), comment(display, cid=3)]
    env.save(state)
    client = github.GitHub("o/r", enabled_since=state["enabled_since"])
    try:
        rows = client.execution_comments(1, "o")
    finally:
        client.close()
    assert github.has_execution_record(rows, "o", "o/r", 1)
    # Recompute the visible digest too. Only the saved notification proves the text.
    _, changed = saved_notice(QUESTION + "改変")
    state["comments"][1]["body"] = changed
    env.save(state)
    assert env.run("prepare") == 1 and not env.mutations()
    assert env.run("fail") == 0 and "supplement:failed" in labels(env)
    assert env.state()["issue"]["body"] == env.original


def test_archived_notice_requires_earlier_verified_sources_and_questions() -> None:
    saved, display = saved_notice(QUESTION)
    first = comment(
        legacy_marker({"event": "assigned", "generation": 1, "parent": 1}), cid=1
    )
    question = comment(saved, cid=2)
    board = "board:" + "a" * 32
    completion = (
        "完了\n\n達成内容: 検証\n\n未達・残件: なし\n\n成果物: https://example.org"
        f"\n\n回答済みの掲示板の質問\n- `{board}`\n\n証拠:\n- https://github.com/o/r/issues/1#issuecomment-1"
    )
    spec = {
        "kind": "completion",
        "key": "completion",
        "summary": "完了",
        "details": {
            "achievements": ["検証"],
            "remaining": [],
            "artifacts": ["https://example.org"],
        },
        "resolves": ["check", board],
    }
    done = comment(saved_notice(completion, **spec)[0], cid=3)
    ref = legacy_marker(
        {
            "parent": 1,
            "event": "completion",
            "completion_ref": "https://github.com/o/r/issues/1#issuecomment-3",
        }
    )
    assert not github.has_execution_record(
        [done, first, question, comment(ref)], "o", "o/r", 1
    )
    for damaged in (
        [question],  # Missing prior evidence.
        [first, done],  # Unknown question.
        [first, comment(display, cid=3)],  # Dangling display reference.
        [first, comment(saved + "改変", cid=2)],
        [first, comment(saved_notice(QUESTION, details={})[0], cid=2)],
        [first, comment(saved_notice(QUESTION, resolves=[board])[0], cid=2)],
        [first, question, comment(ref.replace("-3", "-2"))],
        [
            first,
            comment(
                saved_notice(
                    QUESTION.replace("-1", "-4"),
                    evidence=["https://github.com/o/r/issues/1#issuecomment-4"],
                )[0],
                cid=2,
            ),
            comment(agreement(), cid=4),
        ],
        [comment(agreement(), cid=1, login="someone-else"), question],
    ):
        with pytest.raises(github.HistoryValidationError):
            github.has_execution_record(damaged, "o", "o/r", 1)


def test_archived_improvement_requires_a_canonical_text_and_append_chain() -> None:
    fields = (
        "behavior",
        "evidence",
        "expected_effect",
        "judgment",
        "observation",
        "out_of_scope",
        "purpose",
        "scope",
        "stop_conditions",
        "unknowns",
    )
    spec = {
        **dict.fromkeys(fields, "記録"),
        "schema_version": 1,
        "acceptance": ["確認"],
        "unmet_acceptance": [],
    }
    candidate = {
        "schema_version": 1,
        "parent": 1,
        "key": "item",
        "revision": 1,
        "previous": None,
        "event": "candidate",
        "data": {"source_issue": 1, "legacy": False, "spec": spec},
    }
    proposed = {
        **candidate,
        "event": "proposed",
        "previous": policy.digest(candidate),
        "data": {"issue": 7, "generation": 1, "created_at": "2026-10-01T00:00:00Z"},
    }

    def record(event: dict[str, Any], text: str, cid: int) -> dict[str, Any]:
        payload = json.dumps(
            {**event, "id": policy.digest(event)}, sort_keys=True, ensure_ascii=True
        )
        return comment(
            f"<!-- parent-improvement:v1 {payload} -->\n\n改善候補 I-1-item / 版 1\n\n{text}",
            cid=cid,
        )

    text = "\n\n".join(
        [
            "発見元: #1",
            *(f"{key}: 記録" for key in fields),
            "受入条件:\n- 確認",
            "残る必須条件: なし。",
            "人間の実行判断: 未判断。この記録は実行承認ではありません。",
        ]
    )
    first = record(candidate, text, 1)
    second = record(proposed, "proposed: #7", 2)
    assert not github.has_execution_record(
        [second, first, {**first, "id": 3}], "o", "o/r", 1
    )
    for damaged in (
        [second],
        [first, record({**proposed, "previous": None}, "proposed: #7", 2)],
        [first, record(proposed, "proposed: #8", 2)],
        [record({**candidate, "data": {}}, text, 1)],
    ):
        with pytest.raises(github.HistoryValidationError):
            github.has_execution_record(damaged, "o", "o/r", 1)


def test_archived_retries_and_distinct_revisions_remain_valid() -> None:
    rows = [
        comment(agreement()),
        comment(agreement(), cid=100),
        comment(agreement("別の合意", revision=2), cid=101),
    ]
    assert github.has_execution_record(rows, "o", "o/r", 1)


def test_archived_classifications_and_revocations_are_not_execution_authority() -> None:
    classification = {
        "parent": 1,
        "event": "agreement_comments",
        "agreement_sha256": "a" * 64,
        "revision": 1,
        "classification_revision": 2,
        "comment_inputs": [],
        "ignored_comments": [{"id": 5, "sha256": "b" * 64, "reason": "対象外"}],
    }
    revoked = {
        "parent": 1,
        "event": "basis_revoked",
        "generation": 1,
        "revision": 3,
        "reason": "再確認",
    }
    assert not github.has_execution_record(
        [
            comment(legacy_marker(classification)),
            comment(legacy_marker(revoked), cid=100),
        ],
        "o",
        "o/r",
        1,
    )
    for damaged in (
        {**classification, "classification_revision": 0},
        {**classification, "agreement_sha256": "bad"},
        {**classification, "ignored_comments": [{"id": 5}]},
        {**revoked, "generation": False},
        {**revoked, "reason": " "},
    ):
        with pytest.raises(github.HistoryValidationError):
            github.has_execution_record(
                [comment(legacy_marker(damaged))], "o", "o/r", 1
            )


def test_archived_note_is_not_authority_but_its_integrity_still_matters() -> None:
    text = "対応の記録"
    note = (
        legacy_marker(
            {
                "parent": 1,
                "event": "note",
                "generation": 2,
                "body_sha256": policy.digest(text),
            }
        )
        + "\n\n"
        + text
    )
    assert not github.has_execution_record([comment(note)], "o", "o/r", 1)
    with pytest.raises(github.HistoryValidationError):
        github.has_execution_record(
            [comment(agreement()), comment(note + "追記", cid=100)], "o", "o/r", 1
        )


@pytest.mark.parametrize(
    "record",
    [
        judgement() + "\n後から加えた指示",
        legacy_marker({"parent": 1, "event": "agreed"}),
        agreement(event="proposal_agreed", agreement_sha256="0" * 64),
        legacy_marker(
            {"parent": 1, "event": "agreement_comments", "comment_inputs": []}
        ),
        legacy_marker({"parent": 1, "event": "execution_basis"}),
        legacy_marker({"parent": 1, "event": "basis_revoked"}),
        legacy_marker({"parent": 1, "event": "notification"}),
        legacy_marker({"parent": 1, "event": "notification_record"}),
        legacy_marker(
            {"parent": 1, "event": "completion", "completion_ref": "missing"}
        ),
        execution_basis(basis_sha256="1" * 64),
        execution_basis().replace('"context": {}', '"context": {"edited": true}'),
        legacy_marker({"parent": 1, "event": "note", "generation": 1}),
    ],
    ids=[
        "judgement",
        "agreement",
        "agreement-digest",
        "classification",
        "basis",
        "revocation",
        "notification",
        "notification-record",
        "missing-completion",
        "basis-digest",
        "inputs",
        "note",
    ],
)
def test_corrupt_owned_record_fails_without_skipping_or_editing(
    supplement_env: SupplementEnv,
    record: str,
) -> None:
    env = supplement_env
    state = env.state()
    state["comments"] = [comment(record)]
    env.save(state)
    assert env.run("prepare") == 1
    assert env.run("supplement") == 1 and env.calls("agy") == []
    assert env.mutations() == [] and env.state()["issue"]["body"] == env.original
    assert env.run("fail") == 0 and "supplement:failed" in labels(env)
    assert "invalid_execution_record" in (env.root / "summary.md").read_text()


@pytest.mark.parametrize(
    "change",
    [
        "label",
        "standalone",
        "created_before_activation",
        "disabled",
        "done",
        "failed",
        "skipped",
    ],
)
def test_non_targets_and_already_final_automatic_runs_do_nothing(
    supplement_env: SupplementEnv, change: str
) -> None:
    env = supplement_env
    state = env.state()
    if change == "label":
        state["issue"]["labels"] = [{"name": "issue:child"}]
    elif change == "standalone":
        state["issue"]["labels"] = [{"name": issue_format.STANDALONE_LABEL}]
    elif change == "created_before_activation":
        state["issue"]["created_at"] = "2026-10-29T00:00:00Z"
    elif change == "disabled":
        state["variable_status"] = 404
    else:
        state["issue"]["labels"].append({"name": "supplement:" + change})
    env.save(state)
    assert env.run("supplement") == 0 and env.bundle()["status"] == "not_target"
    assert env.run("apply") == 0
    assert not env.calls("agy") and not env.mutations()


def test_manual_retry_of_failed_issue_replaces_only_the_final_label(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["issue"]["labels"].append({"name": "supplement:failed"})
    env.save(state)
    assert env.run("prepare", manual=True) == 0
    assert "supplement:failed" not in labels(env)
    with pytest.raises(ValueError, match="pending"):
        env.require_final()
    assert env.run("supplement") == 0
    assert env.run("apply") == 0
    assert labels(env) == {"issue:parent", "enhancement", "supplement:done"}


@pytest.mark.parametrize(
    "timing", ["before_prepare", "during_label_removal", "before_patch"]
)
def test_manual_retry_closes_gate_before_records_and_checks_again_before_patch(
    supplement_env: SupplementEnv, timing: str
) -> None:
    env = supplement_env
    state = env.state()
    state["issue"]["labels"].append({"name": "supplement:failed"})
    if timing == "before_prepare":
        state["comments"] = [comment(agreement())]
    elif timing == "during_label_removal":
        state["comments_after_delete"] = [comment(agreement())]
    env.save(state)
    assert env.run("prepare", manual=True) == 0
    calls = env.calls("gh")
    deletion = next(i for i, call in enumerate(calls) if call["method"] == "DELETE")
    first_records = next(
        i for i, call in enumerate(calls) if "/comments?" in call["endpoint"]
    )
    assert deletion < first_records
    if timing == "before_patch":
        assert env.run("supplement") == 0
        state = env.state()
        state["comments_mutation"] = {
            "read": state["comments_reads"] + 2,
            "comments": [comment(agreement())],
        }
        env.save(state)
        assert env.run("apply") == 0
    else:
        assert not env.calls("agy")
    assert labels(env) == {"issue:parent", "enhancement", "supplement:skipped"}
    assert env.state()["issue"]["body"] == env.original
    assert not any(call["method"] == "PATCH" for call in env.mutations())


def test_readonly_generation_cannot_bypass_manual_prepare(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["issue"]["labels"].append({"name": "supplement:failed"})
    env.save(state)
    assert env.run("supplement") == 0 and env.bundle()["status"] == "not_target"
    assert not env.calls("agy") and not env.mutations()


def test_manual_prepare_stops_if_human_skip_appears_during_failed_removal(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["issue"]["labels"].append({"name": "supplement:failed"})
    state["label_delete_race"] = ["supplement:skipped", "needs-human"]
    env.save(state)
    assert env.run("prepare", manual=True) == 1
    assert labels(env) == {
        "issue:parent",
        "enhancement",
        "supplement:skipped",
        "needs-human",
    }
    assert not env.calls("agy") and env.state()["issue"]["body"] == env.original
    assert "supplement_label_conflict" in (env.root / "summary.md").read_text()


def test_final_label_addition_preserves_unrelated_concurrent_labels(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["label_add_race"] = ["needs-human"]
    env.save(state)
    client = github.GitHub("o/r", enabled_since=state["enabled_since"])
    assert pipeline.final_label(client, 1, "supplement:done") == "done"
    assert labels(env) == {
        "issue:parent",
        "enhancement",
        "needs-human",
        "supplement:done",
    }
    assert env.mutations() == [
        {
            "method": "POST",
            "endpoint": "repos/o/r/issues/1/labels",
            "payload": {"labels": ["supplement:done"]},
        }
    ]


@pytest.mark.parametrize("timing", ["before_add", "during_add"])
def test_final_label_conflict_stops_without_removing_human_skip(
    supplement_env: SupplementEnv, timing: str
) -> None:
    env = supplement_env
    state = env.state()
    if timing == "before_add":
        state["mutation"] = {
            "read": 1,
            "add_labels": ["supplement:skipped", "needs-human"],
        }
    else:
        state["label_add_race"] = ["supplement:skipped", "needs-human"]
    env.save(state)
    client = github.GitHub("o/r", enabled_since=state["enabled_since"])
    with pytest.raises(ValueError, match="supplement_label_conflict"):
        pipeline.final_label(client, 1, "supplement:done")
    assert {"supplement:skipped", "needs-human"} <= labels(env)
    assert not any(call["method"] in {"PATCH", "DELETE"} for call in env.mutations())
    assert len(env.mutations()) == (0 if timing == "before_add" else 1)


def test_invalid_activation_is_never_treated_as_disabled(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["enabled_since"] = "invalid-activation-time"
    env.save(state)
    assert env.run("supplement") == 1 and env.bundle()["status"] == "failed"
    assert not env.calls("agy") and not env.mutations()


def test_agreement_added_during_generation_is_rechecked_before_apply(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    state = env.state()
    state["comments"] = [comment(agreement())]
    env.save(state)
    assert env.run("apply") == 0 and "supplement:skipped" in labels(env)
    assert env.state()["issue"]["body"] == env.original


def test_body_conflict_requests_one_static_retry_from_latest_input_then_exhausts(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    state = env.state()
    latest = env.original.replace("先行依存なし。", "先行する依存はない。")
    state["mutation"] = {"read": state["issue_reads"] + 1, "body": latest}
    env.save(state)
    assert env.run("apply") == 0
    assert "needs_retry=true" in (env.root / "github-output").read_text()
    assert not env.mutations()
    assert not any("body" in call["payload"] for call in env.mutations())
    assert labels(env) == {"issue:parent", "enhancement"}
    (env.root / "agy-calls.jsonl").unlink()
    env.turns(
        env.writer(),
        PASS,
    )
    assert env.run("supplement", attempt=2) == 0
    assert env.bundle(2)["source"]["body"] == latest
    state = env.state()
    state["mutation"] = {
        "read": state["issue_reads"] + 1,
        "body": state["issue"]["body"] + "\n人間がさらに編集した。",
    }
    env.save(state)
    assert env.run("apply", attempt=2) == 1
    assert env.run("fail", attempt=2) == 0
    assert "supplement:failed" in labels(env)
    assert not any("/dispatches" in call["endpoint"] for call in env.calls("gh"))
    assert "人間がさらに編集した。" in env.state()["issue"]["body"]
    assert "body_conflict_retry_exhausted" in (env.root / "summary.md").read_text()


def test_body_conflict_static_retry_can_finish_done_without_dispatch(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    state = env.state()
    latest = env.original.replace("先行依存なし。", "先行する依存はない。")
    state["issue"]["body"] = latest
    env.save(state)
    assert env.run("apply") == 0
    assert "needs_retry=true" in (env.root / "github-output").read_text()
    assert labels(env) == {"issue:parent", "enhancement"}
    (env.root / "agy-calls.jsonl").unlink()
    env.turns(
        env.writer(),
        PASS,
    )
    assert env.run("supplement", attempt=2) == 0
    assert env.bundle(2)["source"]["body"] == latest
    assert env.run("apply", attempt=2) == 0
    assert "supplement:done" in labels(env)
    assert not any("/dispatches" in call["endpoint"] for call in env.calls("gh"))
    assert (env.root / "github-output").read_text().endswith("needs_retry=false\n")


@pytest.mark.parametrize(
    "interference", ["before", "after", "same_author", "missing_history"]
)
def test_interference_between_read_and_patch_is_failure_without_rollback(
    supplement_env: SupplementEnv, interference: str
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    state = env.state()
    state["interference"] = interference
    env.save(state)
    assert env.run("apply") == 1
    missing_history = interference == "missing_history"
    assert env.run("fail") == int(missing_history)
    if missing_history:
        assert labels(env) == {"issue:parent", "enhancement"}
        assert env.state()["issue"]["body"] == env.supplemented
        assert "write_state_unconfirmed" in (env.root / "summary.md").read_text()
        with pytest.raises(ValueError, match="pending"):
            env.require_final()
    else:
        assert "supplement:failed" in labels(env)
    assert "interrupted_during_write" in (env.root / "summary.md").read_text()
    assert len([call for call in env.mutations() if "body" in call["payload"]]) == 1
    if interference == "after":
        assert env.state()["issue"]["body"] == "human's latest body"


def test_history_detects_aba_even_when_the_body_matches_and_pages_all_edits(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["edits"] = [
        {
            "id": f"prior-{i}",
            "editedAt": "2026-10-31T00:00:00Z",
            "deletedAt": None,
            "editor": {"__typename": "User", "login": "o"},
        }
        for i in range(101)
    ]
    env.save(state)
    assert env.run("supplement") == 0
    assert len(env.bundle()["source"]["history"]["edits"]) == 101
    state = env.state()
    state["edits"].append(
        {
            "id": "aba",
            "editedAt": "2026-10-31T00:00:01Z",
            "deletedAt": None,
            "editor": {"__typename": "User", "login": "o"},
        }
    )
    env.save(state)
    assert env.run("apply") == 0
    assert "needs_retry=true" in (env.root / "github-output").read_text()
    assert not any("body" in call["payload"] for call in env.mutations())


@pytest.mark.parametrize("failure", ["before_patch", "once", "always", "invalid"])
def test_failure_job_reconciles_history_after_apply_error(
    supplement_env: SupplementEnv, failure: str
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    env.fail_history(
        1 if failure == "before_patch" else 2,
        repeat=failure in {"always", "invalid"},
        invalid_response=failure == "invalid",
    )
    assert env.run("apply") == 1
    expected_body = env.original if failure == "before_patch" else env.supplemented
    assert env.state()["issue"]["body"] == expected_body
    assert labels(env) == {"issue:parent", "enhancement"}
    unconfirmed = failure in {"always", "invalid"}
    assert env.run("fail") == int(unconfirmed)
    assert env.state()["issue"]["body"] == expected_body
    report = (env.root / "summary.md").read_text()
    if unconfirmed:
        assert labels(env) == {"issue:parent", "enhancement"}
        assert "write_state_unconfirmed" in report
        with pytest.raises(ValueError, match="pending"):
            env.require_final()
    else:
        final = "failed" if failure == "before_patch" else "done"
        assert labels(env) == {"issue:parent", "enhancement", "supplement:" + final}
        assert env.require_final()["body"] == expected_body
        if failure == "once":
            assert "confirmed_after_apply_error" in report
    patches = [call for call in env.mutations() if call["method"] == "PATCH"]
    assert len(patches) == (0 if failure == "before_patch" else 1)
    assert not any(call["method"] == "DELETE" for call in env.mutations())


@pytest.mark.parametrize("state_after_apply", ["original", "written", "unavailable"])
def test_failure_job_can_finalize_when_the_generation_artifact_is_missing(
    supplement_env: SupplementEnv,
    state_after_apply: str,
) -> None:
    env = supplement_env
    if state_after_apply == "written":
        assert env.run("supplement") == 0
        env.fail_history(2)
        assert env.run("apply") == 1
        (env.root / "handoff-1.json").unlink()
    elif state_after_apply == "unavailable":
        env.fail_history(repeat=True)
    assert env.run("fail") == int(state_after_apply != "original")
    expected_body = env.supplemented if state_after_apply == "written" else env.original
    assert env.state()["issue"]["body"] == expected_body
    report = (env.root / "summary.md").read_text()
    if state_after_apply == "original":
        assert labels(env) == {"issue:parent", "enhancement", "supplement:failed"}
        assert env.require_final()["body"] == env.original
        assert "workflow_job_failed" in report
    else:
        assert labels(env) == {"issue:parent", "enhancement"}
        assert "write_state_unconfirmed" in report
        with pytest.raises(ValueError, match="pending"):
            env.require_final()


@pytest.mark.parametrize("written", [False, True])
def test_failure_job_rejects_a_corrupt_artifact_and_checks_write_state(
    supplement_env: SupplementEnv,
    written: bool,
) -> None:
    env = supplement_env
    if written:
        assert env.run("supplement") == 0
        env.fail_history(2)
        assert env.run("apply") == 1
    unsafe = "ghs_" + "a" * 36
    (env.root / "handoff-1.json").write_text(unsafe)
    assert env.run("fail") == int(written)
    report = (env.root / "summary.md").read_text()
    assert unsafe not in report
    if written:
        assert labels(env) == {"issue:parent", "enhancement"}
        assert env.state()["issue"]["body"] == env.supplemented
        assert "write_state_unconfirmed" in report
        with pytest.raises(ValueError, match="pending"):
            env.require_final()
    else:
        assert labels(env) == {"issue:parent", "enhancement", "supplement:failed"}
        assert "invalid_failure_artifact" in report
        assert env.state()["issue"]["body"] == env.original
        assert env.require_final()["body"] == env.original


def test_failure_job_preserves_foreign_only_edits(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    state = env.state()
    state["mutation"] = {
        "read": state["issue_reads"] + 1,
        "body": "human's latest body",
    }
    env.save(state)
    assert env.run("apply") == 0
    assert "needs_retry=true" in (env.root / "github-output").read_text()
    assert env.run("fail") == 0
    assert labels(env) == {"issue:parent", "enhancement", "supplement:failed"}
    assert env.state()["issue"]["body"] == "human's latest body"
    assert env.require_final()["body"] == "human's latest body"
    assert not any(call["method"] == "PATCH" for call in env.mutations())


@pytest.mark.parametrize("write_state", ["unwritten", "completed", "interrupted"])
def test_failure_job_with_invalid_execution_record_only_finalizes_without_our_write(
    supplement_env: SupplementEnv, write_state: str
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    if write_state == "interrupted":
        state = env.state()
        state["interference"] = "after"
        env.save(state)
    else:
        env.fail_history(1 if write_state == "unwritten" else 2)
    assert env.run("apply") == 1
    body = env.state()["issue"]["body"]
    expected_body = {
        "unwritten": env.original,
        "completed": env.supplemented,
        "interrupted": "human's latest body",
    }[write_state]
    assert body == expected_body
    state = env.state()
    state["comments"] = [comment(judgement() + "\n後から加えた指示")]
    env.save(state)
    written = write_state != "unwritten"
    assert env.run("fail") == int(written)
    assert env.state()["issue"]["body"] == expected_body
    report = (env.root / "summary.md").read_text()
    if written:
        assert labels(env) == {"issue:parent", "enhancement"}
        assert "write_state_unconfirmed" in report
        assert "confirmed_after_apply_error" not in report
        with pytest.raises(ValueError, match="pending"):
            env.require_final()
    else:
        assert labels(env) == {"issue:parent", "enhancement", "supplement:failed"}
        assert "invalid_execution_record" in report
        assert env.require_final()["body"] == env.original
    assert len([call for call in env.mutations() if call["method"] == "PATCH"]) == int(
        written
    )


def test_record_added_during_stability_wait_prevents_any_model_usage(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    state = env.state()
    state["mutation"] = {"read": 3, "comments": [comment(agreement())]}
    env.save(state)
    assert env.run("supplement") == 0 and env.bundle()["status"] == "skipped"
    assert not env.calls("agy") and not env.mutations()


@pytest.mark.parametrize("final", ["done", "skipped"])
def test_failure_job_preserves_a_concurrently_finalized_issue(
    supplement_env: SupplementEnv, final: str
) -> None:
    env = supplement_env
    state = env.state()
    state["issue"]["labels"].append({"name": "supplement:" + final})
    env.save(state)
    assert env.run("fail") == 0
    assert "supplement:failed" not in labels(env) and not env.mutations()


@pytest.mark.parametrize(
    "broken",
    [
        "author",
        "timestamp",
        "ambiguous",
        "old_edit_changed",
        "user_editor",
        "other_bot",
        "unknown_type",
        "missing_typename",
        "missing_login",
        "null_editor",
    ],
)
def test_first_edit_creation_record_is_identified_strictly(broken: str) -> None:
    before: dict[str, Any] = {
        "body": "original",
        "viewer": "github-actions[bot]",
        "author": "owner",
        "created_at": "2026-10-31T00:00:00Z",
        "includes_created_edit": False,
        "edits": {},
    }
    creation = {
        "id": "created",
        "editedAt": "2026-10-31T00:00:00Z",
        "editor": {"__typename": "User", "login": "owner"},
        "deletedAt": None,
    }
    edit = {
        "id": "ours",
        "editedAt": "2026-10-31T00:01:00Z",
        "editor": {"__typename": "Bot", "login": "github-actions"},
        "deletedAt": None,
    }
    after = {
        **before,
        "body": "candidate",
        "includes_created_edit": True,
        "edits": {"created": creation, "ours": edit},
    }
    assert github.uninterrupted(before, after, "candidate")
    if broken == "author":
        creation["editor"] = {"__typename": "User", "login": "someone-else"}
    elif broken == "timestamp":
        creation["editedAt"] = "2026-10-31T00:00:01Z"
    elif broken == "ambiguous":
        after["edits"]["another-created"] = {**creation, "id": "another-created"}
    elif broken == "old_edit_changed":
        before["includes_created_edit"] = True
        before["edits"] = {"created": {**creation, "deletedAt": "2026-10-31T00:00:02Z"}}
    elif broken == "user_editor":
        edit["editor"] = {"__typename": "User", "login": "github-actions"}
    elif broken == "other_bot":
        edit["editor"] = {"__typename": "Bot", "login": "another-bot"}
    elif broken == "unknown_type":
        edit["editor"] = {"__typename": "Organization", "login": "github-actions"}
    elif broken == "missing_typename":
        edit["editor"] = {"login": "github-actions"}
    elif broken == "missing_login":
        edit["editor"] = {"__typename": "Bot"}
    elif broken == "null_editor":
        edit["editor"] = None
    if broken in {"unknown_type", "missing_typename", "missing_login"}:
        with pytest.raises(ValueError):
            github.uninterrupted(before, after, "candidate")
        return
    assert not github.uninterrupted(before, after, "candidate")


@pytest.mark.parametrize(
    ("author", "expected_login"),
    [
        pytest.param({"__typename": "User", "login": "owner"}, "owner", id="user"),
        pytest.param(
            {"__typename": "Bot", "login": "some-app"}, "some-app[bot]", id="bot"
        ),
        pytest.param(
            {"__typename": "Organization", "login": "some-app"}, None, id="unknown"
        ),
    ],
)
def test_history_normalizes_author_for_first_edit(
    monkeypatch: pytest.MonkeyPatch,
    author: dict[str, str],
    expected_login: str | None,
) -> None:
    client = github.GitHub("o/r", enabled_since=None)
    connection: dict[str, Any] = {
        "nodes": [],
        "totalCount": 0,
        "pageInfo": {"hasNextPage": False, "endCursor": None},
    }
    issue = {
        "body": "original",
        "createdAt": "2026-10-31T00:00:00Z",
        "author": author,
        "includesCreatedEdit": False,
        "userContentEdits": connection,
    }
    response = {
        "data": {
            "viewer": {"login": "github-actions[bot]"},
            "repository": {"issue": issue},
        }
    }
    monkeypatch.setattr(client, "request", lambda *_: response)
    if expected_login is None:
        with pytest.raises(ValueError):
            client.history(1)
        return
    before = client.history(1)
    issue.update(body="candidate", includesCreatedEdit=True)
    connection.update(
        nodes=[
            {
                "id": "created",
                "editedAt": "2026-10-31T00:00:00Z",
                "deletedAt": None,
                "editor": author,
            },
            {
                "id": "ours",
                "editedAt": "2026-10-31T00:01:00Z",
                "deletedAt": None,
                "editor": {"__typename": "Bot", "login": "github-actions"},
            },
        ],
        totalCount=2,
    )
    after = client.history(1)
    assert github.uninterrupted(before, after, "candidate")
    assert before["author"] == after["author"] == expected_login


@pytest.mark.parametrize("tamper", ["body", "supplements", "legacy_schema"])
def test_apply_revalidates_the_artifact_instead_of_trusting_its_ready_status(
    supplement_env: SupplementEnv,
    tamper: str,
) -> None:
    env = supplement_env
    assert env.run("supplement") == 0
    value = env.bundle()
    if tamper == "body":
        value["body"] = env.supplemented.replace("#17 を", "#18 を")
    elif tamper == "supplements":
        value["supplements"][0]["content"] = "別の補足。"
    else:
        value["schema_version"] = 1
    (env.root / "handoff-1.json").write_text(json.dumps(value))
    assert env.run("apply") == 1 and env.mutations() == []
    assert env.state()["issue"]["body"] == env.original


def test_no_supplement_is_a_verified_noop_without_body_edit(
    supplement_env: SupplementEnv,
) -> None:
    env = supplement_env
    env.turns({"supplements": [], "notes": "背景の説明は十分。"}, PASS)
    assert env.run("supplement") == env.run("apply") == 0
    assert env.state()["issue"]["body"] == env.original
    assert labels(env) == {"issue:parent", "enhancement", "supplement:done"}
    assert env.bundle()["supplements"] == []
    assert not any(call["method"] == "PATCH" for call in env.mutations())


def test_workflow_guards_and_permission_boundary_are_structural() -> None:
    # BaseLoader preserves the YAML key 'on' as a string.
    workflow = yaml.load(
        (ROOT / ".github/workflows/issue-supplement.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    assert set(workflow["on"]) == {"issues", "workflow_dispatch"}
    assert workflow["on"]["issues"]["types"] == ["opened", "labeled"]
    assert (
        workflow["run-name"]
        == "issue-supplement #${{ github.event.issue.number || inputs.issue_number }}"
    )
    assert workflow["concurrency"]["cancel-in-progress"] == "false"
    jobs = workflow["jobs"]
    supplement = jobs["supplement"]
    guard = jobs["prepare"]["if"]
    assert "github.actor == github.repository_owner" in guard
    assert "vars.ISSUE_SUPPLEMENT_ENABLED_SINCE != ''" in guard
    assert "github.event.label.name == 'issue:parent'" in guard
    assert "github.ref == 'refs/heads/main'" in guard
    assert supplement["runs-on"] == ["self-hosted", "linux", "x64", "tennis-lab"]
    assert supplement["permissions"] == {
        "contents": "read",
        "issues": "read",
        "pull-requests": "read",
    }
    assert supplement["env"]["HOME"] == "/var/lib/tennis-lab-actions/home"
    assert supplement["env"]["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    assert (
        workflow["env"]["ISSUE_SUPPLEMENT_ENABLED_SINCE"]
        == "${{ vars.ISSUE_SUPPLEMENT_ENABLED_SINCE }}"
    )
    for name in ("prepare", "apply", "apply_retry", "failed"):
        assert jobs[name]["runs-on"] == "ubuntu-latest"
        assert jobs[name]["permissions"] == {"contents": "read", "issues": "write"}
        assert (
            "HOME" not in jobs[name]["env"]
            and "AGY_CLI_DISABLE_AUTO_UPDATE" not in jobs[name]["env"]
        )
        assert all(
            "run_headless" not in step.get("run", "")
            and "--agy" not in step.get("run", "")
            for step in jobs[name]["steps"]
        )
    for job in jobs.values():
        checkout = next(
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout["with"]["persist-credentials"] == "false"
        assert checkout["with"]["ref"] == "${{ github.sha }}"
    for name in ("supplement", "supplement_retry"):
        # Four turns: writer/verifier, then at most one repair and verification.
        # Plus the existing 10-minute stability deadline and 10 minutes setup/I/O.
        assert int(jobs[name]["timeout-minutes"]) == 4 * 600 // 60 + 10 + 10
        checkout = next(
            step
            for step in jobs[name]["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout["with"]["fetch-depth"] == "0"
    upload = next(
        step
        for step in supplement["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert upload["with"]["path"].endswith("/public/handoff.json")
    assert "*" not in upload["with"]["path"]
    assert inspect.signature(pipeline.generate).parameters["timeout"].default == 600
    agy = importlib.import_module("agy_headless")
    assert inspect.signature(agy.run_headless).parameters["timeout"].default == 600


def test_workflow_retries_once_inside_the_original_owner_authorized_run() -> None:
    workflow = yaml.load(
        (ROOT / ".github/workflows/issue-supplement.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    jobs = workflow["jobs"]
    assert set(jobs) == {
        "prepare",
        "supplement",
        "apply",
        "supplement_retry",
        "apply_retry",
        "failed",
    }
    assert jobs["supplement"]["needs"] == "prepare"
    assert "needs.prepare.outputs.status == 'ready'" in jobs["supplement"]["if"]
    assert jobs["apply"]["needs"] == "supplement"
    assert set(jobs["supplement_retry"]["needs"]) == {"prepare", "apply"}
    assert "needs.apply.outputs.needs_retry == 'true'" in jobs["supplement_retry"]["if"]
    assert "github.actor == github.repository_owner" in jobs["prepare"]["if"]
    assert "github.actor == github.repository_owner" in jobs["supplement_retry"]["if"]
    assert jobs["apply_retry"]["needs"] == "supplement_retry"
    assert (
        jobs["apply"]["outputs"]["needs_retry"]
        == "${{ steps.apply.outputs.needs_retry }}"
    )
    for name, attempt in (
        ("supplement", 1),
        ("apply", 1),
        ("supplement_retry", 2),
        ("apply_retry", 2),
    ):
        scripts = "\n".join(step.get("run", "") for step in jobs[name]["steps"])
        assert f"--attempt {attempt}" in scripts
        assert "--manual" not in scripts
    for attempt, producer, consumer in (
        (1, "supplement", "apply"),
        (2, "supplement_retry", "apply_retry"),
    ):
        upload = next(
            step
            for step in jobs[producer]["steps"]
            if step.get("uses", "").startswith("actions/upload-artifact@")
        )
        download = next(
            step
            for step in jobs[consumer]["steps"]
            if step.get("uses", "").startswith("actions/download-artifact@")
        )
        assert (
            upload["with"]["name"]
            == download["with"]["name"]
            == (
                "issue-supplement-${{ github.run_id }}-${{ github.run_attempt }}-"
                + str(attempt)
            )
        )
        assert (
            download["with"]["path"] == "${{ runner.temp }}/issue-supplement-incoming"
        )
    assert set(jobs["failed"]["needs"]) == set(jobs) - {"failed"}
    failure_download = next(
        step
        for step in jobs["failed"]["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert failure_download["with"]["name"] == (
        "issue-supplement-${{ github.run_id }}-${{ github.run_attempt }}-${{ env.SUPPLEMENT_ATTEMPT }}"
    )
    assert jobs["failed"]["env"]["SUPPLEMENT_ATTEMPT"] == (
        "${{ needs.apply.outputs.needs_retry == 'true' && '2' || '1' }}"
    )
    for job in jobs.values():
        assert "actions" not in job["permissions"]
        assert all(
            "dispatch" not in step.get("run", "")
            for step in job["steps"]
            if step.get("id") != "prepare"
        )


def test_privileged_workflow_actions_match_verified_official_release_tags() -> None:
    # Verified against official tag refs through REST and git ls-remote.
    expected = {
        "actions/checkout": ("3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
        "actions/upload-artifact": (
            "cf430e030ddbb5b0abf93d22962f4752f3646cd9",
            "v7.0.2",
        ),
        "actions/download-artifact": (
            "9000827ccba6bdab643e8b6fd33ac0654aef8333",
            "v8.0.2",
        ),
        "astral-sh/setup-uv": ("37802adc94f370d6bfd71619e3f0bf239e1f3b78", "v7.6.0"),
    }
    text = (ROOT / ".github/workflows/issue-supplement.yml").read_text()
    uses = re.findall(r"(?m)^\s*uses: (\S+)@(\S+) # (v\S+)$", text)
    workflow = yaml.load(text, Loader=yaml.BaseLoader)
    count = sum(
        "uses" in step for job in workflow["jobs"].values() for step in job["steps"]
    )
    assert len(uses) == count
    assert {action for action, _, _ in uses} == expected.keys()
    assert all(
        re.fullmatch("[0-9a-f]{40}", sha) and expected[action] == (sha, version)
        for action, sha, version in uses
    )


def test_manual_validation_uses_production_repair_flow_without_github_writes(
    supplement_env: SupplementEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(ROOT / "scripts/github_actions"))
    validation = importlib.import_module("agy_allowlist_validation")
    env = supplement_env
    profile = Path(os.environ["HOME"]) / ".gemini/antigravity-cli/settings.json"
    profile.parent.mkdir(parents=True)
    profile.write_text('{"agentMode":"auto"}')
    runner = validation.Runner(env.root, env.agy, validation.saved_digest())
    runner.phase, runner.number = "pipeline", 1
    env.turns(env.writer(after="原文に存在しないanchor"), env.writer(), PASS)
    monkeypatch.setattr(pipeline, "run_headless", runner.turn)
    with runner.policy.scope():
        assert env.run("supplement") == 0
    assert env.bundle()["status"] == "ready"
    assert len(runner.ledger.rows()) == 3
    assert [item["role"] for item in runner.ledger.rows()] == [
        "writer-1",
        "writer-2",
        "verifier-2",
    ]
    assert env.mutations() == []
    with pytest.raises(validation.agy.AgyError):
        validation.agy._check_user_settings(env.root)


SOURCE = "<!-- parent-improvement-source:v1 parent=2 key=first -->"
EXTRACTION = (
    "<!-- parent-improvement-extraction:v1 parent=2 proposal=3 candidates=I-2-first -->"
)
PROPOSAL = "<!-- parent-improvement-proposal:v1 parent=2 generation=1 -->"
REPORT = "<!-- ops-report-proposal: R-1 report=#90 option=%E7%B6%99%E7%B6%9A -->"


@pytest.mark.parametrize("marker", [PROPOSAL, EXTRACTION, SOURCE])
def test_improvement_issues_are_not_supplemented(
    supplement_env: SupplementEnv, marker: str
) -> None:
    env = supplement_env
    state = env.state()
    state["issue"]["body"] = marker + "\n\n" + env.original
    if marker == PROPOSAL:
        state["issue"]["labels"].append({"name": "issue:proposal"})
    env.save(state)
    assert env.run("supplement") == 0
    assert env.bundle()["status"] == "not_target"
    assert env.calls("agy") == []
    assert env.run("apply") == 0
    assert env.state()["issue"]["body"] == state["issue"]["body"]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("marker", [EXTRACTION, SOURCE, REPORT])
def test_misplaced_marker_blocks_generation_and_patch(
    supplement_env: SupplementEnv, late: bool, marker: str
) -> None:
    env = supplement_env
    if late:
        assert env.run("supplement") == 0 and env.bundle()["status"] == "ready"
    state = env.state()
    body = f"\n{marker}\n\n{env.original}"
    if late:
        state["mutation"] = {"read": state["issue_reads"] + 2, "body": body}
    else:
        state["issue"]["body"] = body
    env.save(state)
    if late:
        assert env.run("apply") == 1
    else:
        assert env.run("prepare") == 1
        assert env.run("supplement") == 1 and not env.calls("agy")
    assert env.run("fail") == 1
    assert not env.mutations() and env.state()["issue"]["body"] == body


def test_historical_proposal_sources_are_validated_before_writing(
    original: str,
) -> None:
    enabled = "2026-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="independent parent"):
        pipeline.supplement_state(
            ["issue:parent", "issue:child"], enabled, enabled, body=SOURCE
        )
    for marker in (
        SOURCE + "\n" + SOURCE,
        SOURCE + "\n" + EXTRACTION,
        SOURCE.replace("v1", "v2"),
        SOURCE.replace(" key=first", ""),
        SOURCE.replace("first", "Bad"),
        REPORT + "\n" + REPORT,
        REPORT.replace("#90", "#0"),
        REPORT.replace("%E7", "%e7"),
        REPORT.replace("%E7", "%ZZ"),
    ):
        body = marker + "\n" + original
        assert issue_format.validate_body(body, is_child=False)
        with pytest.raises(ValueError):
            pipeline.supplement_state(["issue:parent"], enabled, enabled, body=body)
    for marker in (REPORT, f"~~~\n{SOURCE}\n~~~", f"<!--\n{SOURCE}", f"> {SOURCE}"):
        body = marker + "\n" + original
        assert not issue_format.validate_body(body, is_child=False)
        assert (
            pipeline.supplement_state(["issue:parent"], enabled, enabled, body=body)
            == "pending"
        )


def test_workflow_isolated_dependencies_cover_issue_supplement_imports() -> None:
    def norm(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    workflow = yaml.load(
        (ROOT / ".github/workflows/issue-supplement.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked: dict[str, tuple[str, list[str]]] = {}
    for pkg in lock["package"]:
        key = norm(pkg["name"])
        deps = [norm(dep["name"]) for dep in pkg.get("dependencies", [])]
        locked[key] = (pkg["version"], deps)

    job_specs: dict[str, set[tuple[str, str]]] = {}
    for job_name, job in workflow["jobs"].items():
        found: list[set[tuple[str, str]]] = []
        for step in job["steps"]:
            script = step.get("run", "")
            if "python -m issue_supplement" not in script:
                continue
            collapsed = script.replace("\\\n", " ")
            tokens = shlex.split(collapsed)
            uv_index = tokens.index("uv")
            assert tokens[uv_index : uv_index + 4] == [
                "uv",
                "run",
                "--isolated",
                "--no-project",
            ]
            specs: set[tuple[str, str]] = set()
            index = uv_index + 4
            while index < len(tokens) and tokens[index] == "--with":
                spec = tokens[index + 1]
                assert "==" in spec, f"unpinned workflow dependency: {spec}"
                pkg_name, version = spec.split("==", 1)
                normalized = norm(pkg_name)
                assert normalized in locked, f"unknown locked package: {pkg_name}"
                specs.add((normalized, version))
                index += 2
            assert specs, f"{job_name}: missing --with specifications"
            found.append(specs)
        assert len(found) == 1, f"{job_name}: expected one issue_supplement command"
        job_specs[job_name] = found[0]

    declared_sets = list(job_specs.values())
    assert all(specs == declared_sets[0] for specs in declared_sets), job_specs

    # Transitive closure of distributions declared in --with pins.
    allowed_dists: set[str] = set()
    queue = [name for name, _ in declared_sets[0]]
    while queue:
        current = queue.pop()
        if current in allowed_dists:
            continue
        allowed_dists.add(current)
        if current in locked:
            queue.extend(locked[current][1])

    allowed_modules: set[str] = set()
    for module, dists in importlib_metadata.packages_distributions().items():
        if any(norm(dist) in allowed_dists for dist in dists):
            allowed_modules.add(module)

    ops_root = ROOT / ".agents/ops"
    local_modules = {
        path.stem
        for base in (ops_root, ops_root / "lib")
        for path in base.iterdir()
        if path.suffix == ".py" or (path.is_dir() and not path.name.startswith("."))
    }
    probe = """
import importlib, json, os, runpy, sys

allowed = set(json.loads(os.environ["ALLOWED_MODULES"]))
stdlib = set(sys.stdlib_module_names) | set(sys.builtin_module_names)

class Guard:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in stdlib or top in allowed:
            return None
        raise ModuleNotFoundError(f"No module named {top!r}", name=top)

sys.meta_path.insert(0, Guard())
sys.argv = ["issue_supplement", "--help"]
try:
    runpy.run_module("issue_supplement", run_name="__main__")
except SystemExit as exc:
    assert exc.code == 0, f"unexpected exit code: {exc.code}"
for mod in (
    "issue_supplement.cli",
    "issue_supplement.pipeline",
    "issue_supplement.github",
    "issue_supplement.invariants",
    "issue_supplement.markdown",
    "issue_supplement.publication",
    "issue_supplement.workspace",
    "agent_output",
    "agy_headless",
):
    importlib.import_module(mod)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ops_root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "ALLOWED_MODULES": json.dumps(sorted(allowed_modules | local_modules)),
    }
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
