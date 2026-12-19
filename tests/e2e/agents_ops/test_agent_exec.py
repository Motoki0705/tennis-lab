"""Exercise the headless agent wrapper with fake claude/codex executables."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest

from tests.support.agents_ops.model_pins import (
    CODEX_REVIEW_MODEL,
    WORKER_DEFAULT_MODEL,
    codex_review_config,
)

ROOT = Path(__file__).resolve().parents[3]
AGENT_EXEC = ROOT / ".agents/ops/lib/agent_exec.sh"

FAKE_CLAUDE = Path(__file__).with_name("fake_agent_cli.py").read_text(encoding="utf-8")
FAKE_CODEX = FAKE_CLAUDE


def _install_fake(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    _install_fake(bin_dir, "claude", FAKE_CLAUDE)
    _install_fake(bin_dir, "codex", FAKE_CODEX)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_ARGS": str(tmp_path / "args.txt"),
        "FAKE_CWD": str(tmp_path / "cwd.txt"),
        "CODEX_HOME": str(tmp_path / "codex-home"),
    }
    return subprocess.run(
        ["bash", str(AGENT_EXEC), *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize(
    ("mode", "claude_flag", "codex_flag"),
    [
        ("read-only", "--tools", "read-only"),
        ("write", "bypassPermissions", "--dangerously-bypass-approvals-and-sandbox"),
    ],
)
def test_prompt_round_trips_to_output(
    tmp_path: Path, agent: str, mode: str, claude_flag: str, codex_flag: str
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("hello agent\n", encoding="utf-8")
    out = tmp_path / "out" / "result.md"

    result = _run(
        tmp_path,
        "--agent", agent,
        "--cwd", str(work),
        "--prompt-file", str(prompt),
        "--out", str(out),
        "--mode", mode,
        "--log-dir", str(tmp_path / "logs"),
    )  # fmt: skip

    assert result.returncode == 0, result.stderr
    assert out.read_text(encoding="utf-8") == "hello agent\n"
    args = (tmp_path / "args.txt").read_text(encoding="utf-8").splitlines()
    assert (claude_flag if agent == "claude" else codex_flag) in args
    if agent == "claude" and mode == "read-only":
        assert "bypassPermissions" not in args
        tools = args[args.index("--tools") + 1 : args.index("--permission-mode")]
        assert tools == ["Read", "Grep", "Glob"]
    model = args[args.index("--model") + 1]
    assert model == ("claude-opus-5-5" if agent == "claude" else WORKER_DEFAULT_MODEL)
    if agent == "claude":
        assert (tmp_path / "cwd.txt").read_text(encoding="utf-8").strip() == str(work)
    else:
        assert args[args.index("--cd") + 1] == str(work)


def test_empty_output_fails_loudly(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("", encoding="utf-8")

    result = _run(
        tmp_path,
        "--agent", "claude",
        "--cwd", str(work),
        "--prompt-file", str(prompt),
        "--out", str(tmp_path / "out.md"),
        "--log-dir", str(tmp_path / "logs"),
    )  # fmt: skip

    assert result.returncode != 0
    assert "empty final message" in result.stderr


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--agent", "gemini"],
        ["--mode", "admin"],
    ],
)
def test_invalid_arguments_are_rejected(tmp_path: Path, bad_args: list[str]) -> None:
    work = tmp_path / "work"
    work.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("x", encoding="utf-8")
    base = {
        "--agent": "claude",
        "--cwd": str(work),
        "--prompt-file": str(prompt),
        "--out": str(tmp_path / "out.md"),
    }
    base.update(dict(zip(bad_args[::2], bad_args[1::2], strict=True)))
    args = [item for pair in base.items() for item in pair]

    result = _run(tmp_path, *args)

    assert result.returncode == 2


def _agent_args(
    tmp_path: Path, agent: str, *extra: str
) -> subprocess.CompletedProcess[str]:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    prompt = tmp_path / "prompt.md"
    prompt.write_text("profile\n", encoding="utf-8")
    return _run(
        tmp_path,
        "--agent", agent,
        "--cwd", str(work),
        "--prompt-file", str(prompt),
        "--out", str(tmp_path / "out.md"),
        "--log-dir", str(tmp_path / "logs"),
        *extra,
    )  # fmt: skip


def _codex_args(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return _agent_args(tmp_path, "codex", *extra)


def test_profile_uses_its_own_pins(tmp_path: Path) -> None:
    config = codex_review_config(tmp_path / "fixed.conf")
    result = _codex_args(
        tmp_path,
        "--mode",
        "read-only",
        "--profile",
        "review",
        "--config-file",
        str(config),
    )

    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args.txt").read_text(encoding="utf-8").splitlines()
    assert args[args.index("--model") + 1] == CODEX_REVIEW_MODEL
    # xhigh, not the default CODEX_EFFORT (max): the profile's own pin is used.
    assert 'model_reasoning_effort="xhigh"' in args
    assert 'service_tier="default"' in args
    assert "profile=review" in result.stderr


def test_corpus_profile_grants_only_staged_reads(tmp_path: Path) -> None:
    result = _codex_args(
        tmp_path, "--profile", "corpus_curation", "--mode", "read-only"
    )

    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert 'default_permissions="corpus_curation"' in args
    permission = next(arg for arg in args if arg.startswith("permissions="))
    assert tomllib.loads(permission)["permissions"]["corpus_curation"] == {
        "filesystem": {
            ":minimal": "read",
            str((tmp_path / "work").resolve()): "read",
            str((tmp_path / "bin/codex").resolve()): "read",
        },
        "network": {"enabled": False},
    }
    assert "--sandbox" not in args
    assert "--strict-config" in args and "--ignore-user-config" in args


def test_read_only_claude_uses_read_tools_and_added_directories(
    tmp_path: Path,
) -> None:
    sources = tmp_path / "sources"
    sources.mkdir()
    result = _agent_args(tmp_path, "claude", "--read-dir", str(sources))
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert args[args.index("--model") + 1] == "claude-opus-5-5"
    assert args[args.index("--effort") + 1] == "xhigh"
    assert args[args.index("--output-format") + 1] == "stream-json"
    assert args[args.index("--tools") + 1 : args.index("--permission-mode")] == [
        "Read",
        "Grep",
        "Glob",
    ]
    assert args[args.index("--permission-mode") + 1] == "dontAsk"
    assert "--strict-mcp-config" in args
    assert args[args.index("--add-dir") + 1] == str(sources)
    assert not {"--restricted", "--safe-mode", "--settings"}.intersection(args)


def test_research_knowledge_confines_claude_to_its_input(tmp_path: Path) -> None:
    result = _agent_args(tmp_path, "claude", "--profile", "research_knowledge")

    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert args[args.index("--model") + 1] == "claude-opus-5-5"
    assert args[args.index("--effort") + 1] == "xhigh"
    assert args[args.index("--tools") + 1 : args.index("--permission-mode")] == [
        "Read",
        "Grep",
        "Glob",
    ]
    assert args[args.index("--permission-mode") + 1] == "dontAsk"
    assert {"--strict-mcp-config", "--restricted", "--safe-mode"}.issubset(args)
    assert "--add-dir" not in args
    assert json.loads(args[args.index("--settings") + 1]) == {
        "permissions": {"blockFileToolReadsOutsideWorkingDirectories": True}
    }
    assert (tmp_path / "cwd.txt").read_text().strip() == str(tmp_path / "work")


@pytest.mark.parametrize("unsafe", ["extra-directory", "checkout", "write", "old-cli"])
def test_research_knowledge_refuses_unconfined_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe: str
) -> None:
    extra = []
    if unsafe == "extra-directory":
        extra = ["--read-dir", str(tmp_path)]
    elif unsafe == "checkout":
        subprocess.run(["git", "init", "-q", str(tmp_path / "work")], check=True)
    elif unsafe == "write":
        extra = ["--mode", "write"]
    else:
        monkeypatch.setenv("FAKE_CLAUDE_VERSION", "2.1.332 (Claude Code)")
    result = _agent_args(tmp_path, "claude", "--profile", "research_knowledge", *extra)

    assert result.returncode != 0
    assert not (tmp_path / "args.txt").exists()
    if unsafe == "old-cli":
        record = next((tmp_path / "logs").rglob("result.json"))
        assert "requires Claude Code 2.1.333" in json.loads(record.read_text())["error"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--profile", "nosuch"], "agents.conf must set NOSUCH_CODEX_MODEL"),
        (["--profile", "review", "--model", "x"], "cannot be combined"),
        (["--profile", "Bad-Name"], "invalid --profile"),
        (["--profile", ""], "invalid --profile"),
    ],
)
def test_profile_errors_never_fall_back(
    tmp_path: Path, extra: list[str], message: str
) -> None:
    result = _codex_args(tmp_path, *extra)

    assert result.returncode == 2
    assert message in result.stderr
    assert not (tmp_path / "args.txt").exists()


def test_relative_paths_resolve_against_caller_cwd(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "prompt.md").write_text("relative\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _install_fake(bin_dir, "claude", FAKE_CLAUDE)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_ARGS": str(tmp_path / "args.txt"),
        "FAKE_CWD": str(tmp_path / "cwd.txt"),
        "CODEX_HOME": str(tmp_path / "codex-home"),
    }

    result = subprocess.run(
        ["bash", str(AGENT_EXEC), "--agent", "claude", "--cwd", "work",
         "--prompt-file", "prompt.md", "--out", "out/result.md", "--log-dir", "logs"],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=False,
    )  # fmt: skip

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out/result.md").read_text(encoding="utf-8") == "relative\n"
    assert not (work / "out").exists()


def test_stale_output_is_not_reported_as_success(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("", encoding="utf-8")
    out = tmp_path / "out.md"
    out.write_text("stale result\n", encoding="utf-8")

    result = _run(
        tmp_path,
        "--agent", "codex",
        "--cwd", str(work),
        "--prompt-file", str(prompt),
        "--out", str(out),
        "--log-dir", str(tmp_path / "logs"),
    )  # fmt: skip

    assert result.returncode != 0
    assert "empty final message" in result.stderr


def _run_installer(
    tmp_path: Path,
    unit_names: list[str],
    *args: str,
    systemctl_status: int = 0,
    script_in_worktree: bool = False,
    cwd_in_worktree: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    repo = tmp_path / "repo"
    ops = repo / ".agents/ops"
    (ops / "demo/systemd").mkdir(parents=True)
    for name in unit_names:
        (ops / "demo/systemd" / name).write_text("[Unit]\n", encoding="utf-8")
    installer = ops / "install_units.sh"
    installer.write_text(
        (ROOT / ".agents/ops/install_units.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*git_args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=test",
             "-c", "user.email=test@example.com", *git_args],
            env=env, check=True, capture_output=True,
        )  # fmt: skip

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "fixture")
    worktree = tmp_path / "linked"
    if script_in_worktree or cwd_in_worktree:
        git("worktree", "add", "--detach", str(worktree), "HEAD")
    if script_in_worktree:
        installer = worktree / ".agents/ops/install_units.sh"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "systemctl_calls.txt"
    _install_fake(
        bin_dir,
        "systemctl",
        f'#!/usr/bin/env bash\necho "$*" >> {calls}\n'
        f'[[ "$*" == *daemon-reload* ]] && exit {systemctl_status}\nexit 0\n',
    )
    result = subprocess.run(
        ["bash", str(installer), *args],
        cwd=worktree if cwd_in_worktree else repo,
        env={**env, "PATH": f"{bin_dir}:{os.environ['PATH']}",
             "XDG_CONFIG_HOME": str(tmp_path / "config")},
        text=True, capture_output=True, check=False,
    )  # fmt: skip
    return result, calls


@pytest.mark.parametrize(
    "unit_names", [["demo.service"], ["demo.service", "demo.timer", "zz.service"]]
)
def test_install_units_never_enables_units(
    tmp_path: Path, unit_names: list[str]
) -> None:
    result, calls = _run_installer(tmp_path, unit_names)

    assert result.returncode == 0, result.stderr
    assert calls.read_text().splitlines() == ["--user daemon-reload"]


def test_install_units_propagates_reload_failure(tmp_path: Path) -> None:
    result, _ = _run_installer(
        tmp_path, ["demo.service", "demo.timer"], systemctl_status=5
    )

    assert result.returncode == 5


def test_install_units_rejects_removed_enable_before_side_effects(
    tmp_path: Path,
) -> None:
    result, calls = _run_installer(tmp_path, ["demo.service", "demo.timer"], "--enable")
    assert result.returncode == 2
    assert "spin ops on <target>" in result.stderr
    assert not calls.exists()
    assert not (tmp_path / "config").exists()


def test_install_units_creates_missing_unit_dir(tmp_path: Path) -> None:
    result, calls = _run_installer(tmp_path, ["demo.service"])

    assert result.returncode == 0, result.stderr
    unit = tmp_path / "config/systemd/user/demo.service"
    assert unit.is_symlink()
    assert unit.resolve() == tmp_path / "repo/.agents/ops/demo/systemd/demo.service"
    assert calls.read_text().splitlines() == ["--user daemon-reload"]


@pytest.mark.parametrize("cwd_in_worktree", [False, True])
@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_install_units_rejects_linked_source_before_side_effects(
    tmp_path: Path, cwd_in_worktree: bool, extra: list[str]
) -> None:
    result, calls = _run_installer(
        tmp_path, ["demo.service", "demo.timer"], *extra,
        script_in_worktree=True, cwd_in_worktree=cwd_in_worktree,
    )  # fmt: skip

    assert result.returncode != 0
    assert "linked worktree" in result.stderr
    assert not (tmp_path / "config").exists()
    assert not calls.exists()
    assert "link demo" not in result.stdout


def test_install_units_uses_main_source_when_cwd_is_linked(tmp_path: Path) -> None:
    result, calls = _run_installer(tmp_path, ["demo.service"], cwd_in_worktree=True)

    assert result.returncode == 0, result.stderr
    unit = tmp_path / "config/systemd/user/demo.service"
    assert unit.resolve() == tmp_path / "repo/.agents/ops/demo/systemd/demo.service"
    assert calls.read_text().splitlines() == ["--user daemon-reload"]


RETIRED_UNITS = [
    ("tennis-lab-cross-review.service", ".agents/ops/ops_control/README.md"),
    ("tennis-lab-cross-review.timer", ".agents/ops/ops_control/README.md"),
    *[
        (f"tennis-lab-{stem}.{kind}", ".agents/ops/ops_control/README.md")
        for stem in (
            "weekly-report",
            "ops-report",
            "ops-triage",
            "memory-autodream",
            "ci-watch",
            "dispatch-judgement",
            "improvement-expire",
            "parent-feedback",
            "parent-publications",
        )
        for kind in ("service", "timer")
    ],
    ("tennis-lab-dispatch-supervisor.service", ".agents/ops/ops_control/README.md"),
]


@pytest.mark.parametrize(("name", "readme"), RETIRED_UNITS)
@pytest.mark.parametrize("where", ["direct", "dangling", "wants"])
@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_installer_refuses_retired_units_before_side_effects(
    tmp_path: Path, name: str, readme: str, where: str, extra: list[str]
) -> None:
    directory = tmp_path / "config/systemd/user"
    if where == "wants":
        directory /= "timers.target.wants"
    directory.mkdir(parents=True)
    old = directory / name
    if where == "direct":
        old.write_text("[Unit]\n")
    else:
        old.symlink_to(tmp_path / "removed-source" / name)
    result, calls = _run_installer(tmp_path, ["demo.service", "demo.timer"], *extra)
    assert result.returncode == 2
    assert "retired unit remains" in result.stderr
    assert str(old) in result.stderr
    assert readme in result.stderr
    assert "daemon-reload" in result.stderr
    assert old.is_file() if where == "direct" else old.is_symlink()
    assert not calls.exists()
    assert not (tmp_path / "config/systemd/user/demo.service").exists()
    assert not (tmp_path / "config/systemd/user/demo.timer").exists()
    assert "link " not in result.stdout


@pytest.mark.parametrize(("name", "readme"), RETIRED_UNITS)
@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_installer_never_reintroduces_retired_source(
    tmp_path: Path, name: str, readme: str, extra: list[str]
) -> None:
    result, calls = _run_installer(tmp_path, ["demo.timer", name], *extra)
    assert result.returncode == 2
    assert "retired source unit" in result.stderr
    assert name in result.stderr
    assert readme in result.stderr
    assert not calls.exists()
    assert not (tmp_path / "config").exists()
    assert "link " not in result.stdout


def test_installer_reinstall_keeps_current_units_and_cannot_restore_review(
    tmp_path: Path,
) -> None:
    result, calls = _run_installer(
        tmp_path, ["tennis-lab-cleanup.timer", "tennis-lab-cleanup.service"]
    )
    assert result.returncode == 0, result.stderr
    installer = tmp_path / "repo/.agents/ops/install_units.sh"
    env = {
        **os.environ,
        "PATH": str(tmp_path / "bin") + os.pathsep + os.environ["PATH"],
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
    }
    again = subprocess.run(
        ["bash", str(installer)], env=env, text=True, capture_output=True, check=False
    )
    assert again.returncode == 0, again.stderr
    units = list((tmp_path / "config/systemd/user").glob("*"))
    assert sorted(p.name for p in units) == [
        "tennis-lab-cleanup.service",
        "tennis-lab-cleanup.timer",
    ]
    assert calls.read_text().splitlines() == [
        "--user daemon-reload",
        "--user daemon-reload",
    ]


@pytest.mark.parametrize(
    "profile,model,effort",
    [(None, WORKER_DEFAULT_MODEL, "max"), ("review", CODEX_REVIEW_MODEL, "xhigh")],
)
def test_profile_and_implementation_argv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str | None,
    model: str,
    effort: str,
) -> None:
    flags = (
        (
            "--profile",
            profile,
            "--config-file",
            str(codex_review_config(tmp_path / "pins")),
        )
        if profile
        else ()
    )
    result = _codex_args(tmp_path, *flags)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert args == [
        "--disable",
        "daemon_auto_start",
        "exec",
        "--cd",
        str(tmp_path / "work"),
        "--sandbox",
        "read-only",
        "--json",
        "--output-last-message",
        args[args.index("--output-last-message") + 1],
        "--model",
        model,
        "-c",
        f'model_reasoning_effort="{effort}"',
        "-c",
        'service_tier="default"',
    ] + (
        ["-c", 'web_search="disabled"', "--disable", "multi_agent"]
        if profile == "review"
        else []
    ) + ["-"]
