"""Every ops entry starts as a tl launch; direct checkout launches are refused.

Two checks keep the switch to ``tl`` complete:

* Each module of ``runtime/entries.json`` refuses a launch that neither ``tl``
  nor an explicit development launch prepared, with exit 78 and a reason code:
  a direct ``-m`` launch, a launch of its file by path (before any import),
  and a launch that inherited the variables ``tl`` prepared for another process.
* The tracked files contain no other way to start an entry. Tests (fixtures),
  history records and the explicit development launches listed in
  ``ALLOWED`` are the exceptions, each with its reason.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.agents_ops.runtime_dev import unmanaged_launch

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"
ENTRIES: dict[str, dict[str, str]] = json.loads(
    (OPS / "runtime/entries.json").read_bytes()
)["entries"]
# Run by path from the training queue and deployed alone in the CI queue bundle
# (.agents/skills/training-queue, scripts/github_actions/install_queue_bundle.sh).
# It reads only its own measurement inputs; the tl entry also serves it.
UNGUARDED = {"d-capacity"}
# Tool hooks a controller writes into an agent's disposable workspace with the
# absolute path of its own (frozen) tree, run as ``python -I -B <file>`` without
# tl or the caller's environment (lib/agy_hook.py, explain_html/gemini.py).
# Their ``tl`` entries, the --help probes, check the launch.
PATH_HOOKS = {"agy-tool-hook", "explain-html-no-tools"}
# Fixtures, and records of past runs and decisions, are not launch paths.
RECORDS = ("tests/", ".agents/memory/", ".agents/logs/", "knowledge/")
WORKFLOW_DEV_LAUNCH = "TL_RUNTIME_ROOT: ${{ github.workspace }}"
ALLOWED = {
    # The Stable Core's own verification child of a candidate generation.
    ".agents/ops/native/README.md": "tl-runtime runs runtime.verify",
    ".agents/ops/runtime/README.md": "tl-runtime runs runtime.verify",
    ".agents/ops/native/tl-runtime/src/verify.rs": "tl-runtime runs runtime.verify",
    # Describe the GitHub Actions entry, an explicit development launch.
    ".agents/ops/issue_supplement/README.md": "CI workflow entry",
    ".agents/ops/issue_supplement/__init__.py": "CI workflow entry",
    # Standalone path runs outside any generation (see UNGUARDED).
    ".agents/skills/training-queue/scripts/training_queue.sh": "d_capacity.py by path",
    "scripts/github_actions/install_queue_bundle.sh": "d_capacity.py bundle",
}

_modules = sorted({row["module"] for row in ENTRIES.values()} | {"runtime.verify"})
_module = "|".join(map(re.escape, _modules))
LAUNCH = re.compile(
    # python -m <entry module>, also as an argv list.
    rf"\bpython3?(?:\s+-[A-Za-z]+)*\s+-m\s+(?:{_module})\b"
    rf"|[\"']-m[\"'],\s*[\"'](?:{_module})[\"']"
    # python .agents/ops/<module>.py, or a helper path that a shell runs.
    r"|\bpython3?(?:\s+-[A-Za-z]+)*\s+[\"']?\S*\.agents/ops/\S+\.py"
    r"|\.agents/ops/lib/d_capacity\.py"
)


def _tracked() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [name for name in os.fsdecode(listed).split("\0") if name]


def _launches() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for name in _tracked():
        if name.startswith(RECORDS):
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        lines = [line.strip() for line in text.splitlines() if LAUNCH.search(line)]
        if lines:
            found[name] = lines
    return found


@pytest.mark.parametrize("entry", sorted(set(ENTRIES) - UNGUARDED))
def test_direct_entry_launch_is_refused_with_a_reason(
    entry: str, tmp_path: Path
) -> None:
    command, env = unmanaged_launch(ENTRIES[entry]["module"], "--help", env=os.environ)
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 78, result.stdout + result.stderr
    assert result.stdout == ""
    refusal = json.loads(result.stderr.strip().splitlines()[-1])
    assert refusal["error"] == "runtime_launch_refused"
    assert refusal["code"] == "runtime_launcher_required"


def _refusal(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    assert result.returncode == 78, result.stdout + result.stderr
    assert result.stdout == ""
    (line,) = result.stderr.splitlines()  # One JSON line and nothing else.
    refusal: dict[str, str] = json.loads(line)
    assert refusal["error"] == "runtime_launch_refused"
    return refusal


def _source(entry: str) -> Path:
    resolve = importlib.import_module("runtime.entries").runnable_source
    source: Path = resolve(ROOT, ENTRIES[entry]["module"])
    return source


@pytest.mark.parametrize("entry", sorted(set(ENTRIES) - UNGUARDED - PATH_HOOKS))
def test_file_path_entry_launch_is_refused_before_any_import(
    entry: str, tmp_path: Path
) -> None:
    source = _source(entry)
    # Every top-level ops package fails loudly if the file imports it first.
    poisoned = tmp_path / "poisoned"
    for package in OPS.iterdir():
        if (package / "__init__.py").is_file():
            (poisoned / package.name).mkdir(parents=True)
            (poisoned / package.name / "__init__.py").write_text(
                f"raise SystemExit('imported {package.name}')\n"
            )
    _, env = unmanaged_launch("unused", env=os.environ)
    env["PYTHONPATH"] = str(poisoned)
    result = subprocess.run(
        [sys.executable, str(source), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    refusal = _refusal(result)
    assert refusal["code"] == "runtime_launcher_required"
    assert "file path" in refusal["detail"]


@pytest.mark.parametrize("entry", sorted(PATH_HOOKS))
def test_tool_hooks_run_by_path_in_isolation(entry: str, tmp_path: Path) -> None:
    # Positive control for the exclusion above: the written hook command works
    # from an empty environment, so its file needs no launcher.
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(_source(entry)), "--help"],
        cwd=tmp_path,
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage:")


# The variables a launch of this checkout as generation 000001 carries.
_GENERATION = {
    "TL_RUNTIME_ROOT": str(ROOT),
    "TL_REPO_ROOT": str(ROOT),
    "TL_RUNTIME_GENERATION": "000001-0123456789ab",
    "TL_RUNTIME_SOURCE_SHA": "0123456789ab" + "0" * 28,
}
# Set the launch PID of the exec'd process itself, as tl does.
_OWN_LAUNCH = (
    "import os, sys; os.environ['TL_RUNTIME_LAUNCH_PID'] = str(os.getpid()); "
    "os.execv(sys.executable, [sys.executable, '-P', '-m', 'parent', '--help'])"
)


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("own_launch", None),
        ("descriptor_held", None),
        ("descriptor_missing", "runtime_environment_invalid"),
        ("descriptor_closed", "runtime_environment_invalid"),
        ("descriptor_elsewhere", "runtime_environment_invalid"),
        ("generation_of_another_process", "runtime_environment_inherited"),
        ("dev_of_another_process", "runtime_environment_inherited"),
    ],
)
def test_launch_with_an_inherited_environment_is_refused(
    case: str, code: str | None, tmp_path: Path
) -> None:
    command, env = unmanaged_launch("parent", "--help", env=os.environ)
    env.update(_GENERATION, TL_RUNTIME_HOME=str(tmp_path / "runtime"))
    directory = ROOT if case != "descriptor_elsewhere" else tmp_path
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    pass_fds: tuple[int, ...] = (fd,)
    env["TL_RUNTIME_GENERATION_FD"] = str(fd)
    if case == "own_launch":
        command = [sys.executable, "-c", _OWN_LAUNCH]
    elif case == "descriptor_missing":
        del env["TL_RUNTIME_GENERATION_FD"]
    elif case == "descriptor_closed":
        pass_fds = ()  # The number names no open file in the child.
    elif case == "generation_of_another_process":
        # The variables tl set for this test process, seen by its child.
        env["TL_RUNTIME_LAUNCH_PID"] = str(os.getpid())
    elif case == "dev_of_another_process":
        for name in ("TL_RUNTIME_GENERATION", "TL_RUNTIME_SOURCE_SHA"):
            del env[name]
        del env["TL_RUNTIME_GENERATION_FD"]
        env["TL_RUNTIME_LAUNCH_PID"] = str(os.getpid())
    try:
        result = subprocess.run(
            command,
            cwd=tmp_path,
            env=env,
            pass_fds=pass_fds,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        os.close(fd)
    if code is None:
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout
    else:
        assert _refusal(result)["code"] == code


def test_launch_from_another_source_tree_is_refused(tmp_path: Path) -> None:
    command, env = unmanaged_launch("parent", "--help", env=os.environ)
    env.update(
        TL_RUNTIME_ROOT=str(tmp_path),
        TL_REPO_ROOT=str(ROOT),
        TL_RUNTIME_HOME=str(tmp_path / "runtime"),
    )
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 78
    assert json.loads(result.stderr.strip().splitlines()[-1])["code"] == (
        "runtime_environment_invalid"
    )


def test_tracked_files_start_entries_only_through_tl() -> None:
    found = _launches()
    workflows = {
        name
        for name in found
        if name.startswith(".github/workflows/")
        and WORKFLOW_DEV_LAUNCH in (ROOT / name).read_text(encoding="utf-8")
    }
    unexpected = {
        name: lines
        for name, lines in found.items()
        if name not in ALLOWED and name not in workflows
    }
    assert not unexpected, json.dumps(unexpected, ensure_ascii=False, indent=2)
    # Keep the exceptions current: each still names a launch it explains.
    assert set(ALLOWED) <= set(found), sorted(set(ALLOWED) - set(found))


def test_units_and_agent_hooks_start_the_installed_tl() -> None:
    units = [
        name
        for name in _tracked()
        if name.startswith(".agents/") and name.endswith(".service")
    ]
    assert units
    for name in units:
        text = (ROOT / name).read_text(encoding="utf-8")
        starts = [line for line in text.splitlines() if line.startswith("ExecStart=")]
        assert starts, name
        for line in starts:
            if name.endswith("tennis-lab-runtime-update.service"):
                expected = "ExecStart=%h/.local/state/tennis-lab-agents/runtime/bin/tl-runtime "
            else:
                expected = "ExecStart=%h/.local/bin/tl "
            assert line.startswith(expected), (name, line)
        assert "PYTHONPATH" not in text, name
    settings = json.loads((ROOT / ".claude/settings.json").read_text())
    commands = [
        hook["command"]
        for groups in settings["hooks"].values()
        for group in groups
        for hook in group["hooks"]
    ]
    assert commands
    assert all(command.startswith('"$HOME/.local/bin/tl" ') for command in commands)
