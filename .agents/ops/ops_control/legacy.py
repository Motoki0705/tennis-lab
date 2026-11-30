"""Find what still runs ops code outside ``tl``: processes and Claude sessions.

The migration check fails for running legacy processes and sessions (native
README, 初回移行). Ops code started before the switch keeps running from its
checkout's files, and the old checkout guard does not refuse it in a linked
worktree:

* ``processes``: Pythons of this user that run an ops entry, a module of an ops
  package (``-m parent``) or a file under ``.agents/ops``, from a tree outside
  the runtime's generations, without ``TL_RUNTIME_ROOT`` (so neither ``tl`` nor
  ``tl --dev`` started them). ``lib/d_capacity.py`` is launched by path on
  purpose (training queue). Tests and other commands that only import ops
  code are not entries and are not listed.
* ``sessions``: Claude Code processes whose worktree settings still invoke
  the old ops hooks, and Codex sessions with an old ops ``.py`` clear callback.
* ``stale_worktrees``: old hook settings with no matching Claude process.
* ``hook_warnings``: unverified hook settings or SessionStart reloads.
* ``unreadable_processes``: processes missing the information for a verdict.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LAUNCHER = '"$HOME/.local/bin/tl" '
CLEAR_CALLBACK = "CODEX_TUI_SESSION_CLEAR_COMMAND"
OPS = ".agents/ops"
OLD_HOOK_PREFIX = f'"$CLAUDE_PROJECT_DIR/.venv/bin/python" "$CLAUDE_PROJECT_DIR/{OPS}/'
PATH_LAUNCHED = (f"{OPS}/lib/d_capacity.py",)
# Interpreter options whose value follows (python --help).
VALUED = {"-W", "-X", "--check-hash-based-pycs"}


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    name: str
    argv: list[str]
    cwd: Path
    environ: Mapping[str, str]
    executable: str
    started: float  # Seconds since the epoch.


def processes(proc: Path = Path("/proc")) -> tuple[list[Process], list[dict[str, Any]]]:
    """This user's readable processes, and the ones it could not read."""
    found, unreadable = [], []
    uid = os.getuid()
    # Start times count clock ticks from boot (CLOCK_BOOTTIME); /proc/stat's
    # btime is whole seconds, too coarse to order a start against a file.
    boot = time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
    ticks = os.sysconf("SC_CLK_TCK")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            name = (entry / "comm").read_text().strip()
            stat = (entry / "stat").read_text()
            raw = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue  # Ended while listed.
        if not raw:
            continue  # A zombie runs no code.
        try:
            cwd = Path(os.readlink(entry / "cwd"))
            executable = os.readlink(entry / "exe")
            environ = dict(
                os.fsdecode(item).split("=", 1)
                for item in (entry / "environ").read_bytes().split(b"\0")
                if b"=" in item
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            unreadable.append({"pid": int(entry.name), "name": name})
            continue
        fields = stat.rsplit(")", 1)[1].split()  # From the state, field 3.
        started = boot + int(fields[19]) / ticks
        argv = [os.fsdecode(arg) for arg in raw.split(b"\0")[:-1]]
        found.append(
            Process(
                int(entry.name),
                int(fields[1]),
                name,
                argv,
                cwd,
                environ,
                executable,
                started,
            )
        )
    return found, unreadable


def python_main(argv: list[str]) -> tuple[str, str] | None:
    """What a Python command line runs: ("module", name), ("script", path)."""
    args = iter(argv[1:])
    for arg in args:
        if arg == "--" or not arg.startswith("-") or arg == "-":
            script = next(args, None) if arg == "--" else arg
            return None if script in (None, "-") else ("script", script)
        if arg in VALUED:
            next(args, None)
            continue
        if arg.startswith("--"):
            continue
        for index, flag in enumerate(arg[1:], start=1):
            if flag in "mcWX":
                value = arg[index + 1 :] or next(args, "")
                if flag == "m":
                    return ("module", value)
                if flag == "c":
                    return None
                break
    return None


def _old_file(path: Path, generations: Path) -> bool:
    """An ops file outside the generations, other than the path-launched helper."""
    return (
        f"/{OPS}/" in f"/{path}"
        and not str(path).endswith(PATH_LAUNCHED)
        and not path.is_relative_to(generations)
    )


def legacy_processes(
    found: Iterable[Process], generations: Path, packages: set[str]
) -> list[dict[str, Any]]:
    rows = []
    for process in found:
        if not Path(process.executable).name.startswith("python"):
            continue
        if "TL_RUNTIME_ROOT" in process.environ:
            continue
        main = python_main(process.argv)
        if main is None:
            continue
        kind, value = main
        if kind == "script":
            path = process.cwd / value  # An absolute value replaces the cwd.
            trees = [str(path)] if _old_file(path, generations) else []
        else:
            if value.split(".")[0] not in packages:
                continue
            search = [
                str(process.cwd),
                *process.environ.get("PYTHONPATH", "").split(os.pathsep),
            ]
            trees = [
                str(process.cwd / entry)
                for entry in search
                if entry
                and (process.cwd / entry).name == "ops"
                and (process.cwd / entry).parent.name == ".agents"
                and not (process.cwd / entry).is_relative_to(generations)
            ]
        if trees:
            rows.append(
                {
                    "pid": process.pid,
                    "cwd": str(process.cwd),
                    "argv": process.argv,
                    "ops_trees": trees,
                }
            )
    return rows


def worktrees(repo: Path) -> list[Path]:
    listing = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain", "-z"],
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout
    return [
        Path(os.fsdecode(field.removeprefix(b"worktree ")))
        for field in listing.split(b"\0")
        if field.startswith(b"worktree ")
    ]


def _command_hooks(settings: Path) -> tuple[list[tuple[str, str]], float]:
    with settings.open("rb") as source:
        data = json.load(source)
        changed = os.fstat(source.fileno()).st_mtime
    commands = [
        (event, hook["command"])
        for event, groups in data.get("hooks", {}).items()
        for group in groups
        for hook in group["hooks"]
        if hook.get("type") == "command"
    ]
    if any(not isinstance(command, str) for _, command in commands):
        raise ValueError("hook command must be text")
    return commands, changed


def claude_sessions(
    found: Iterable[Process], trees: list[Path]
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Check current project hooks and report any reload uncertainty."""
    # The innermost worktree wins: linked worktrees live under the main one.
    trees = sorted(trees, key=lambda tree: len(tree.parts), reverse=True)
    stale: set[Path] = set()
    session_start_changes: dict[Path, float] = {}
    warnings: list[dict[str, Any]] = []
    for tree in trees:
        try:
            commands, changed = _command_hooks(tree / ".claude/settings.json")
        except FileNotFoundError:
            continue
        except OSError:
            warnings.append({"worktree": str(tree), "reason": "settings_unreadable"})
            continue
        except (AttributeError, KeyError, TypeError, ValueError):
            warnings.append({"worktree": str(tree), "reason": "settings_invalid"})
            continue
        if any(command.startswith(OLD_HOOK_PREFIX) for _, command in commands):
            stale.add(tree)
        if any(
            not command.startswith((LAUNCHER, OLD_HOOK_PREFIX))
            for _, command in commands
        ):
            warnings.append(
                {"worktree": str(tree), "reason": "hook_command_unverified"}
            )
        if any(event == "SessionStart" for event, _ in commands):
            session_start_changes[tree] = changed

    sessions = []
    active_stale: set[Path] = set()
    for process in found:
        if process.name != "claude":
            continue
        tree = next((t for t in trees if process.cwd.is_relative_to(t)), None)
        if tree is None:
            continue
        if tree in stale:
            active_stale.add(tree)
            sessions.append(
                {
                    "pid": process.pid,
                    "cwd": str(process.cwd),
                    "worktree": str(tree),
                    "reason": "old_hooks",
                }
            )
        elif (
            tree in session_start_changes
            and process.started < session_start_changes[tree]
        ):
            # Settings edits normally reload hooks. The host confirmed
            # UserPromptSubmit; it has not verified SessionStart after a reload.
            warnings.append(
                {
                    "pid": process.pid,
                    "worktree": str(tree),
                    "reason": "session_start_reload_unverified",
                }
            )
    return sessions, sorted(map(str, stale - active_stale)), warnings


def clear_callbacks(
    found: Iterable[Process], generations: Path
) -> list[dict[str, Any]]:
    """Codex sessions whose /clear callback is an old ops file.

    The children of a session inherit its environment, so only the topmost
    process with the value is listed.
    """
    holders = {
        process.pid: process
        for process in found
        if process.environ.get(CLEAR_CALLBACK, "").endswith(".py")
        and _old_file(Path(process.environ[CLEAR_CALLBACK]), generations)
    }
    return [
        {
            "pid": process.pid,
            "cwd": str(process.cwd),
            "callback": process.environ[CLEAR_CALLBACK],
            "reason": "old_clear_callback",
        }
        for process in holders.values()
        if process.parent not in holders
        or holders[process.parent].environ[CLEAR_CALLBACK]
        != process.environ[CLEAR_CALLBACK]
    ]


def report(repo: Path, runtime_home: Path, modules: Iterable[str]) -> dict[str, Any]:
    """Everything that may still run ops code outside tl (``modules``: entries)."""
    found, unreadable = processes()
    own = os.getpid()
    found = [process for process in found if process.pid != own]
    packages = {module.split(".")[0] for module in modules}
    generations = runtime_home / "generations"
    sessions, stale, hook_warnings = claude_sessions(found, worktrees(repo))
    result = {
        "processes": legacy_processes(found, generations, packages),
        "sessions": [*sessions, *clear_callbacks(found, generations)],
        "stale_worktrees": stale,
        "hook_warnings": hook_warnings,
        "unreadable_processes": unreadable,
    }
    clean = not result["processes"] and not result["sessions"]
    return {"outcome": "clean" if clean else "legacy_found", **result}
