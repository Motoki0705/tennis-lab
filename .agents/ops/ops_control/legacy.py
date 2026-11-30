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
* ``sessions``: Claude Code processes with old or unverified project hooks,
  and Codex sessions with an old ops ``.py`` clear callback.
* ``stale_worktrees``: old hook settings with no matching Claude process.
* ``hook_warnings``: unverified hook settings or SessionStart reloads.
* ``unreadable_processes``: processes missing the information for a verdict.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CLEAR_CALLBACK = "CODEX_TUI_SESSION_CLEAR_COMMAND"
OPS = ".agents/ops"
PATH_LAUNCHED = (f"{OPS}/lib/d_capacity.py",)
# Interpreter options whose value follows (python --help).
VALUED = {"-W", "-X", "--check-hash-based-pycs"}
_PYTHON = re.compile(r"python(?:[23](?:\.[0-9]+)*)?")
_VARIABLE = re.compile(
    r"\$(?:\{(?P<braced>[a-zA-Z_]\w*)\}|(?P<plain>[a-zA-Z_]\w*))?", re.ASCII
)
_FRAGMENT = re.compile(r"""'[^']*'|"[^"]*"|""" + _VARIABLE.pattern + r"|[*?\[\]{}~#]")
_OPERATOR = re.compile(r"[();<>|&]+")
_OLD_SESSION_START_FILES = (
    f"{OPS}/board/claude_hook.py",
    f"{OPS}/herdr_labels/claude_hook.py",
)
_FILE_LAUNCH_GUARD = ast.dump(
    ast.parse(
        r"""
if __spec__ is None:
    import sys
    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)
"""
    ).body[0]
)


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


def _command_hooks(settings: Path) -> tuple[list[str | None], float]:
    with settings.open("rb") as source:
        data = json.load(source)
        stat = os.fstat(source.fileno())
    commands: list[str | None] = []
    for groups in data.get("hooks", {}).values():
        for group in groups:
            for hook in group["hooks"]:
                if hook.get("type") == "command":
                    command = hook["command"]
                    if not isinstance(command, str):
                        raise ValueError("hook command must be text")
                    # Opaque invocation formats cannot prove a safe target.
                    if "args" in hook or hook.get("shell", "bash") != "bash":
                        command = None
                    commands.append(command)
    # ctime also changes when a settings file is replaced with preserved mtime.
    return list(dict.fromkeys(commands)), max(stat.st_mtime, stat.st_ctime)


def _hook_words(command: str, variables: Mapping[str, str]) -> list[str]:
    """Expand the C5 hook paths within a limited shell grammar."""
    if any(char in command for char in "\r\n\0\\`"):
        raise ValueError("unsupported hook shell syntax")

    def expand_variable(match: re.Match[str]) -> str:
        name = match["braced"] or match["plain"]
        if name not in variables:
            raise ValueError("unknown hook shell variable")
        return variables[name]

    def expand_fragment(match: re.Match[str]) -> str:
        fragment = match[0]
        if fragment.startswith("'"):
            return fragment
        if fragment.startswith('"'):
            return shlex.quote(_VARIABLE.sub(expand_variable, fragment[1:-1]))
        if fragment.startswith("$"):
            value = expand_variable(match)
            if not value or any(char.isspace() or char in "*?[" for char in value):
                raise ValueError("unquoted hook variable needs shell word expansion")
            return shlex.quote(value)
        raise ValueError("unsupported hook shell syntax")

    expanded = _FRAGMENT.sub(expand_fragment, command)
    lexer = shlex.shlex(expanded, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _legacy_hook(
    command: str | None,
    cwd: Path,
    project: Path,
    home: Path,
    pythonpath: str,
    generations: Path,
    packages: set[str],
) -> bool | None:
    """True for an old target, False for a safe target, or None if unresolved."""
    if command is None:
        return None
    try:
        argv = _hook_words(
            command, {"CLAUDE_PROJECT_DIR": str(project), "HOME": str(home)}
        )
        if len(argv) >= 4 and argv[0] == "cd" and argv[2] == "&&":
            cwd, argv = (cwd / argv[1]).resolve(), argv[3:]
        if not argv or any(_OPERATOR.fullmatch(word) for word in argv):
            return None
        if argv[0] in {"echo", "printf", ":", "true", "false"}:
            return False
        if argv[0] in {"env", "/usr/bin/env", "/bin/env"}:
            argv = argv[1:]
            if not argv or not argv[0].startswith("PYTHONPATH="):
                return None
        if argv[0].startswith("PYTHONPATH="):
            pythonpath = argv[0].partition("=")[2]
            argv = argv[1:]
        if not argv:
            return None

        program = cwd / argv[0]
        if (
            program.name == "tl"
            and "/" in argv[0]
            and program.resolve() == (home / ".local/bin/tl").resolve()
        ):
            return False
        if not _PYTHON.fullmatch(program.name):
            if "/" in argv[0] and program.suffix == ".py":
                return _old_file(program.resolve(), generations)
            return None
        main = python_main(argv)
        if main is None:
            return None
        kind, value = main
        if kind == "script":
            path = (cwd / value).resolve()
            return _old_file(path, generations) if path.suffix == ".py" else None
        # Use the same ops package and import-root criteria as the proc scan.
        roots = {
            cwd,
            *((cwd / path).resolve() for path in pythonpath.split(os.pathsep)),
        }
        ops_roots = {root for root in roots if root.parts[-2:] == (".agents", "ops")}
        if value.split(".")[0] not in packages or not ops_roots:
            return None
        return any(not root.is_relative_to(generations) for root in ops_roots)
    except (OSError, RuntimeError, ValueError):
        return None


def _configured_hook_problem(
    commands: list[str | None],
    tree: Path,
    process: Process | None,
    generations: Path,
    packages: set[str],
) -> str | None:
    env = process.environ if process is not None else {}
    cwd = process.cwd if process is not None else tree
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    pythonpath = env.get("PYTHONPATH", "")
    checks = {
        _legacy_hook(command, cwd, tree, home, pythonpath, generations, packages)
        for command in commands
    }
    if True in checks:
        return "old_hooks"
    if None in checks:
        return "hook_command_unverified"
    return None


def _refuses_file_launch(target: Path) -> bool:
    """Recognize the C5 guard before any checkout imports or side effects."""
    try:
        source = ast.parse(target.read_bytes(), filename=str(target))
    except (OSError, SyntaxError, ValueError):
        return False
    body = source.body[1:] if ast.get_docstring(source) is not None else source.body
    first = next(
        (
            node
            for node in body
            if not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
        ),
        None,
    )
    return first is not None and ast.dump(first) == _FILE_LAUNCH_GUARD


def _hook_snapshot(tree: Path) -> tuple[list[str | None], float | None, str | None]:
    try:
        commands, changed = _command_hooks(tree / ".claude/settings.json")
    except FileNotFoundError:
        return [], None, None
    except OSError:
        return [], None, "settings_unreadable"
    except (AttributeError, KeyError, TypeError, ValueError):
        return [], None, "settings_invalid"
    return commands, changed, None


def _worktree_at(path: Path, trees: list[Path]) -> Path | None:
    return next((tree for tree in trees if path.is_relative_to(tree)), None)


def claude_sessions(
    found: Iterable[Process], trees: list[Path], generations: Path, packages: set[str]
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Check current hooks and any cached C5 SessionStart targets."""
    # The innermost worktree wins: linked worktrees live under the main one.
    trees = sorted(trees, key=lambda tree: len(tree.parts), reverse=True)
    by_tree: dict[Path, list[Process]] = {}
    ambiguous_projects: set[int] = set()
    for process in found:
        if process.name != "claude":
            continue
        cwd_tree = _worktree_at(process.cwd, trees)
        # The hook's project root can stay at the launch directory after a
        # worktree change. A conflicting launch hint cannot prove refusal.
        project_dir = process.environ.get("CLAUDE_PROJECT_DIR")
        start_dir = Path(project_dir or process.environ.get("PWD", ""))
        start_tree = _worktree_at(start_dir, trees)
        tree = cwd_tree or start_tree
        if tree is not None:
            by_tree.setdefault(tree, []).append(process)
            if (start_tree is not None or project_dir) and start_tree != tree:
                ambiguous_projects.add(process.pid)

    sessions: list[dict[str, Any]] = []
    stale: list[str] = []
    warnings: list[dict[str, Any]] = []
    for tree in trees:
        commands, changed, error = _hook_snapshot(tree)
        live = by_tree.get(tree, [])
        if not live:
            reason = error or _configured_hook_problem(
                commands, tree, None, generations, packages
            )
            if reason == "old_hooks":
                stale.append(str(tree))
            elif reason:
                warnings.append({"worktree": str(tree), "reason": reason})
            continue
        targets = [tree / path for path in _OLD_SESSION_START_FILES]
        guarded = None
        for process in live:
            if process.pid in ambiguous_projects:
                reason = "hook_project_unverified"
            else:
                reason = error or _configured_hook_problem(
                    commands, tree, process, generations, packages
                )
            # ConfigChange can reject an edit (including removal of SessionStart).
            # With absent settings, shipped hook targets can still remain on disk.
            reload_unverified = (
                process.started <= changed
                if changed is not None
                else any(target.is_file() for target in targets)
            )
            if reason is None and reload_unverified:
                if guarded is None:
                    guarded = all(_refuses_file_launch(target) for target in targets)
                if guarded:
                    warnings.append(
                        {
                            "pid": process.pid,
                            "worktree": str(tree),
                            "reason": "refused_by_target",
                            "targets": list(map(str, targets)),
                        }
                    )
                else:
                    reason = "session_start_reload_unverified"
            if reason is not None:
                sessions.append(
                    {
                        "pid": process.pid,
                        "cwd": str(process.cwd),
                        "worktree": str(tree),
                        "reason": reason,
                    }
                )
    return sessions, sorted(stale), warnings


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
    sessions, stale, hook_warnings = claude_sessions(
        found, worktrees(repo), generations, packages
    )
    result = {
        "processes": legacy_processes(found, generations, packages),
        "sessions": [*sessions, *clear_callbacks(found, generations)],
        "stale_worktrees": stale,
        "hook_warnings": hook_warnings,
        "unreadable_processes": unreadable,
    }
    clean = not result["processes"] and not result["sessions"]
    return {"outcome": "clean" if clean else "legacy_found", **result}
