"""Read-only detection of repository ops processes running outside tl."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OPS = ".agents/ops"
PATH_LAUNCHED = (f"{OPS}/lib/d_capacity.py",)
# Keep detecting processes from old checkouts after removing their tl entries.
_RETIRED_PACKAGES = {
    "board",
    "dispatcher",
    "herdr_labels",
    "issues",
    "lead",
    "parent",
    "project_progress",
    "review",
    "worker_status",
}
# Interpreter options whose value follows (python --help).
VALUED = {"-W", "-X", "--check-hash-based-pycs"}
_PYTHON = re.compile(r"python(?:[23](?:\.[0-9]+)*)?")


@dataclass(frozen=True)
class Process:
    pid: int
    argv: list[str]
    cwd: Path
    environ: Mapping[str, str]
    executable: str


def processes(proc: Path = Path("/proc")) -> tuple[list[Process], list[dict[str, Any]]]:
    """This user's readable processes, and the ones it could not read."""
    found, unreadable = [], []
    uid = os.getuid()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            name = (entry / "comm").read_text().strip()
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
        argv = [os.fsdecode(arg) for arg in raw.split(b"\0")[:-1]]
        found.append(
            Process(
                int(entry.name),
                argv,
                cwd,
                environ,
                executable,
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
    packages = packages | _RETIRED_PACKAGES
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


def report(runtime_home: Path, modules: Iterable[str]) -> dict[str, Any]:
    """Everything that may still run ops code outside tl (``modules``: entries)."""
    found, unreadable = processes()
    own = os.getpid()
    found = [process for process in found if process.pid != own]
    packages = {module.split(".")[0] for module in modules}
    generations = runtime_home / "generations"
    rows = legacy_processes(found, generations, packages)
    return {
        "outcome": "legacy_found" if rows else "clean",
        "processes": rows,
        "unreadable_processes": unreadable,
    }
