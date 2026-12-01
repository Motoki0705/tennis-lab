"""Resolve xdist estimates for the foreground and detached pytest entrypoints."""

from __future__ import annotations

import os
import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path

from .local_resources import (
    CapacityWait,
    Resources,
    capacity,
    inherited_reservation,
    reserve,
)

WRAPPER = "pytest_locked.sh"
CONTROLLER_MIB = 1024
WORKER_MIB = 2048


def _xdist_options(arguments: list[str]) -> tuple[str | None, int]:
    count = None
    maximum = 0
    options = iter(arguments)
    for opt in options:
        if opt == "--":
            break
        if opt in ("-n", "--numprocesses"):
            count = next(options, "")
        elif opt.startswith("-n"):
            count = opt[2:].removeprefix("=")
        elif opt.startswith("--numprocesses="):
            count = opt.partition("=")[2]
        elif opt == "--maxprocesses" or opt.startswith("--maxprocesses="):
            _, sep, value = opt.partition("=")
            maximum = _count(value if sep else next(options, ""), "--maxprocesses")
    return count, maximum


def _count(raw: str, option: str) -> int:
    try:
        count = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{option} requires a nonnegative integer; got {raw!r}"
        ) from exc
    if count < 0:
        raise ValueError(f"{option} requires a nonnegative integer; got {raw!r}")
    return count


def pytest_plan(
    arguments: list[str],
    environment: Mapping[str, str],
    limit: Resources,
    *,
    wrapper: bool,
) -> tuple[list[str], Resources]:
    """Plan an upper bound; cap automatic xdist counts to the available budget."""
    defaults = shlex.split(environment.get("PYTEST_ADDOPTS", ""))
    fit = max(
        1, min(limit.cpu_slots, (limit.memory_mib - CONTROLLER_MIB) // WORKER_MIB)
    )
    explicit, _ = _xdist_options(arguments)
    if wrapper and explicit is None:
        arguments = ["-n", str(min(4, fit)), *arguments]

    count, maximum = _xdist_options([*defaults, *arguments])
    if count is None or count in ("auto", "logical"):
        workers = min(fit, maximum) if maximum else fit
        end = arguments.index("--") if "--" in arguments else len(arguments)
        arguments = [*arguments[:end], f"--maxprocesses={workers}", *arguments[end:]]
    else:
        workers = _count(count, "--numprocesses")
        if maximum:
            workers = min(workers, maximum)
    workers = max(1, workers)
    return arguments, Resources(workers, CONTROLLER_MIB + workers * WORKER_MIB)


def job_pytest_plan(
    command: list[str], environment: Mapping[str, str], limit: Resources
) -> tuple[list[str], Resources] | None:
    """Recognize direct pytest commands and a direct invocation of the wrapper."""
    executable = Path(command[0]).name
    if executable == "env":
        variables = dict(environment)
        index = 1
        while index < len(command) and re.match(r"[A-Za-z_]\w*=", command[index]):
            name, _, value = command[index].partition("=")
            variables[name] = value
            index += 1
        if index == len(command):
            return None
        plan = job_pytest_plan(command[index:], variables, limit)
        return (command[:index] + plan[0], plan[1]) if plan is not None else None

    wrapper_at = 1 if executable in ("bash", "sh") else 0
    if len(command) > wrapper_at and Path(command[wrapper_at]).name == WRAPPER:
        _, request = pytest_plan(
            command[wrapper_at + 1 :], environment, limit, wrapper=True
        )
        return command, request

    if executable in ("pytest", "py.test"):
        index = 1
    elif re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", executable):
        index = 1
        while index < len(command) and command[index] in (
            "-B",
            "-E",
            "-I",
            "-s",
            "-S",
            "-u",
        ):
            index += 1
        if command[index : index + 2] != ["-m", "pytest"]:
            return None
        index += 2
    else:
        return None
    arguments, request = pytest_plan(command[index:], environment, limit, wrapper=False)
    return [*command[:index], *arguments], request


def exec_pytest(python: str, arguments: list[str]) -> int:
    def report_wait(wait: CapacityWait) -> None:
        print(
            f"pytest_locked: waiting for local resources ({wait.message()})",
            file=sys.stderr,
        )

    try:
        inherited = inherited_reservation()
        args, request = pytest_plan(
            arguments, os.environ, inherited or capacity(), wrapper=True
        )
        command = [python, "-m", "pytest", *args]
        if inherited is not None:
            excess = CapacityWait(request, Resources(0, 0), inherited)
            if excess.reasons():
                raise ValueError(
                    "pytest exceeds the enclosing job's reservation; size the enclosing "
                    f"job with --cpu-slots and --memory-mib ({excess.message()})"
                )
            os.execv(python, command)
        with reserve(request, report_wait) as fd:
            os.set_inheritable(fd, True)
            os.execv(python, command)
    except (OSError, ValueError) as exc:
        print(f"pytest_locked: {exc}", file=sys.stderr)
        return 2
