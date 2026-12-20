"""Resolve xdist estimates for the foreground and detached pytest entrypoints."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping
from contextlib import chdir, suppress
from pathlib import Path

from .local_resources import (
    LEASE_FD_ENV,
    CapacityWait,
    Resources,
    capacity,
    inherited_reservation,
    reserve,
    scope_command,
)
from .opsproc import (
    DEFAULT_TERM_GRACE_SECONDS,
    CommandError,
    enable_child_subreaper,
    terminate_descendants,
)

WRAPPER = "pytest_locked.sh"
CONTROLLER_MIB = 1024
WORKER_MIB = 2048
AUTO_WORKERS_ENV = "PYTEST_XDIST_AUTO_NUM_WORKERS"


class _ResourcesBusy(Exception):
    pass


def pytest_plan(
    arguments: list[str],
    environment: Mapping[str, str],
    limit: Resources,
    *,
    cwd: Path,
    wrapper: bool,
) -> tuple[list[str], Resources]:
    """Use pytest's option grammar and fix the count before loading test code."""
    from _pytest.config import UsageError, get_config
    from _pytest.config.findpaths import determine_setup
    from xdist import plugin  # type: ignore[import-untyped]

    fit = max(
        1, min(limit.cpu_slots, (limit.memory_mib - CONTROLLER_MIB) // WORKER_MIB)
    )
    try:
        with chdir(cwd):
            config = get_config()
            config.pluginmanager.register(plugin, "xdist")
            parse = config._parser.parse_known_args
            env_options = shlex.split(environment.get("PYTEST_ADDOPTS", ""))
            preliminary = parse([*env_options, *arguments])
            config._rootpath, config._inipath, config._inicfg, _ = determine_setup(
                inifile=preliminary.inifilename,
                override_ini=preliminary.override_ini,
                args=preliminary.file_or_dir,
                rootdir_cmd_arg=preliminary.rootdir or None,
                invocation_dir=cwd,
            )
            config._parser.addini("addopts", "Extra command line options", "args")
            defaults = [*config.getini("addopts"), *env_options]
            if "--" in defaults:
                raise ValueError("pytest addopts must allow an explicit worker count")
            options = parse([*defaults, *arguments])
            if options.tx or options.px:
                raise ValueError("local pytest requires -n instead of --tx or --px")
            requested: int | str | None = options.numprocesses
            if wrapper and parse(arguments).numprocesses is None:
                requested = min(4, fit)
            maximum = options.maxprocesses
            if isinstance(requested, str):
                if requested not in ("auto", "logical"):
                    raise ValueError(f"invalid pytest worker count: {requested!r}")
                if options.usepdb:
                    count = 0
                elif override := environment.get(AUTO_WORKERS_ENV):
                    count = min(int(override), fit)
                else:
                    config.option.numprocesses = requested
                    previous = os.environ.pop(AUTO_WORKERS_ENV, None)
                    try:
                        count = min(plugin.pytest_xdist_auto_num_workers(config), fit)
                    finally:
                        if previous is not None:
                            os.environ[AUTO_WORKERS_ENV] = previous
            else:
                count = requested or 0
    except (TypeError, UsageError, ValueError) as exc:
        raise ValueError(f"cannot resolve local pytest workers: {exc}") from exc

    if count < 0 or (maximum is not None and maximum < 0):
        raise ValueError("pytest worker counts must be nonnegative")
    if maximum:
        count = min(count, maximum)
    end = arguments.index("--") if "--" in arguments else len(arguments)
    fixed_count = ["-n", str(count)]
    if arguments[max(0, end - 2) : end] != fixed_count:
        arguments = [*arguments[:end], *fixed_count, *arguments[end:]]
    slots = max(1, count)
    return arguments, Resources(slots, CONTROLLER_MIB + slots * WORKER_MIB)


def job_pytest_plan(
    command: list[str], environment: Mapping[str, str], limit: Resources, *, cwd: Path
) -> tuple[list[str], Resources] | None:
    """Recognize direct pytest, its wrapper, and the serial pre-push command."""
    executable = Path(command[0]).name
    if executable == "env":
        variables = dict(environment)
        index = 2 if command[1:2] == ["--"] else 1
        while index < len(command) and re.match(r"[A-Za-z_]\w*=", command[index]):
            name, _, value = command[index].partition("=")
            variables[name] = value
            index += 1
        if index == len(command):
            return None
        if command[index].startswith("-") and any(
            Path(arg).name in ("pytest", "py.test", WRAPPER)
            for arg in command[index + 1 :]
        ):
            raise ValueError("use env assignments without options for managed pytest")
        plan = job_pytest_plan(command[index:], variables, limit, cwd=cwd)
        return (command[:index] + plan[0], plan[1]) if plan is not None else None

    wrapper_at = 1 if executable in ("bash", "sh") else 0
    if wrapper_at and command[1:2] == ["--"]:
        wrapper_at = 2
    if len(command) > wrapper_at and Path(command[wrapper_at]).name == WRAPPER:
        script = command[wrapper_at]
        if wrapper_at == 0 and "/" not in script:
            found = shutil.which(script, path=environment.get("PATH", os.defpath))
            if found is None:
                raise ValueError("could not locate the pytest wrapper on PATH")
            script = found
        wrapper_cwd = ((cwd / script).parent / "../..").resolve()
        arguments, request = pytest_plan(
            command[wrapper_at + 1 :], environment, limit, cwd=wrapper_cwd, wrapper=True
        )
        return [*command[: wrapper_at + 1], *arguments], request
    if wrapper_at and any(Path(arg).name == WRAPPER for arg in command[1:]):
        raise ValueError(f"invoke the pytest wrapper directly or with bash {WRAPPER}")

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
        module = command[index : index + 2]
        if module == ["-m", "scripts.ci_metrics.prepush"]:
            # prepush always invokes the wrapper with -n 0 and reuses this lease.
            return command, Resources(1, CONTROLLER_MIB + WORKER_MIB)
        if module != ["-m", "pytest"]:
            return None
        index += 2
    else:
        return None
    arguments, request = pytest_plan(
        command[index:], environment, limit, cwd=cwd, wrapper=False
    )
    return [*command[:index], *arguments], request


def _run_foreground(command: list[str], fd: int, *, ops_directory: str) -> int:
    enable_child_subreaper()
    proc: subprocess.Popen[bytes] | None = None
    pending: int | None = None

    def forward(signum: int, _frame: object) -> None:
        nonlocal pending
        pending = signum
        if proc is not None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signum)

    handlers = {
        sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        proc = subprocess.Popen(
            scope_command(command, fd, None, ops_directory=ops_directory),
            pass_fds=(fd,),
            start_new_session=True,
        )
        if pending is not None:
            forward(pending, None)
        # A test can be waiting for an entire process group to disappear.
        # Reap adopted children while pytest is live so their zombies cannot
        # keep that group alive. Only pytest determines the wrapper's result.
        while True:
            pid, status = os.waitpid(-1, 0)
            if pid == proc.pid:
                code = os.waitstatus_to_exitcode(status)
                proc.returncode = code
                break
        proc = None
        terminate_descendants(DEFAULT_TERM_GRACE_SECONDS)
        # A child can exit between the helper's reap and its /proc scan.
        # This supervisor owns only this job's descendants.
        with suppress(ChildProcessError):
            while True:
                os.waitpid(-1, 0)
        return code
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def exec_pytest(python: str, arguments: list[str], *, ops_directory: str) -> int:
    no_resource_wait = arguments[:1] == ["--no-resource-wait"]
    if no_resource_wait:
        arguments = arguments[1:]

    def report_wait(wait: CapacityWait) -> None:
        if no_resource_wait:
            raise _ResourcesBusy(wait.message())
        print(
            f"pytest_locked: waiting for local resources ({wait.message()})",
            file=sys.stderr,
        )

    try:
        inherited = inherited_reservation()
        args, request = pytest_plan(
            arguments, os.environ, inherited or capacity(), cwd=Path.cwd(), wrapper=True
        )
        command = [python, "-m", "pytest", *args]
        if inherited is not None:
            excess = CapacityWait(request, Resources(0, 0), inherited)
            if excess.reasons():
                raise ValueError(
                    "pytest exceeds the enclosing job's reservation; size the enclosing "
                    f"job with --cpu-slots and --memory-mib ({excess.message()})"
                )
            if not no_resource_wait:
                os.execv(python, command)
            # Keep the test process and its lease in the enclosing job's scope.
            code = subprocess.run(
                command, pass_fds=(int(os.environ[LEASE_FD_ENV]),), check=False
            ).returncode
        else:
            with reserve(request, report_wait) as fd:
                code = _run_foreground(command, fd, ops_directory=ops_directory)
        if no_resource_wait and code == os.EX_TEMPFAIL:
            # In this mode 75 is reserved for a test run that never acquired resources.
            print(
                f"pytest_locked: pytest failed with exit code {code}", file=sys.stderr
            )
            return 1
        return code if code >= 0 else 128 - code
    except _ResourcesBusy as exc:
        print(f"pytest_locked: local resources busy ({exc})", file=sys.stderr)
        return os.EX_TEMPFAIL
    except (CommandError, ImportError, OSError, ValueError) as exc:
        print(f"pytest_locked: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
