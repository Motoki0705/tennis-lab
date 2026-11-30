"""Hardware counters of parent CLI commands with metrics on and off.

Run from the repository root: it seeds the benchmark state with the driver
``tests/benchmarks/agents_ops/parent_profile.py`` and starts each command as
that driver does (same argv and environment), one process at a time, metrics
off and on alternately; the first round only warms the bytecode cache. Each
process gets ``perf_event_open`` counters for user-space instructions and
cycles and for page faults, inherited by its children and enabled at exec
(``perf_event_paranoid`` 2 is enough), plus its ``wait4`` user, system and
minor-fault counts. Instructions do not depend on the host's load; cycles and
CPU time do.

usage: counters.py --revision REV [--revision REV...] --commands status,... \
           --repeats N --state-scale S --output ROWS.jsonl --work DIR
Each process appends one JSON row to ROWS.jsonl.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

DRIVER = Path("tests/benchmarks/agents_ops/parent_profile.py").resolve()
SYS_PERF_EVENT_OPEN = 298  # x86_64
# (type, config): PERF_TYPE_HARDWARE instructions / cycles, PERF_TYPE_SOFTWARE page faults.
EVENTS = {"instructions": (0, 1), "cycles": (0, 0), "page_faults": (1, 2)}
libc = ctypes.CDLL(None, use_errno=True)


def _attr(kind: int, config: int) -> Any:
    size = 112
    buffer = bytearray(size)
    struct.pack_into("IIQ", buffer, 0, kind, size, config)
    # disabled, inherit, exclude_kernel, exclude_hv, enable_on_exec
    flags = (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6) | (1 << 12)
    struct.pack_into("Q", buffer, 40, flags)
    return (ctypes.c_char * size).from_buffer(buffer)


def count(argv: list[str], env: dict[str, str], cwd: Path) -> dict[str, Any]:
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(write)
        os.read(read, 1)
        os.chdir(cwd)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.dup2(null, 2)
        os.execve(argv[0], argv, env)
    os.close(read)
    descriptors = {}
    try:
        for name, (kind, config) in EVENTS.items():
            fd = libc.syscall(SYS_PERF_EVENT_OPEN, _attr(kind, config), pid, -1, -1, 0)
            if fd < 0:
                error = ctypes.get_errno()
                raise OSError(error, f"perf_event_open {name}: {os.strerror(error)}")
            descriptors[name] = fd
    except OSError:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        raise
    os.write(write, b"x")
    os.close(write)
    _, status, usage = os.wait4(pid, 0)
    values: dict[str, Any] = {
        name: struct.unpack("Q", os.read(fd, 8))[0] for name, fd in descriptors.items()
    }
    for fd in descriptors.values():
        os.close(fd)
    values.update(
        exit_code=os.waitstatus_to_exitcode(status),
        user_seconds=usage.ru_utime,
        system_seconds=usage.ru_stime,
        wait4_minflt=usage.ru_minflt,
    )
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", action="append", required=True)
    parser.add_argument("--commands", required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--state-scale", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    options = parser.parse_args()
    spec = importlib.util.spec_from_file_location("parent_profile", DRIVER)
    assert spec and spec.loader
    driver = importlib.util.module_from_spec(spec)
    sys.modules["parent_profile"] = driver
    spec.loader.exec_module(driver)
    for revision in options.revision:
        for command in options.commands.split(","):
            measure(driver, options, revision, command)


def measure(driver: Any, options: Any, revision: str, command: str) -> None:
    args = argparse.Namespace(
        checkout=Path(".").resolve(),
        revision=revision,
        output=(options.work / f"{revision[:12]}-{command}").resolve(),
        commands=[command],
        concurrency=[1],
        latency_ms=[0],
        cache=["warm"],
        repeats=1,
        state_scale=options.state_scale,
        no_metrics_repeats=0,
        condition=None,
        profile_concurrency=0,
        profile_latency_ms=0,
        profile_commands=[],
        profile_clocks=["wall"],
        largest=1,
    )
    bench = driver.Bench(args)
    bench.prepare()
    with bench.FakeGitHub(
        bench.fixtures.FAKE_GH,
        state=bench.github_state,
        calls=bench.github_calls,
        lock=bench.github_lock,
        repository=bench.repo,
    ) as github:
        bench.github = github
        bench.setup_parents()
        bench.add_peers()
        bench.snapshot("base")
        if command == "merge-status":
            bench.request_reviews()
            bench.snapshot("reviewed")
        github.latency = 0
        expected = driver.EXPECTED_EXIT.get(command, 0)
        for repeat in range(options.repeats + 1):
            for enabled in (False, True):
                bench.restore("reviewed" if command == "merge-status" else "base")
                target, command_args = bench.argv(command, 1)
                metrics = (
                    Path(tempfile.mktemp(dir=bench.root, suffix=".jsonl"))
                    if enabled
                    else None
                )
                env = bench.environment(target, metrics=metrics, profile=None)
                argv = [
                    sys.executable,
                    "-m",
                    "parent",
                    "--repo",
                    "o/r",
                    "--parent",
                    str(target),
                    *command_args,
                ]
                values = count(argv, env, bench.repo)
                if values["exit_code"] != expected:
                    raise SystemExit(f"{command} exited {values['exit_code']}")
                if repeat == 0:
                    continue
                row = {
                    "revision": bench.revision,
                    "command": command,
                    "state_scale": options.state_scale,
                    "metrics_enabled": enabled,
                    "repeat": repeat,
                    **values,
                }
                with options.output.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
