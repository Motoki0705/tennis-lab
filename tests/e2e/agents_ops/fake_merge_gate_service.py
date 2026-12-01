"""Test systemd-run boundary for the merge controller's transient unit."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


def run() -> int:
    options = sys.argv[1 : sys.argv.index("--")]
    command = sys.argv[sys.argv.index("--") + 1 :]
    assert {"--user", "--collect", "--service-type=notify"} <= set(options)
    # The controller is a tl launch: tl --dev <source> merge-gate <arguments>.
    assert command[1] == "--dev" and command[3] == "merge-gate", command
    # Pretend the manager still has old authorization and source settings.
    env = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(
            (
                "AGENTS_TEST_",
                "PARENT_GH_",
                "TENNIS_TEST_",
                "MERGE_GATE_TEST_",
                "REVIEW_AGENT_",
            )
        )
    }
    env.update(AGENT_AUTO_MERGE="1", PYTHONPATH="/stale/controller/source")
    properties: dict[str, str] = {}
    for flag in options:
        kind, _, value = flag.partition("=")
        if kind == "--property":
            name, _, setting = value.partition("=")
            assert not name.startswith("Exec"), flag
            properties[name] = setting
        elif kind == "--setenv":
            name, supplied, setting = value.partition("=")
            env[name] = setting if supplied else os.environ[name]
    for name in properties["UnsetEnvironment"].split():
        env.pop(name, None)
    # The production launcher reads the repository from its config.json; the
    # test launcher takes the configured repository from the environment.
    env["TL_REPO_ROOT"] = os.environ["TL_REPO_ROOT"]
    cwd = Path(properties["WorkingDirectory"].removeprefix("-"))
    log_path = Path(properties["StandardOutput"].removeprefix("append:"))
    assert properties["StandardError"] == properties["StandardOutput"]
    unit = next(
        flag.removeprefix("--unit=") for flag in options if flag.startswith("--unit=")
    )
    with Path(env["MERGE_GATE_TEST_LAUNCHES"]).open("a") as record:
        record.write(
            json.dumps(
                {
                    "command": command,
                    "cwd": str(cwd),
                    "unit": unit,
                    "env": {
                        name: env.get(name)
                        for name in (
                            "AGENT_AUTO_MERGE",
                            "CODEX_HOME",
                            "GH_CONFIG_DIR",
                            "XDG_CONFIG_HOME",
                            "XDG_STATE_HOME",
                            "TRAINING_QUEUE_DIR",
                            "PARENT_LOCAL_JOBS_DIR",
                            "PATH",
                        )
                    },
                }
            )
            + "\n"
        )
    if env.get("MERGE_GATE_TEST_FAIL_START"):
        print(f"Job for {unit}.service failed: injected start failure", file=sys.stderr)
        return 1
    # Only the transport and capacity test shims reach the service.
    env["PYTHONPATH"] += os.pathsep + env["MERGE_GATE_TEST_BOOTSTRAP"]
    with (
        tempfile.TemporaryDirectory(prefix="gate-ready-") as short,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as ready,
        log_path.open("ab") as log,
    ):
        env["NOTIFY_SOCKET"] = str(Path(short) / "ready")
        ready.bind(env["NOTIFY_SOCKET"])
        ready.settimeout(10)
        # A separate supervisor reports the controller's exit status.
        supervise = """
import os, socket, subprocess, sys
result = subprocess.run(sys.argv[1:], check=False)
if address := os.environ.get("MERGE_GATE_TEST_STOPPED"):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as notice:
        notice.connect(address)
        notice.sendall(str(result.returncode).encode())
"""
        subprocess.Popen(
            [sys.executable, "-c", supervise, *command],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        assert ready.recv(1024) == b"READY=1"
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
