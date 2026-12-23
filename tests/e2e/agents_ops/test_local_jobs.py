from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.local_jobs import JOB, OPS, _write_meta
from tests.support.agents_ops.local_jobs import local_jobs as local_jobs


@pytest.mark.parametrize(
    ("exit_code", "expected_state", "output_script"),
    [
        (
            0,
            "done",
            "import sys; print('line 1', flush=True); print('all ok', file=sys.stderr)",
        ),
        (
            7,
            "failed",
            "import sys; print('starting check'); print('ERROR: test failed on line 9', file=sys.stderr); sys.exit(7)",
        ),
    ],
)
def test_run_job_records_completion_and_log_excerpt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_jobs: Any,
    exit_code: int,
    expected_state: str,
    output_script: str,
) -> None:
    root = tmp_path / "jobs"
    root.mkdir(mode=0o700)
    cwd = tmp_path / "work"
    cwd.mkdir()
    job_dir = _write_meta(
        local_jobs,
        root,
        JOB,
        cwd=cwd,
        command=[sys.executable, "-c", output_script],
    )

    with tempfile.TemporaryDirectory(prefix="notify-") as short:
        notify_path = str(Path(short) / "notify.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify_sock:
            notify_sock.bind(notify_path)
            notify_sock.settimeout(120)
            monkeypatch.setenv("NOTIFY_SOCKET", notify_path)
            assert local_jobs.run_job(root, JOB) == 0
            assert notify_sock.recv(1024) == b"READY=1"

    completion = json.loads((job_dir / "completion.json").read_text(encoding="utf-8"))
    assert completion["schema_version"] == 1
    assert completion["job_id"] == JOB
    assert completion["name"] == "sample"
    assert completion["state"] == expected_state
    assert completion["exit_code"] == exit_code
    assert completion["duration_seconds"] >= 0.0
    assert completion["log_path"] == str(job_dir / "output.log")

    observed = local_jobs.job_status(JOB, root=root)
    assert observed is not None
    assert observed["state"] == expected_state
    assert observed["exit_code"] == exit_code
    assert observed["log_path"] == str(job_dir / "output.log")
    assert completion["resources"]["state"] == "acquired"
    assert completion["resources"]["wait_seconds"] == 0
    if exit_code == 0:
        assert observed["log_excerpt"] == "line 1\nall ok"
    else:
        assert "ERROR: test failed on line 9" in observed["log_excerpt"]


def test_run_job_missing_executable_records_failed_completion(
    tmp_path: Path, local_jobs: Any
) -> None:
    root = tmp_path / "jobs"
    root.mkdir(mode=0o700)
    job_dir = _write_meta(
        local_jobs,
        root,
        JOB,
        cwd=tmp_path,
        command=[str(tmp_path / "no-such-binary")],
    )
    assert local_jobs.run_job(root, JOB) == 0
    assert (job_dir / "completion.json").is_file()
    observed = local_jobs.job_status(JOB, root=root)
    assert observed is not None
    assert observed["state"] == "failed"
    assert observed["exit_code"] == 127
    assert "failed to execute command" in observed["log_excerpt"]


def test_run_job_sigterm_cancels_child_and_records_cancelled(
    tmp_path: Path, local_jobs: Any
) -> None:
    root = tmp_path / "jobs"
    root.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="local-cancel-") as short:
        notify_path = Path(short) / "notify.sock"
        gate_path = Path(short) / "gate.sock"
        child_script = (
            "import socket, sys, time; "
            f"s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); "
            f"s.connect({str(gate_path)!r}); "
            "s.sendall(b'child_ready'); "
            "s.recv(1)"
        )
        job_dir = _write_meta(
            local_jobs,
            root,
            JOB,
            cwd=tmp_path,
            command=[sys.executable, "-c", child_script],
        )
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify_sock,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gate_server,
        ):
            notify_sock.bind(str(notify_path))
            notify_sock.settimeout(120)
            gate_server.bind(str(gate_path))
            gate_server.listen(1)
            gate_server.settimeout(120)
            wrapper = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lib.local_jobs",
                    "_run",
                    str(root),
                    JOB,
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": str(OPS),
                    "NOTIFY_SOCKET": str(notify_path),
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert notify_sock.recv(1024) == b"READY=1"
                conn, _ = gate_server.accept()
                with conn:
                    assert conn.recv(64) == b"child_ready"
                    wrapper.send_signal(signal.SIGTERM)
                    out, err = wrapper.communicate(timeout=120)
                    assert wrapper.returncode == 0, out + err
            finally:
                if wrapper.poll() is None:
                    wrapper.kill()
                    wrapper.communicate(timeout=120)
    observed = local_jobs.job_status(JOB, root=root)
    assert observed is not None
    assert observed["state"] == "cancelled"
    assert observed["exit_code"] == 128 + signal.SIGTERM
    assert (job_dir / "completion.json").is_file()


def test_start_invokes_systemd_run_and_validates_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_jobs: Any
) -> None:
    root = tmp_path / "jobs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls_log = tmp_path / "systemd-calls.jsonl"
    fake_systemd = bin_dir / "systemd-run"
    fake_systemd.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"with Path({str(calls_log)!r}).open('a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if os.environ.get('FAIL_SYSTEMD'):\n"
        "    print('unit launch refused', file=sys.stderr)\n"
        "    sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_systemd.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TL_LOCAL_JOBS_DIR", str(root))

    started = local_jobs.start_job(
        name="pytest-unit",
        positional=[".venv/bin/pytest", "-q", "tests/unit/agents_ops"],
        cwd=str(tmp_path),
    )
    job_id = started["job_id"]
    assert started["unit"] == f"tennis-lab-local-job-{job_id}"
    assert Path(started["log_path"]) == root / job_id / "output.log"
    job_dir = root / job_id
    assert (job_dir.stat().st_mode & 0o777) == 0o700
    assert (job_dir / "meta.json").is_file()
    meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["command"] == [".venv/bin/pytest", "-q", "tests/unit/agents_ops"]
    assert meta["cwd"] == str(tmp_path.resolve())

    args = json.loads(calls_log.read_text(encoding="utf-8").splitlines()[0])
    assert "--user" in args
    assert "--quiet" in args
    assert "--collect" in args
    assert f"--unit=tennis-lab-local-job-{job_id}" in args
    assert "--service-type=notify" in args
    assert "--property=TimeoutStartSec=30s" in args
    assert "--property=UMask=0077" in args
    assert f"--property=WorkingDirectory={tmp_path.resolve()}" in args
    assert any(flag.startswith("--setenv=PYTHONPATH=") for flag in args)
    # The detached runner is the same development launch as this test.
    assert args[args.index("--") + 1 :] == [
        str(Path(os.environ["TL_RUNTIME_HOME"]) / "bin/tl"),
        "--dev",
        os.environ["TL_RUNTIME_ROOT"],
        "local-jobs",
        "_run",
        str(root),
        job_id,
    ]

    shell_started = local_jobs.start_job(
        name="pipe_check",
        positional=[],
        shell="echo ok | wc -l",
        cwd=str(tmp_path),
        cpu_slots=2,
        memory_mib=1024,
    )
    shell_meta = json.loads(
        (root / shell_started["job_id"] / "meta.json").read_text(encoding="utf-8")
    )
    assert shell_meta["command"] == ["bash", "-lc", "echo ok | wc -l"]
    assert shell_meta["cpu_slots"] == 2
    assert shell_meta["memory_mib"] == 1024

    monkeypatch.setenv("FAIL_SYSTEMD", "1")
    with pytest.raises(ValueError, match="unit launch refused"):
        local_jobs.start_job(name="fail-launch", positional=["echo", "hi"])
    failed_dirs = [p for p in root.iterdir() if p.name.endswith("_fail-launch")]
    assert len(failed_dirs) == 1
    failed_completion = json.loads((failed_dirs[0] / "completion.json").read_text())
    assert failed_completion["state"] == "failed"
    assert failed_completion["exit_code"] == 1

    for kwargs in (
        {"name": "../bad", "positional": ["echo"]},
        {"name": "-bad", "positional": ["echo"]},
        {"name": "bad name", "positional": ["echo"]},
        {"name": "ok", "positional": []},
        {"name": "ok", "positional": ["echo"], "shell": "echo"},
        {"name": "ok", "positional": [], "shell": "   "},
        {"name": "ok", "positional": ["echo"], "cwd": str(tmp_path / "missing")},
        {"name": "ok", "positional": ["echo"], "cpu_slots": 0},
        {"name": "ok", "positional": ["echo"], "memory_mib": -1},
    ):
        with pytest.raises(ValueError):
            local_jobs.start_job(**kwargs)


def test_cli_start_and_status_inspect_live_and_completed_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_jobs: Any, capsys: Any
) -> None:
    root = tmp_path / "jobs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_systemd = bin_dir / "systemd-run"
    fake_systemd.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "cmd = args[args.index('--') + 1:]\n"
        "env = dict(os.environ)\n"
        "for flag in args:\n"
        "    if flag.startswith('--setenv=') and '=' in flag.removeprefix('--setenv='):\n"
        "        k, _, v = flag.removeprefix('--setenv=').partition('=')\n"
        "        env[k] = v\n"
        "subprocess.run(cmd, env=env, check=True)\n",
        encoding="utf-8",
    )
    fake_systemd.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TL_LOCAL_JOBS_DIR", str(root))

    assert (
        local_jobs.main(
            [
                "start",
                "--name",
                "echo_ok",
                "--cwd",
                str(tmp_path),
                "--",
                sys.executable,
                "-c",
                "print('cli output ok')",
            ]
        )
        == 0
    )
    started = json.loads(capsys.readouterr().out)
    job_id = started["job_id"]

    assert local_jobs.main(["status", job_id]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["job_id"] == job_id
    assert status["state"] == "done"
    assert status["exit_code"] == 0
    assert status["runner_alive"] is False
    assert status["log_excerpt"] == "cli output ok"

    assert local_jobs.main(["status", "20261124T010203Z_0123456789ab_missing"]) == 2
    assert "unknown local job_id" in capsys.readouterr().err
