import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.tasks.event_vlm.serving.engine import __main__ as cli
from src.tasks.event_vlm.serving.engine import launch
from src.tasks.event_vlm.serving.engine.admission import require_admission
from src.tasks.event_vlm.serving.engine.profile import LaunchSpec


def test_cli_has_no_unmanaged_vllm_entrypoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["engine", "_vllm"])
    with pytest.raises(SystemExit, match="2"):
        cli._dispatch()
    assert "invalid choice" in capsys.readouterr().err


def test_direct_launch_requires_running_queue_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENNIS_RUN_ID", "test-job")
    monkeypatch.setenv("TENNIS_REPRO_DIR", str(tmp_path / "repro" / "test-job"))
    with pytest.raises(RuntimeError, match="active training queue allocation"):
        require_admission(tmp_path)


@pytest.mark.parametrize("resource", ("all", "half"))
def test_admission_checks_session_and_resource_of_running_job(
    tmp_path: Path, resource: str
) -> None:
    (tmp_path / "running").mkdir()
    (tmp_path / "running" / "test-job.job").touch()
    state = tmp_path / "state"
    state.mkdir()
    owner = os.getpid()
    start = Path(f"/proc/{owner}/stat").read_text().rsplit(")", 1)[1].split()[19]
    (state / "test-job.owner").write_text(
        f"pid={owner}\nstart_time={start}\njob=test-job.job\n"
    )
    command = [
        sys.executable,
        "-c",
        "import sys; from pathlib import Path; "
        "from src.tasks.event_vlm.serving.engine.admission import require_admission; "
        "sys.stdin.readline(); print(require_admission(Path(sys.argv[1])))",
        str(tmp_path),
    ]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(
            os.environ,
            TENNIS_RUN_ID="test-job",
            TENNIS_REPRO_DIR=str(tmp_path / "repro" / "test-job"),
        ),
        start_new_session=True,
        text=True,
    ) as child:
        slot = "all" if resource == "all" else "0"
        (state / "test-job.state").write_text(
            f"pid={child.pid}\npgid={child.pid}\nstate=running\nresource={resource}\nslot={slot}\n"
        )
        try:
            stdout, stderr = child.communicate("\n", timeout=5)
        finally:
            if child.poll() is None:
                child.kill()
    if resource == "all":
        assert child.returncode == 0, stderr
        assert stdout.strip() == "test-job"
    else:
        assert child.returncode == 1
        assert "active training queue allocation" in stderr


def test_verification_deadline_kills_and_reaps_reader_before_engine_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "verifier.pid"
    monkeypatch.setattr(launch, "queue_root", lambda: tmp_path)
    monkeypatch.setattr(launch, "require_admission", lambda _: "test-job")
    monkeypatch.setattr(
        launch,
        "_VERIFY_SCRIPT",
        f"import os, time; from pathlib import Path; "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)",
    )
    spec = LaunchSpec(schema_version=1, registry=tmp_path, checkpoint_root=tmp_path)
    plan = tmp_path / "plan.json"
    plan.write_text(spec.model_dump_json())
    lease = tmp_path / "ready.json"
    args = argparse.Namespace(plan=plan, lease=lease, duration=1)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="Weight verification exceeded"):
        launch.run_engine(args)
    assert time.monotonic() - started < 4
    assert not lease.exists()
    assert not Path(f"/proc/{pid_file.read_text()}/stat").exists()
