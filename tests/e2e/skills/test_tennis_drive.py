"""Process boundaries of the Drive skill, with a scripted executable as rclone."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_drive import TREE_SOURCE, MemoryDrive
from tests.support.tennis_drive import backend as backend
from tests.support.tennis_drive import cli as cli
from tests.support.tennis_drive import drive as drive
from tests.support.tennis_drive import memory as memory


def test_tree_cli_publishes_local_progress_and_refuses_stale_id(
    cli: Callable[..., tuple[int, str]], memory: MemoryDrive, tmp_path: Path
) -> None:
    files = {"evaluation.json": b"report", "domain/sample.png": b"image"}
    for name, content in files.items():
        memory.put(f"{TREE_SOURCE}/{name}", content)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "files": digests}))
    recovered, progress = tmp_path / "recovered", tmp_path / "progress.json"
    command = ("download-tree", TREE_SOURCE, str(recovered))
    options = ("--expected-manifest", str(manifest), "--progress-file", str(progress))

    inside = ("--progress-file", str(recovered / "progress.json"))
    code, output = cli(*command, *options, *inside)
    assert code == 1 and "outside" in json.loads(output)["error"]
    assert not recovered.exists()
    code, output = cli(*command, *options, "--expected-id", "stale")
    assert code == 1 and "ID changed" in json.loads(output)["error"]
    assert json.loads(progress.read_text())["operation"] == "failed"
    code, output = cli(*command, *options)
    assert code == 0 and json.loads(output)["verified"]
    value = json.loads(progress.read_text())
    assert value["operation"] == "completed"
    assert value["completed_files"] == value["total_files"] == 2
    assert value["completed_bytes"] == value["total_bytes"] == 11
    assert value["last_progress_at"] <= value["updated_at"]


@pytest.fixture
def scripted(drive: ModuleType, tmp_path: Path) -> Callable[[str], Any]:
    """Build a backend whose rclone runs the given Python statements."""

    def build(body: str) -> Any:
        executable, config = tmp_path / "rclone", tmp_path / "rclone.conf"
        config.touch()
        executable.write_text(
            f"#!{sys.executable}\nimport json, sys, time\n"
            f"assert sys.argv[1:3] == ['--config', {str(config)!r}]\n{body}\n"
        )
        executable.chmod(0o700)
        backend_type: Any = drive.RcloneBackend
        return backend_type(
            remote_root="gdrive:tennis_lab",
            executable=str(executable),
            config_path=config,
            timeout=5,
        )

    return build


def test_streamed_checksum_covers_all_content(scripted: Callable[[str], Any]) -> None:
    backend = scripted("sys.stdout.buffer.write(b'tennis' * 200000)")
    expected = hashlib.sha256(b"tennis" * 200000).hexdigest()
    assert backend.sha256("gdrive:tennis_lab/content") == expected


@pytest.mark.parametrize("operation", ["sha256", "read"])
def test_reading_never_accepts_the_output_of_a_failed_process(
    drive: ModuleType, scripted: Callable[[str], Any], operation: str
) -> None:
    backend = scripted(
        "sys.stdout.write('partial'); sys.stderr.write('stream failed'); sys.exit(9)"
    )
    with pytest.raises(drive.DriveToolError, match="stream failed"):
        getattr(backend, operation)("gdrive:tennis_lab/failure")


@pytest.mark.parametrize("operation", ["sha256", "read", "run", "transfer"])
def test_every_rclone_process_is_stopped_at_the_time_limit(
    drive: ModuleType, scripted: Callable[[str], Any], operation: str
) -> None:
    backend = scripted("time.sleep(30)")
    backend.timeout = 1
    started = time.monotonic()
    is_command = operation in ("run", "transfer")
    argument: Any = ["copy"] if is_command else "gdrive:tennis_lab/slow"
    with pytest.raises(drive.DriveToolError, match="timed out"):
        getattr(backend, operation)(argument)
    assert 1 <= time.monotonic() - started < 10


def test_transfer_reports_statistics_and_names_the_failure(
    drive: ModuleType,
    scripted: Callable[[str], Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = scripted(
        "stats = {'bytes': 7_000_000, 'totalBytes': 9_000_000}\n"
        "assert '--use-json-log' in sys.argv\n"
        "for value in ({'stats': stats}, {'level': 'error', 'msg': 'no such folder'}):\n"
        "    print(json.dumps(value), file=sys.stderr, flush=True)\n"
        "sys.exit(9 if sys.argv[4] == 'failure' else 0)\n"
    )
    observed: list[dict[str, Any]] = []
    backend.transfer(["copy", "success"], observed.append)
    assert [stats["bytes"] for stats in observed] == [7_000_000]
    with pytest.raises(drive.DriveToolError, match="copy failed: no such folder$"):
        backend.transfer(["copy", "failure"])
    # A transfer of less than a minute stays quiet, so 2>&1 keeps valid JSON.
    capsys.readouterr()
    backend.transfer(["copy", "success"])
    assert capsys.readouterr().err == "no such folder\n"
