from __future__ import annotations

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_drive import TREE_SOURCE
from tests.support.tennis_drive import backend as backend
from tests.support.tennis_drive import modules as modules
from tests.support.tennis_drive import recording_tree_backend as recording_tree_backend


def test_tree_cli_publishes_local_progress_and_refuses_stale_id(
    recording_tree_backend: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drive = importlib.import_module("drive")
    backend = recording_tree_backend
    monkeypatch.setattr(drive, "RcloneBackend", lambda **kwargs: backend)
    progress = tmp_path / "progress.json"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "files": {
                    name: hashlib.sha256(content).hexdigest()
                    for name, content in backend.files.items()
                },
            }
        )
    )
    args = [
        "--rclone-config",
        str(backend.config_path),
        "download-tree",
        TREE_SOURCE,
        str(tmp_path / "recovered"),
        "--expected-manifest",
        str(manifest),
        "--progress-file",
        str(progress),
    ]
    assert (
        drive.main(
            [*args, "--progress-file", str(tmp_path / "recovered/progress.json")]
        )
        == 1
    )
    assert "outside" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "recovered").exists()
    assert drive.main([*args, "--expected-id", "stale"]) == 1
    assert "ID changed" in json.loads(capsys.readouterr().out)["error"]
    assert json.loads(progress.read_text())["operation"] == "failed"
    assert drive.main(args) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    value = json.loads(progress.read_text())
    assert value["operation"] == "completed"
    assert value["completed_files"] == value["total_files"] == 2
    assert value["completed_bytes"] == value["total_bytes"] == 11
    assert value["last_progress_at"] <= value["updated_at"]


@pytest.fixture
def streaming_backend(backend: Any, tmp_path: Path) -> Any:
    executable = tmp_path / "rclone-stream"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, time\n"
        "if sys.argv[1] != '--config' or not pathlib.Path(sys.argv[2]).is_file():\n"
        "    sys.exit(10)\n"
        "if sys.argv[3] != 'cat':\n"
        "    sys.exit(11)\n"
        "if sys.argv[4].endswith('/timeout'):\n"
        "    time.sleep(30)\n"
        "if sys.argv[4].endswith('/failure'):\n"
        "    sys.stderr.write('fixture stream failed')\n"
        "    sys.exit(9)\n"
        "sys.stdout.buffer.write(b'tennis' * 200000)\n"
    )
    executable.chmod(0o700)
    backend.executable = str(executable)
    backend.timeout = 5
    return backend


def test_streaming_remote_checksum_reads_all_content(
    modules: tuple[ModuleType, ModuleType], streaming_backend: Any
) -> None:
    core, _ = modules
    assert (
        core._sha256_remote(streaming_backend, "gdrive:tennis_lab/content")
        == hashlib.sha256(b"tennis" * 200000).hexdigest()
    )


def test_streaming_remote_checksum_rejects_nonzero_exit(
    modules: tuple[ModuleType, ModuleType], streaming_backend: Any
) -> None:
    core, _ = modules
    with pytest.raises(core.DriveToolError, match="fixture stream failed"):
        core._sha256_remote(streaming_backend, "gdrive:tennis_lab/failure")


def test_streaming_remote_checksum_kills_on_timeout(
    modules: tuple[ModuleType, ModuleType], streaming_backend: Any
) -> None:
    core, _ = modules
    streaming_backend.timeout = 1
    started = time.monotonic()
    with pytest.raises(core.DriveToolError, match="timed out"):
        core._sha256_remote(streaming_backend, "gdrive:tennis_lab/timeout")
    assert streaming_backend.timeout <= time.monotonic() - started < 10


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
def test_transfer_stats_use_the_same_process_and_keep_failure_boundaries(
    modules: tuple[ModuleType, ModuleType],
    backend: Any,
    tmp_path: Path,
    outcome: str,
) -> None:
    core, _ = modules
    executable = tmp_path / "rclone-stats"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, time\n"
        "assert '--use-json-log' in sys.argv\n"
        "sys.stderr.write(json.dumps({'stats': {'transfers': 1, 'bytes': 7}}) + '\\n')\n"
        "sys.stderr.flush()\n"
        "if sys.argv[4] == 'timeout': time.sleep(30)\n"
        "if sys.argv[4] == 'failure':\n"
        "    sys.stderr.write('injected transfer failure\\n')\n"
        "    sys.exit(9)\n"
    )
    executable.chmod(0o700)
    backend.executable = str(executable)
    backend.timeout = 1
    observations: list[dict[str, Any]] = []
    if outcome == "success":
        result = backend.run(["copy", outcome], progress=observations.append)
        assert result.returncode == 0
    else:
        with pytest.raises(core.DriveToolError, match="transfer failure|timed out"):
            backend.run(["copy", outcome], progress=observations.append)
    assert observations == [{"transfers": 1, "bytes": 7}]
