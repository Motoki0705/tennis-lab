"""Start the Drive CLI the way a user does, against a Drive behind real sockets.

These tests cover what an account in memory cannot: the command as a process, its
connections, large content, and signals. Refusals are covered by the unit tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.support.google_drive import FakeDrive
from tests.support.tennis_drive import SCRIPTS

AWKWARD = "we[ird] {a}*? 'q'"


class DriveCli:
    """Start the documented entry point the way a user does."""

    def __init__(self, folder: Path, drive: FakeDrive, origin: str) -> None:
        self.drive = drive
        self.config = drive.login(folder, origin)
        self.environment = {
            **{name: os.environ[name] for name in ("PATH", "HOME")},
            "RCLONE_CONFIG": str(self.config),
        }

    def start(self, *arguments: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [str(SCRIPTS / "drive.py"), *arguments],
            env=self.environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def text(self, *arguments: str, expected: int = 0) -> str:
        with self.start(*arguments) as process:
            output, errors = process.communicate(timeout=30)
        assert process.returncode == expected, output + errors
        assert not errors  # so that 2>&1 keeps valid JSON
        return output

    def __call__(self, *arguments: str, expected: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.text(*arguments, expected=expected))
        assert payload["schema_version"] == 1
        assert payload["rclone_config"] == str(self.config)
        return payload


@pytest.fixture
def cli(tmp_path: Path) -> Iterator[DriveCli]:
    drive = FakeDrive()
    with drive.serve() as origin:
        yield DriveCli(tmp_path, drive, origin)


def _write(folder: Path, files: dict[str, bytes]) -> Path:
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    return folder


def _files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_folder_goes_to_drive_and_back_with_awkward_names(
    cli: DriveCli, tmp_path: Path
) -> None:
    files = {
        f"{AWKWARD}/f (1)+x.txt": b"tennis\n",
        "run:01/checkpoint:epoch=1.bin": os.urandom(700_000),
        "コート/結果.json": b"{}",
    }
    source = _write(tmp_path / "source", files)
    (source / "empty").mkdir()
    # Similar neighbours must not be taken for the requested folder.
    cli.drive.put("data/fixture-v10/other", b"1")
    cli.drive.put("data/fixture/other", b"2")
    uploaded = cli("upload", str(source), "data/fixture-v1")
    assert uploaded["verified"] is True and uploaded["transferred_files"] == 3
    assert cli.drive.files("data/fixture-v1") == files
    assert cli.drive.at("data/fixture-v1/empty") is not None

    listed = cli.text("list", f"data/fixture-v1/{AWKWARD}")
    assert listed.split(maxsplit=2)[2] == "f (1)+x.txt\n"
    assert cli.text("cat", "data/fixture-v1/コート/結果.json") == "{}"
    assert cli("inspect", "data/fixture-v1")["file_count"] == 3
    found = cli("inspect", f"data/fixture-v1/{AWKWARD}/f (1)+x.txt")
    assert found["hashes"]["md5"] == hashlib.md5(b"tennis\n").hexdigest()
    assert set(found["hashes"]) == {"md5", "sha1", "sha256"} and found["mime_type"]

    recovered = tmp_path / "recovered"
    assert cli("download", "data/fixture-v1", str(recovered))["verified"] is True
    assert _files(recovered) == files and (recovered / "empty").is_dir()
    assert cli("verify", str(recovered), "data/fixture-v1")["matches"] is True
    (recovered / "extra").touch()
    (recovered / "run:01/checkpoint:epoch=1.bin").write_bytes(b"corrupt")
    difference = cli("verify", str(recovered), "data/fixture-v1", expected=3)
    assert difference["changed"] == ["run:01/checkpoint:epoch=1.bin"]
    assert difference["missing_on_drive"] == ["extra"]


def test_selected_files_arrive_together_and_only_differences_move_again(
    cli: DriveCli, tmp_path: Path
) -> None:
    for name in ("run.json", "ck/1/state.json", "ck/2/state.json", f"{AWKWARD}.json"):
        cli.drive.put(f"outputs/task/run/{name}", b"{}")
    cli.drive.put("outputs/task/run/ck/2/weights.bin", b"w" * 100)
    out = tmp_path / "out"
    command = ("download", "outputs/task/run", str(out), "--include", "*.json")
    assert cli(*command)["transferred_files"] == 4
    assert "ck/2/weights.bin" not in _files(out)
    cli.drive.put("outputs/task/run/run.json", b"{1}")
    assert cli(*command, "--overwrite")["transferred_files"] == 1
    assert (out / "run.json").read_bytes() == b"{1}"


def test_single_file_is_replaced_on_drive_only_on_request(
    cli: DriveCli, tmp_path: Path
) -> None:
    source = tmp_path / "weights.bin"
    source.write_bytes(b"w" * 100)
    command = ("upload", str(source), "staging/new/weights.bin")
    assert cli(*command)["verified"] is True
    # The same size and a restored time must not hide different bytes.
    times = source.stat()
    source.write_bytes(b"v" * 100)
    os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert "differs" in cli(*command, expected=1)["error"]
    assert cli.drive.files("staging/new") == {"weights.bin": b"w" * 100}
    assert cli(*command, "--overwrite")["transferred_files"] == 1
    assert cli.drive.files("staging/new") == {"weights.bin": b"v" * 100}


def test_closed_tree_is_checked_against_its_pinned_sidecar(
    cli: DriveCli, tmp_path: Path
) -> None:
    unit = "data/example-v1"
    cli.drive.put(f"{unit}/run:01/result.json", b"original")
    cli.drive.folder(f"{unit}/empty")
    files = {"run:01/result.json": hashlib.sha256(b"original").hexdigest()}
    manifest = json.dumps({"schema_version": 1, "files": files}).encode()
    cli.drive.put(f"{unit}.files.json", manifest)
    digest = hashlib.sha256(manifest).hexdigest()
    pins = tmp_path / "manifest-pins.json"
    pins.write_text(json.dumps({"schema_version": 1, "manifests": {unit: digest}}))
    recovered = tmp_path / "recovered"
    progress = tmp_path / "progress.json"
    options = ("--manifest-pins", str(pins), "--progress-file", str(progress))

    receipt = cli("download-tree", unit, str(recovered), *options)
    assert receipt["verified"] is True and receipt["reused"] is False
    assert receipt["expected_manifest_sha256"] == digest
    assert (receipt["source"], receipt["total_files"]) == (unit, 1)
    assert _files(recovered) == {"run:01/result.json": b"original"}
    assert (recovered / "empty").is_dir()
    assert json.loads(progress.read_text())["completed_bytes"] == 8
    assert cli("download-tree", unit, str(recovered), *options)["reused"] is True

    cli.drive.put(f"{unit}/run:01/result.json", b"changed!")
    rejected = tmp_path / "rejected"
    failure = cli("download-tree", unit, str(rejected), *options, expected=1)
    assert "does not match the expected manifest" in failure["error"]
    assert not rejected.exists()
    assert json.loads(progress.read_text())["operation"] == "failed"


@pytest.mark.parametrize("ended_by", [signal.SIGTERM, signal.SIGINT])
def test_an_interrupted_download_ends_at_once_and_continues_later(
    cli: DriveCli, tmp_path: Path, ended_by: signal.Signals
) -> None:
    large = os.urandom(3_000_000)
    cli.drive.put("run/small.json", b"{}")
    cli.drive.put("run/large.bin", large)
    cli.drive.fail("alt=media .*bytes=0-2999999", "stalled", after=1_000_000)
    out, waiting = tmp_path / "out", tmp_path / ".out.drive-download"
    with cli.start("download", "run", str(out)) as process:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            kept = _files(waiting) if waiting.is_dir() else {}
            if kept.get("small.json") and len(kept.get("large.bin", b"")) > 900_000:
                break
            time.sleep(0.02)
        process.send_signal(ended_by)
        output, errors = process.communicate(timeout=10)
    assert process.returncode == 130, output + errors
    assert "Interrupted" in json.loads(output)["error"]
    assert not out.exists()

    before = len(cli.drive.asked("alt=media"))
    assert cli("download", "run", str(out))["total_files"] == 2
    assert _files(out) == {"small.json": b"{}", "large.bin": large}
    assert not waiting.exists()
    [again] = cli.drive.asked("alt=media")[before:]
    assert int(again.split("bytes=")[1].split("-")[0]) > 900_000
