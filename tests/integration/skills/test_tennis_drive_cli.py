"""Run the CLI with the real rclone against an isolated local alias.

These tests cover what an in-memory Drive cannot: rclone's filters, hashes,
copies, and process handling. Refusals are covered by the unit tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_drive import SCRIPTS
from tests.support.tennis_drive import drive as drive

pytestmark = pytest.mark.system_deps
AWKWARD = "we[ird] {a}*? 'q'"


class DriveCli:
    """Start the documented entry point the way a user does."""

    def __init__(self, folder: Path, rclone: str) -> None:
        self.project = folder / "remote/tennis_lab"
        self.project.mkdir(parents=True)
        self.config = folder / "rclone.conf"
        self.config.write_text(f"[test]\ntype = alias\nremote = {folder}/remote\n")
        self.environment = {
            **os.environ,
            "RCLONE_CONFIG": str(self.config),
            "RCLONE_BIN": rclone,
            "TENNIS_LAB_DRIVE_REMOTE": "test:tennis_lab",
        }

    def start(self, *arguments: str, **environment: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [str(SCRIPTS / "drive.py"), *arguments],
            env={**self.environment, **environment},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def text(self, *arguments: str, expected: int = 0) -> str:
        with self.start(*arguments) as process:
            output, errors = process.communicate(timeout=30)
        assert process.returncode == expected, output + errors
        return output

    def __call__(self, *arguments: str, expected: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.text(*arguments, expected=expected))
        assert payload["schema_version"] == 1
        assert payload["rclone_config"] == str(self.config)
        return payload


@pytest.fixture
def cli(tmp_path: Path) -> DriveCli:
    rclone = shutil.which("rclone")
    if rclone is None:
        raise pytest.skip.Exception("rclone executable required")
    return DriveCli(tmp_path, rclone)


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
        "run:01/checkpoint:epoch=1.bin": b"weights",
    }
    source = _write(tmp_path / "source", files)
    (source / "empty").mkdir()
    # Similar neighbours must not be taken for the requested folder.
    _write(cli.project, {"data/fixture-v10/other": b"1", "data/fixture/other": b"2"})
    uploaded = cli("upload", str(source), "data/fixture-v1")
    assert uploaded["verified"] is True and uploaded["transferred_files"] == 2
    assert _files(cli.project / "data/fixture-v1") == files
    assert (cli.project / "data/fixture-v1/empty").is_dir()

    listed = cli.text("list", f"data/fixture-v1/{AWKWARD}")
    assert listed.split(maxsplit=2)[2] == "f (1)+x.txt\n"
    assert cli("inspect", "data/fixture-v1")["file_count"] == 2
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
    run = cli.project / "outputs/task/run"
    _write(run, {"run.json": b"{}", "ck/1/state.json": b"1", "ck/2/state.json": b"2"})
    _write(run, {"ck/2/weights.bin": b"w" * 100, f"{AWKWARD}.json": b"3"})
    out = tmp_path / "out"
    command = ("download", "outputs/task/run", str(out), "--include", "*.json")
    assert cli(*command)["transferred_files"] == 4
    assert "ck/2/weights.bin" not in _files(out)
    (run / "run.json").write_bytes(b"{1}")
    assert cli(*command, "--overwrite")["transferred_files"] == 1
    assert (out / "run.json").read_bytes() == b"{1}"


def test_single_file_is_replaced_on_drive_only_on_request(
    cli: DriveCli, tmp_path: Path
) -> None:
    source = tmp_path / "weights.bin"
    stored = cli.project / "staging/new/weights.bin"
    source.write_bytes(b"w" * 100)
    command = ("upload", str(source), "staging/new/weights.bin")
    assert cli(*command)["verified"] is True
    # The same size and a restored time must not hide different bytes.
    times = source.stat()
    source.write_bytes(b"v" * 100)
    os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert "differs" in cli(*command, expected=1)["error"]
    assert stored.read_bytes() == b"w" * 100
    assert cli(*command, "--overwrite")["transferred_files"] == 1
    assert stored.read_bytes() == b"v" * 100


def test_copy_and_move_keep_the_content(cli: DriveCli) -> None:
    files = {"run:01/a.bin": b"a", "b.bin": b"b"}
    _write(cli.project / "data/v1", files)
    assert cli("copy", "data/v1", "staging/copy")["verified"] is True
    assert _files(cli.project / "data/v1") == files
    assert cli("move", "staging/copy", "staging/moved")["verified"] is True
    assert not (cli.project / "staging/copy").exists()
    assert _files(cli.project / "staging/moved") == files
    assert cli("move", "staging/moved/b.bin", "staging/c.bin")["verified"] is True
    assert _files(cli.project / "staging") == {
        "moved/run:01/a.bin": b"a",
        "c.bin": b"b",
    }


def test_mkdir_repeats_and_inventory_records_hashes_once(
    cli: DriveCli, tmp_path: Path
) -> None:
    _write(cli.project / "staging/new", {"b.bin": b"b"})
    for _ in range(2):
        assert cli("mkdir", "staging/new/deep/er")["status"] == "completed"
    assert (cli.project / "staging/new/deep/er").is_dir()
    output = tmp_path / "inventory.json"
    assert cli("inventory", "staging", "--output", str(output))["entries"] == 4
    recorded = output.read_bytes()
    entries = {item["path"]: item for item in json.loads(recorded)["entries"]}
    digest = hashlib.sha256(b"b").hexdigest()
    assert entries["new/b.bin"]["hashes"]["sha256"] == digest
    assert "exists" in cli("inventory", "--output", str(output), expected=1)["error"]
    assert output.read_bytes() == recorded


def test_closed_tree_is_checked_against_its_pinned_sidecar(
    cli: DriveCli, tmp_path: Path
) -> None:
    unit = "data/example-v1"
    payload = cli.project / unit / "run:01/result.json"
    _write(payload.parent, {payload.name: b"original"})
    (cli.project / unit / "empty").mkdir()

    files = {"run:01/result.json": hashlib.sha256(b"original").hexdigest()}
    manifest = json.dumps({"schema_version": 1, "files": files}).encode()
    (cli.project / f"{unit}.files.json").write_bytes(manifest)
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

    payload.write_bytes(b"changed!")
    rejected = tmp_path / "rejected"
    failure = cli("download-tree", unit, str(rejected), *options, expected=1)
    assert "does not match the expected manifest" in failure["error"]
    assert not rejected.exists()
    assert json.loads(progress.read_text())["operation"] == "failed"


def test_verify_can_stream_files_without_a_remote_hash(
    cli: DriveCli,
    drive: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    content = bytes(range(256)) * 8192
    local = tmp_path / "weights.bin"
    local.write_bytes(content)
    (cli.project / "weights.bin").write_bytes(content)
    entries = drive.RcloneBackend.entries

    def without_hashes(self: Any, *args: Any, **options: Any) -> list[dict[str, Any]]:
        return [{**item, "Hashes": {}} for item in entries(self, *args, **options)]

    monkeypatch.setattr(drive.RcloneBackend, "entries", without_hashes)
    for name in ("RCLONE_CONFIG", "TENNIS_LAB_DRIVE_REMOTE"):
        monkeypatch.setenv(name, cli.environment[name])

    def verify(*options: str) -> tuple[int, dict[str, Any]]:
        code = drive.main(["verify", str(local), "weights.bin", *options])
        return code, json.loads(capsys.readouterr().out)

    code, result = verify()
    assert code == 3 and result["unverifiable"] == ["."]
    code, result = verify("--download")
    assert code == 0 and result["matches"] is True
    local.write_bytes(b"x" * len(content))
    code, result = verify("--download")
    assert code == 3 and result["changed"] == ["."]


def test_cat_reads_only_the_end_of_a_large_file(cli: DriveCli) -> None:
    _write(cli.project, {"large.log": b"x" * 99 + b"\n"})
    with (cli.project / "large.log").open("ab") as stream:
        stream.write((b"0123456789abcde\n" * 70_000) + b"last line\n")
    assert cli.text("cat", "large.log", "--tail", "1") == "last line\n"
    assert cli.text("cat", "large.log", "--head", "1") == "x" * 99 + "\n"
    assert "Use --tail N" in cli("cat", "large.log", expected=1)["error"]


def test_terminated_download_stops_rclone_and_continues_later(
    cli: DriveCli, tmp_path: Path
) -> None:
    _write(cli.project / "run", {"small.json": b"{}", "large.bin": b"w" * 3_000_000})
    out, waiting = tmp_path / "out", tmp_path / ".out.drive-download"
    with cli.start("download", "run", str(out), RCLONE_BWLIMIT="100k") as process:
        deadline = time.monotonic() + 20
        while not (waiting / "small.json").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (waiting / "small.json").exists()
        process.send_signal(signal.SIGTERM)
        # communicate() returns only once no child holds stdout or stderr open.
        output, _ = process.communicate(timeout=10)
    assert process.returncode == 130
    assert "Interrupted" in json.loads(output)["error"]
    assert not out.exists()
    assert cli("download", "run", str(out))["total_files"] == 2
    assert _files(out) == {"small.json": b"{}", "large.bin": b"w" * 3_000_000}
    assert not waiting.exists()


CONTENT = b"0123456789abcdef" * 200_000


@pytest.fixture
def silent_server() -> Iterator[tuple[str, list[str]]]:
    """Serve one file; the first answer stops half way without an error."""
    requested: list[str] = []
    ended = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self) -> None:
            self.reply(b"")

        def do_GET(self) -> None:
            if self.path.endswith("/"):
                page = b'<a href="big.bin">big.bin</a>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            first = int((self.headers["Range"] or "bytes=0-")[6:].split("-")[0])
            requested.append(f"from {first}")
            if len(requested) > 1:
                self.reply(CONTENT[first:], first)
                return
            self.reply(CONTENT[first : len(CONTENT) // 2], first)
            self.wfile.flush()
            ended.wait(60)

        def reply(self, body: bytes, first: int = 0) -> None:
            self.send_response(206 if first else 200)
            self.send_header("Content-Length", str(len(CONTENT) - first))
            if first:
                last, size = len(CONTENT) - 1, len(CONTENT)
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *arguments: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}", requested
        ended.set()
        server.shutdown()


def test_a_silent_connection_neither_blocks_nor_restarts_a_download(
    drive: ModuleType,
    cli: DriveCli,
    silent_server: tuple[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    url, requested = silent_server
    cli.config.write_text(f"[test]\ntype = http\nurl = {url}\n")
    backend = drive.RcloneBackend(
        remote_root="test:tennis_lab",
        executable=cli.environment["RCLONE_BIN"],
        config_path=cli.config,
        timeout=30,
    )
    core = drive.RcloneBackend.copy.__globals__
    assert core["READING_ARGUMENTS"] == ("--timeout", "60s")
    monkeypatch.setitem(core, "READING_ARGUMENTS", ("--timeout", "2s"))
    backend.copy("test:big.bin", str(tmp_path / "out"))
    assert (tmp_path / "out/big.bin").read_bytes() == CONTENT
    assert requested == ["from 0", f"from {len(CONTENT) // 2}"]

    requested.clear()
    # rclone 1.60 gives up on a silent read, and 1.76 continues where it stopped.
    # Neither may return only the first half.
    try:
        content = backend.read("test:big.bin")
    except drive.DriveToolError as error:
        assert "timeout" in str(error)
    else:
        assert content == CONTENT
        assert requested == ["from 0", f"from {len(CONTENT) // 2}"]
