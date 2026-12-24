"""Failure boundaries for the Drive skill without access to a real remote."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.support.tennis_drive import TREE_SOURCE, MemoryDrive, Node
from tests.support.tennis_drive import backend as backend
from tests.support.tennis_drive import cli as cli
from tests.support.tennis_drive import drive as drive
from tests.support.tennis_drive import memory as memory

Cli = Callable[..., tuple[int, str]]
RUN = "outputs/task/run"
RUN_FILES = {
    "run.json": b"{}",
    "stdout.log": b"one\ntwo\nthree\n",
    "checkpoints/round-1/checkpoint.json": b"1",
    "checkpoints/round-2/checkpoint.json": b"2",
    "checkpoints/round-2/state.pt": b"weights",
}


@pytest.fixture
def run_files(memory: MemoryDrive) -> dict[str, bytes]:
    for name, content in RUN_FILES.items():
        memory.put(f"{RUN}/{name}", content)
    return dict(RUN_FILES)


def _local(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def _sha256(files: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


# --- following a path -------------------------------------------------------


def test_a_path_of_any_depth_is_followed_in_one_process_and_addressed_by_id(
    backend: Any, memory: MemoryDrive, run_files: dict[str, bytes]
) -> None:
    folder = memory.folder(f"{RUN}/checkpoints/round-2")
    found = backend.locate(f"{RUN}/checkpoints/round-2/state.pt")
    assert len(memory.commands) == 1
    assert found.location == f"gdrive,root_folder_id={folder.id}:state.pt"
    missing = backend.locate(f"{RUN}/checkpoints/round-2/new/file.bin")
    assert missing.entry is None
    assert missing.location == f"gdrive,root_folder_id={folder.id}:new/file.bin"


@pytest.mark.parametrize("level", [".", "outputs", RUN, f"{RUN}/run.json"])
@pytest.mark.parametrize("twin_is_file", [True, False])
def test_same_named_entries_are_refused_at_every_level_with_their_ids(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    level: str,
    twin_is_file: bool,
) -> None:
    entry, _ = memory._find(f"gdrive:tennis_lab/{level}")
    parent = next(n for n in [memory.top, *memory.nodes()] if entry in n.children)
    twin = memory.add(parent, entry.name, b"other" if twin_is_file else None)
    with pytest.raises(drive.DriveToolError, match="Ambiguous") as error:
        backend.locate(f"{RUN}/run.json")
    assert entry.id in str(error.value) and twin.id in str(error.value)


def test_same_named_files_in_a_folder_are_named_with_the_way_out(
    drive: ModuleType, backend: Any, memory: MemoryDrive, run_files: dict[str, bytes]
) -> None:
    folder = memory.folder(RUN)
    entry = next(node for node in folder.children if node.name == "run.json")
    twin = memory.add(folder, "run.json", b"other")
    with pytest.raises(drive.DriveToolError, match="Ambiguous") as error:
        backend.tree(backend.locate(RUN))
    assert entry.id in str(error.value) and twin.id in str(error.value)
    assert "browser" in error.value.details["next_step"]


def test_a_file_on_the_way_is_not_reported_as_a_missing_path(
    drive: ModuleType, backend: Any, run_files: dict[str, bytes]
) -> None:
    with pytest.raises(drive.DriveToolError, match="not a directory.*run.json"):
        backend.locate(f"{RUN}/run.json/child")


@pytest.mark.parametrize(
    "path", ["../data", "/data", "data/../../x", "x:y", "x\\y", "x\ny"]
)
def test_root_escape_rejected(drive: ModuleType, backend: Any, path: str) -> None:
    with pytest.raises(drive.DriveToolError, match="Unsafe"):
        backend.locate(path)


@pytest.mark.parametrize("name", ["../data", "/data", "data/../../x", "a\\b"])
def test_listed_names_cannot_escape_the_destination(
    drive: ModuleType, backend: Any, memory: MemoryDrive, tmp_path: Path, name: str
) -> None:
    memory.add(memory.folder("data"), name, b"escaped")
    with pytest.raises(drive.DriveToolError, match="Unsafe name"):
        drive.download(backend, "data", str(tmp_path / "out"))
    assert not list(tmp_path.glob("**/escaped"))


def test_a_missing_path_shows_what_exists_there(
    cli: Cli, memory: MemoryDrive, run_files: dict[str, bytes]
) -> None:
    code, output = cli("cat", f"{RUN}/runs.json")
    failure = json.loads(output)
    assert code == 1 and failure["ok"] is False
    assert failure["error"] == f"Drive path does not exist: {RUN}/runs.json"
    assert failure["existing_folder"] == RUN
    assert failure["names_there"] == ["run.json", "checkpoints/", "stdout.log"]


# --- downloading ------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 259])
def test_download_starts_a_fixed_number_of_processes(
    drive: ModuleType, backend: Any, memory: MemoryDrive, tmp_path: Path, count: int
) -> None:
    files = {f"domain/{index:03d}.png": bytes([index % 256]) for index in range(count)}
    for name, content in files.items():
        memory.put(f"{RUN}/{name}", content)
    receipt = drive.download(backend, RUN, str(tmp_path / "out"))
    assert [command[0] for command in memory.commands] == ["lsjson", "lsjson", "copy"]
    assert _local(tmp_path / "out") == files
    assert receipt["verified"] is True
    assert (receipt["total_files"], receipt["transferred_files"]) == (count, count)


@pytest.mark.parametrize(
    ("patterns", "expected"),
    [
        (["run.json"], {"run.json"}),
        (["/run.json", "round-2/checkpoint.json"], {"run.json", "2/checkpoint"}),
        (["checkpoint.json"], {"1/checkpoint", "2/checkpoint"}),
        (["checkpoints/*/state.pt"], {"2/state"}),
        (["round-2/"], {"2/checkpoint", "2/state"}),
    ],
)
def test_include_selects_names_trailing_paths_globs_and_folders(
    drive: ModuleType,
    backend: Any,
    run_files: dict[str, bytes],
    tmp_path: Path,
    patterns: list[str],
    expected: set[str],
) -> None:
    short = {
        "checkpoints/round-1/checkpoint.json": "1/checkpoint",
        "checkpoints/round-2/checkpoint.json": "2/checkpoint",
        "checkpoints/round-2/state.pt": "2/state",
    }
    drive.download(backend, RUN, str(tmp_path / "out"), include=patterns)
    assert {short.get(name, name) for name in _local(tmp_path / "out")} == expected


def test_include_refuses_a_name_that_selects_nothing(
    drive: ModuleType, backend: Any, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    with pytest.raises(drive.DriveToolError, match="metrics.json matches no file"):
        drive.download(
            backend, RUN, str(tmp_path / "out"), include=["run.json", "metrics.json"]
        )
    assert not list(tmp_path.glob("*out*"))


def test_download_keeps_local_files_unless_overwrite_is_given(
    drive: ModuleType, backend: Any, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    drive.download(backend, RUN, str(out))
    (out / "run.json").write_bytes(b"mine")
    with pytest.raises(drive.DriveToolError, match="different content: run.json"):
        drive.download(backend, RUN, str(out))
    assert (out / "run.json").read_bytes() == b"mine"

    (out / "notes.txt").write_bytes(b"notes")
    receipt = drive.download(backend, RUN, str(out), overwrite=True)
    assert receipt["transferred_files"] == 1
    assert _local(out) == {**run_files, "notes.txt": b"notes"}
    with pytest.raises(drive.DriveToolError, match="only local: notes.txt"):
        drive.download(backend, RUN, str(out))


def test_interrupted_download_continues_and_never_shows_a_partial_destination(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    memory.stop_after = 2
    with pytest.raises(KeyboardInterrupt):
        drive.download(backend, RUN, str(out))
    assert not out.exists()
    waiting = tmp_path / ".out.drive-download"
    assert len(_local(waiting)) == 2

    # A name that has since left the Drive folder must not reach the destination.
    (waiting / "stale.bin").write_bytes(b"stale")
    # Only the three missing files may be written; a fourth would interrupt again.
    memory.stop_after = 3
    drive.download(backend, RUN, str(out))
    assert _local(out) == run_files
    assert not waiting.exists()


def test_file_replaced_during_the_transfer_is_fetched_as_drive_lists_it_afterwards(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
) -> None:
    changes = iter([b"four\n", None, None])

    def job_writes_log() -> None:
        if (content := next(changes)) is not None:
            memory.put(f"{RUN}/stdout.log", content)

    memory.before_copy = job_writes_log
    drive.download(backend, RUN, str(tmp_path / "out"))
    assert (tmp_path / "out/stdout.log").read_bytes() == b"four\n"


@pytest.mark.parametrize("single", [True, False])
def test_damaged_bytes_are_neither_published_nor_reused(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
    single: bool,
) -> None:
    memory.damaged = {"run.json"}
    source = f"{RUN}/run.json" if single else RUN
    out = tmp_path / "out"
    with pytest.raises(drive.DriveToolError, match="differs from Drive.*run.json"):
        drive.download(backend, source, str(out))
    assert not out.exists()
    assert not list(tmp_path.glob("**/run.json"))
    memory.damaged = set()
    drive.download(backend, source, str(out))
    assert (out if single else out / "run.json").read_bytes() == b"{}"


def test_two_downloads_never_share_one_waiting_folder(
    drive: ModuleType, backend: Any, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    waiting = tmp_path / ".out.drive-download"
    waiting.mkdir()
    descriptor = os.open(waiting, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        with pytest.raises(drive.DriveToolError, match="still running"):
            drive.download(backend, RUN, str(tmp_path / "out"))
    finally:
        os.close(descriptor)
    assert waiting.exists() and not (tmp_path / "out").exists()


def test_file_without_a_drive_hash_is_refused_before_the_transfer(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = memory._list

    def without_hash(arguments: list[str]) -> list[dict[str, Any]]:
        return [
            {**entry, "Hashes": {}} if entry["Name"] == "run.json" else entry
            for entry in listing(arguments)
        ]

    monkeypatch.setattr(memory, "_list", without_hash)
    with pytest.raises(drive.DriveToolError, match="cannot be verified: run.json"):
        drive.download(backend, RUN, str(tmp_path / "out"))
    assert not any(command[0] == "copy" for command in memory.commands)


# --- uploading --------------------------------------------------------------


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "logs").mkdir(parents=True)
    (source / "empty").mkdir()
    (source / "model.bin").write_bytes(b"weights")
    (source / "logs/train.log").write_bytes(b"log")
    return source


def test_upload_continues_but_never_replaces_or_merges_without_overwrite(
    drive: ModuleType, backend: Any, memory: MemoryDrive, tmp_path: Path
) -> None:
    source = _source(tmp_path)
    memory.put("staging/run/model.bin", b"weights")
    receipt = drive.upload(backend, str(source), "staging/run")
    assert receipt["verified"] is True and receipt["transferred_files"] == 1
    assert receipt["id"] == memory.folder("staging/run").id
    assert memory.files("staging/run") == _local(source)
    assert memory.folder("staging/run").named("empty") is not None

    memory.commands.clear()
    assert drive.upload(backend, str(source), "staging/run")["transferred_files"] == 0
    assert all(command[0] == "lsjson" for command in memory.commands)

    memory.put("staging/run/other.txt", b"other")
    with pytest.raises(drive.DriveToolError, match="only on Drive: other.txt"):
        drive.upload(backend, str(source), "staging/run")
    (source / "model.bin").write_bytes(b"trained")
    with pytest.raises(drive.DriveToolError, match="different content: model.bin"):
        drive.upload(backend, str(source), "staging/run")
    assert memory.files("staging/run")["model.bin"] == b"weights"

    drive.upload(backend, str(source), "staging/run", overwrite=True)
    assert memory.files("staging/run") == {**_local(source), "other.txt": b"other"}


@pytest.mark.parametrize("single", [True, False])
def test_an_upload_that_arrived_damaged_is_never_reported_as_done(
    drive: ModuleType, backend: Any, memory: MemoryDrive, tmp_path: Path, single: bool
) -> None:
    source = _source(tmp_path)
    memory.damaged = {"model.bin"}
    with pytest.raises(drive.DriveToolError, match="differs from the source"):
        drive.upload(backend, str(source / "model.bin" if single else source), "new")


@pytest.mark.parametrize("command", ["download", "upload"])
@pytest.mark.parametrize("folder_on_drive", [True, False])
def test_overwrite_never_puts_a_file_in_the_place_of_a_folder(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    tmp_path: Path,
    command: str,
    folder_on_drive: bool,
) -> None:
    inside, outside = {"a": b"1", "x/y": b"2"}, {"a": b"3", "x": b"4"}
    if not folder_on_drive:
        inside, outside = outside, inside
    local = tmp_path / "local"
    for name, content in inside.items():
        memory.put(f"data/v1/{name}", content)
    for name, content in outside.items():
        (local / name).parent.mkdir(parents=True, exist_ok=True)
        (local / name).write_bytes(content)
    ends = (str(local), "data/v1") if command == "upload" else ("data/v1", str(local))
    with pytest.raises(drive.DriveToolError, match="other: x\\."):
        getattr(drive, command)(backend, *ends, overwrite=True)
    assert _local(local) == outside and memory.files("data/v1") == inside


def test_upload_reports_a_same_named_folder_another_client_created_meanwhile(
    drive: ModuleType, backend: Any, memory: MemoryDrive, tmp_path: Path
) -> None:
    staging = memory.folder("staging")
    memory.after_copy = lambda: staging.children.append(Node("twin", "run"))
    with pytest.raises(drive.DriveToolError, match="Ambiguous"):
        drive.upload(backend, str(_source(tmp_path)), "staging/run")


def test_a_long_transfer_shows_its_pace_or_that_nothing_arrives(
    drive: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    core = drive.RcloneBackend.transfer.__globals__
    clock = iter([0, 59, 60, 120, 180])
    monkeypatch.setitem(core, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    show = core["ProgressLines"]()
    for megabytes in (59, 60, 60, 180):
        show({"bytes": megabytes * 1_000_000, "totalBytes": 300_000_000})
    assert capsys.readouterr().err.splitlines() == [
        "# 60.0MB of 300.0MB, 1.0MB/s, about 5 min left",
        "# 60.0MB of 300.0MB, no data in the last minute; trying again by itself",
        "# 180.0MB of 300.0MB, 2.0MB/s, about 2 min left",
    ]


def test_only_reading_gives_up_on_a_silent_connection(
    cli: Cli, memory: MemoryDrive, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    cli("download", RUN, str(tmp_path / "out"))
    assert {command[0] for command in memory.commands} == {"lsjson", "copy"}
    assert all("--timeout" in command for command in memory.commands)
    memory.commands.clear()
    # Repeating an unanswered write could create a second copy.
    for arguments in (
        ("upload", str(tmp_path / "out"), "new"),
        ("mkdir", "empty"),
        ("trash", "new", "--recursive"),
    ):
        assert cli(*arguments)[0] == 0
    writing = [command for command in memory.commands if command[0] != "lsjson"]
    names = [command[0] for command in writing]
    assert names == ["copy", "mkdir", "listremotes", "purge"]
    assert not any("--timeout" in command for command in writing)


@pytest.mark.parametrize("command", ["download", "upload"])
def test_dry_run_reports_the_work_without_doing_it(
    cli: Cli,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
    command: str,
) -> None:
    paths = {
        "download": (RUN, str(tmp_path / "out")),
        "upload": (str(_source(tmp_path)), "staging/run"),
    }
    code, output = cli(command, *paths[command], "--dry-run")
    receipt = json.loads(output)
    assert (code, receipt["status"], receipt["verified"]) == (0, "planned", False)
    assert receipt["to_transfer_files"] == {"download": 5, "upload": 2}[command]
    assert not (tmp_path / "out").exists()
    assert all(entry[0] == "lsjson" for entry in memory.commands)


@pytest.mark.parametrize(
    ("arguments", "suggestion"),
    [
        (["download", f"{RUN}/run.json", "{tmp}"], "use {tmp}/run.json"),
        (["upload", "{tmp}/local.bin", "outputs/task"], "use outputs/task/local.bin"),
    ],
)
def test_a_file_sent_to_a_folder_names_the_path_to_use(
    cli: Cli,
    run_files: dict[str, bytes],
    tmp_path: Path,
    arguments: list[str],
    suggestion: str,
) -> None:
    (tmp_path / "local.bin").write_bytes(b"local")
    code, output = cli(*(value.format(tmp=tmp_path) for value in arguments))
    assert code == 1
    assert suggestion.format(tmp=tmp_path) in json.loads(output)["error"]


# --- closed folders with an expected manifest -------------------------------


@pytest.fixture
def closed(memory: MemoryDrive) -> dict[str, bytes]:
    files = {"evaluation.json": b"report", "domain/sample.png": b"image"}
    for name, content in files.items():
        memory.put(f"{TREE_SOURCE}/{name}", content)
    return files


def test_closed_tree_reports_progress_and_verified_bytes(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    closed: dict[str, bytes],
    tmp_path: Path,
) -> None:
    progress: list[dict[str, Any]] = []
    destination = tmp_path / "recovered"
    receipt = drive.download_tree(
        backend,
        TREE_SOURCE,
        destination,
        expected_files=_sha256(closed),
        progress=lambda **fields: progress.append(fields),
    )
    # Two lookups, two recursive listings, one copy; none of them per file.
    operations = [command[0] for command in memory.commands]
    assert (operations.count("lsjson"), operations.count("copy")) == (4, 1)
    assert _local(destination) == closed
    assert receipt["verified"] is True and receipt["reused"] is False
    assert (receipt["total_files"], receipt["total_bytes"]) == (2, 11)
    assert {event["completed_files"] for event in progress} == {0, 1, 2}
    assert progress[-1]["operation"] == "completed"
    assert progress[-1]["completed_bytes"] == 11

    memory.commands.clear()
    assert drive.download_tree(backend, TREE_SOURCE, destination)["reused"] is True
    assert not any(command[0] == "copy" for command in memory.commands)
    (destination / "domain/sample.png").write_bytes(b"other")
    with pytest.raises(drive.DriveToolError, match="existing destination differs"):
        drive.download_tree(backend, TREE_SOURCE, destination)
    assert (destination / "domain/sample.png").read_bytes() == b"other"


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("duplicate file", "Ambiguous"),
        ("duplicate folder", "Ambiguous"),
        ("missing", "missing: evaluation.json"),
        ("extra", "extra: extra"),
        ("other content", "does not match the expected manifest"),
        ("damaged transfer", "differs from Drive.*domain/sample.png"),
        ("changed meanwhile", "changed during"),
    ],
)
def test_closed_tree_refuses_ambiguous_changed_and_damaged_content(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    closed: dict[str, bytes],
    tmp_path: Path,
    fault: str,
    message: str,
) -> None:
    expected = _sha256(closed)
    root = memory.folder(TREE_SOURCE)
    if fault == "duplicate file":
        memory.add(root, "evaluation.json", b"report")
    elif fault == "duplicate folder":
        memory.add(root, "domain")
    elif fault == "missing":
        root.children = [n for n in root.children if n.name != "evaluation.json"]
    elif fault == "extra":
        memory.add(root, "extra", b"")
    elif fault == "other content":
        memory.put(f"{TREE_SOURCE}/domain/sample.png", b"other")
    elif fault == "damaged transfer":
        memory.damaged = {"domain/sample.png"}
    else:

        def replace_with_same_content() -> None:
            root.children[0].id = "replacement"

        memory.before_copy = replace_with_same_content
    destination = tmp_path / "recovered"
    with pytest.raises(drive.DriveToolError, match=message):
        drive.download_tree(backend, TREE_SOURCE, destination, expected_files=expected)
    assert not destination.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("unregistered", "No pinned manifest for Drive path"),
        ("other sidecar", "sidecar SHA-256 does not match"),
        ("no sidecar", "does not exist: .*files.json"),
    ],
)
def test_only_the_pinned_sidecar_supplies_the_expected_manifest(
    drive: ModuleType,
    backend: Any,
    memory: MemoryDrive,
    tmp_path: Path,
    change: str,
    message: str,
) -> None:
    manifest = json.dumps({"schema_version": 1, "files": {"a": "0" * 64}}).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"schema_version": 1, "manifests": {"data/v1": digest}}))
    memory.put("data/v1/a", b"a")
    sidecar = memory.put("data/v1.files.json", manifest)
    assert drive.read_pinned_manifest(backend, "data/v1", pins) == (
        {"a": "0" * 64},
        digest,
    )
    if change == "other sidecar":
        sidecar.content = manifest.replace(b"0", b"1")
    elif change == "no sidecar":
        memory.folder("data").children.remove(sidecar)
    source = "data/v2" if change == "unregistered" else "data/v1"
    with pytest.raises(drive.DriveToolError, match=message):
        drive.read_pinned_manifest(backend, source, pins)


# --- reading ----------------------------------------------------------------


def test_list_and_search_print_lines_that_can_be_used_as_they_are(
    cli: Cli, memory: MemoryDrive, run_files: dict[str, bytes]
) -> None:
    code, output = cli("list", RUN)
    assert code == 0
    assert [line.split() for line in output.splitlines()] == [
        ["-", "2026-12-14T12:01Z", "checkpoints/"],
        ["2B", "2026-12-14T12:01Z", "run.json"],
        ["14B", "2026-12-14T12:01Z", "stdout.log"],
    ]
    code, output = cli("search", "ROUND-2/check", "*.pt", "--path", "outputs")
    assert [line.split()[-1] for line in output.splitlines()] == [
        f"{RUN}/checkpoints/round-2/checkpoint.json",
        f"{RUN}/checkpoints/round-2/state.pt",
    ]
    assert cli("search", "nothing")[1].startswith("# no match among ")

    output = cli("list", RUN, "--recursive", "--limit", "2")[1]
    assert output.splitlines()[-1].startswith("# 6 more of 8;")
    listing = json.loads(cli("list", RUN, "--limit", "2", "--json")[1])
    assert (listing["total"], listing["truncated"]) == (3, True)
    assert listing["entries"][1]["path"] == f"{RUN}/run.json"
    assert listing["entries"][1]["size_bytes"] == 2

    twin = memory.add(memory.folder(RUN), "run.json", b"twin")
    assert f"[same name, id={twin.id}]" in cli("list", RUN)[1]


def test_cat_prints_exact_content_and_bounds_what_it_reads(
    cli: Cli,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
) -> None:
    def printed(*arguments: str) -> str:
        code, output = cli("cat", *arguments)
        assert code == 0
        return output

    assert printed(f"{RUN}/run.json") == "{}"
    assert printed(f"{RUN}/run.json", f"{RUN}/stdout.log", "--tail", "1") == (
        f"==> {RUN}/run.json <==\n{{}}\n\n==> {RUN}/stdout.log <==\nthree\n"
    )
    assert printed(f"{RUN}/stdout.log", "--head", "2") == "one\ntwo\n"

    memory.put(f"{RUN}/large.log", b"0123456789abcde\n" * 70_000)
    assert printed(f"{RUN}/large.log", "--tail", "1") == "0123456789abcde\n"
    assert memory.commands[-1][2:] == ["--tail", str(1024 * 1024)]

    memory.put(f"{RUN}/weights.pt", b"PK\0\1")
    code, output = cli("cat", f"{RUN}/weights.pt")
    assert code == 1 and "not text" in json.loads(output)["error"]


@pytest.mark.parametrize(
    ("path", "message"), [("large.log", "Use --tail N"), ("checkpoints", "folder")]
)
def test_cat_refuses_before_reading_what_it_should_not_print(
    cli: Cli,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    path: str,
    message: str,
) -> None:
    memory.put(f"{RUN}/large.log", b"x" * (1024 * 1024 + 1))
    code, output = cli("cat", f"{RUN}/{path}")
    assert code == 1 and message in json.loads(output)["error"]
    assert not any(command[0] == "cat" for command in memory.commands)


# --- command line and configuration -----------------------------------------


@pytest.mark.parametrize(
    ("arguments", "command", "problem"),
    [
        (["download", "--path", "a", "--dest", "b"], "download", "--path --dest"),
        (["list", "--path", "staging"], "list", "--path"),
        (["download", "a"], "download", "LOCAL_PATH"),
        (["ls"], "", "invalid choice: 'ls'"),
        ([], "", "COMMAND"),
    ],
)
def test_recorded_mistakes_are_answered_with_the_right_usage(
    drive: ModuleType,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    command: str,
    problem: str,
) -> None:
    assert drive.main(arguments) == 2
    failure = json.loads(capsys.readouterr().out)
    assert failure["ok"] is False
    assert problem in failure["error"]
    assert failure["usage"].startswith(f"drive.py {command}".strip())


@pytest.mark.parametrize(
    ("option", "environment", "expected"),
    [
        ("option.conf", "environment.conf", "option.conf"),
        (None, "environment.conf", "environment.conf"),
        (None, None, ".config/tennis-lab/rclone-drive.conf"),
        ("missing.conf", "environment.conf", None),
        (None, "missing.conf", None),
    ],
)
def test_configuration_choice_is_explicit_and_never_falls_through(
    drive: ModuleType,
    memory: MemoryDrive,
    backend: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    option: str | None,
    environment: str | None,
    expected: str | None,
) -> None:
    for name in (
        "option.conf",
        "environment.conf",
        ".config/tennis-lab/rclone-drive.conf",
        ".config/rclone/rclone.conf",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
    monkeypatch.setenv("RCLONE_BIN", backend.executable)
    if environment is not None:
        monkeypatch.setenv("RCLONE_CONFIG", str(tmp_path / environment))
    arguments = ["inspect", ".", "--metadata-only"]
    if option is not None:
        arguments.extend(("--rclone-config", str(tmp_path / option)))
    code = drive.main(arguments)
    result = json.loads(capsys.readouterr().out)
    if expected is None:
        assert code == 1 and "configuration file does not exist" in result["error"]
        assert result["rclone_config"] == str(tmp_path / "missing.conf")
        assert not memory.commands
    else:
        assert code == 0 and result["rclone_config"] == str(tmp_path / expected)


def test_the_global_rclone_configuration_is_never_used(
    drive: ModuleType,
    memory: MemoryDrive,
    backend: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    (tmp_path / ".config/rclone").mkdir(parents=True)
    (tmp_path / ".config/rclone/rclone.conf").touch()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
    assert drive.main(["list"]) == 1
    assert "rclone-drive.conf" in json.loads(capsys.readouterr().out)["error"]
    assert not memory.commands


# --- management -------------------------------------------------------------


@pytest.mark.parametrize("path", [".", "", "./"])
@pytest.mark.parametrize("command", ["mkdir", "trash"])
def test_management_cannot_target_project_root(
    cli: Cli, memory: MemoryDrive, command: str, path: str
) -> None:
    code, output = cli(command, path)
    assert code == 1 and "project root" in json.loads(output)["error"]
    assert not memory.commands


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["copy", RUN, "outputs/other"], "never merge or overwrite"),
        (["move", "outputs", RUN], "inside source"),
        (["move", RUN, RUN], "differ from"),
        (["copy", "outputs/missing", "outputs/new"], "does not exist"),
        (["copy", RUN, "outputs/new", "--expected-id", "old"], "ID changed"),
        (["mkdir", f"{RUN}/run.json"], "existing file"),
    ],
)
def test_reorganizing_refuses_conflicts_before_changing_anything(
    cli: Cli,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    arguments: list[str],
    message: str,
) -> None:
    memory.put("outputs/other/file", b"other")
    code, output = cli(*arguments)
    assert code == 1 and message in json.loads(output)["error"]
    assert all(command[0] == "lsjson" for command in memory.commands)


def test_trash_needs_the_exact_target_and_always_uses_the_drive_trash(
    cli: Cli, memory: MemoryDrive, run_files: dict[str, bytes]
) -> None:
    folder = memory.folder(RUN)

    def refused(*arguments: str) -> str:
        code, output = cli("trash", RUN, *arguments)
        assert code == 1 and memory.files(RUN) == run_files
        error: str = json.loads(output)["error"]
        return error

    assert "--recursive" in refused()
    assert "ID changed" in refused("--recursive", "--expected-id", "old")
    assert cli("trash", RUN, "--recursive", "--dry-run")[0] == 0
    assert memory.files(RUN) == run_files

    code, output = cli("trash", RUN, "--recursive", "--expected-id", folder.id)
    receipt = json.loads(output)
    assert (code, receipt["status"], receipt["permanent"]) == (0, "trashed", False)
    assert [
        "purge",
        f"gdrive:tennis_lab/{RUN}",
        "--drive-use-trash=true",
    ] in memory.commands
    assert memory.folder("outputs/task").named("run") is None


def test_trash_refuses_a_remote_that_is_not_drive_itself(
    cli: Cli,
    memory: MemoryDrive,
    run_files: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = memory.execute
    monkeypatch.setattr(
        memory,
        "execute",
        lambda arguments, progress=None: (
            "gdrive: crypt\nother: drive\n"
            if arguments[0] == "listremotes"
            else execute(arguments, progress)
        ),
    )
    code, output = cli("trash", f"{RUN}/run.json")
    assert code == 1 and "direct Google Drive" in json.loads(output)["error"]
    assert memory.files(RUN) == run_files


def test_size_without_hash_does_not_prove_content(drive: ModuleType) -> None:
    item = drive.Item
    before = {"a": item(False, 12, {"md5": "abcd"})}
    same_content = drive.management.same_content
    assert same_content(before, {"a": item(False, 12, {"md5": "abcd"}, id="new")})
    assert not same_content(before, {"a": item(False, 12, {})})
    assert not same_content({"a": item(False, 12)}, {"a": item(False, 12)})
    assert not same_content(before, {"a": item(False, 12, {"md5": "efgh"})})
