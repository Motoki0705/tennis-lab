"""Failure boundaries for the Drive skill without access to a real remote."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.support.google_drive import FakeDrive
from tests.support.google_drive import account as account
from tests.support.tennis_drive import TREE_SOURCE
from tests.support.tennis_drive import backend as backend
from tests.support.tennis_drive import cli as cli
from tests.support.tennis_drive import drive as drive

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
def run_files(account: FakeDrive) -> dict[str, bytes]:
    for name, content in RUN_FILES.items():
        account.put(f"{RUN}/{name}", content)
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


def test_a_path_leads_to_its_entry_or_to_the_deepest_existing_folder(
    backend: Any, account: FakeDrive, run_files: dict[str, bytes]
) -> None:
    folder, state = account.at(f"{RUN}/checkpoints"), account.at(f"{RUN}/run.json")
    assert folder is not None and state is not None
    found, inside, missing, root = backend.locate_all(
        [f"{RUN}/run.json", f"{RUN}/checkpoints", f"{RUN}/checkpoints/new/file", "."]
    )
    assert (found.entry.id, found.folder_path, str(found.below_folder)) == (
        state.id,
        RUN,
        "run.json",
    )
    assert (inside.entry.id, inside.folder.id, str(inside.below_folder)) == (
        folder.id,
        folder.id,
        ".",
    )
    assert (missing.exists, missing.folder.id, str(missing.below_folder)) == (
        False,
        folder.id,
        "new/file",
    )
    assert (root.entry.id, root.folder_path) == (account.top.id, ".")
    # One request for each level from My Drive down, however many paths there are.
    assert len(account.asked("in parents")) == 6


@pytest.mark.parametrize("level", [".", "outputs", RUN, f"{RUN}/run.json"])
@pytest.mark.parametrize("twin_is_file", [True, False])
def test_same_named_entries_are_refused_at_every_level_with_their_ids(
    drive: ModuleType,
    backend: Any,
    account: FakeDrive,
    run_files: dict[str, bytes],
    level: str,
    twin_is_file: bool,
) -> None:
    entry = account.at(level)
    assert entry is not None
    twin = account.add(entry.parent, entry.name, b"other" if twin_is_file else None)
    with pytest.raises(drive.DriveError, match="Ambiguous") as error:
        backend.locate(f"{RUN}/run.json")
    assert entry.id in str(error.value) and twin.id in str(error.value)


def test_same_named_files_in_a_folder_are_named_with_the_way_out(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    twin = account.add(account.folder(RUN), "run.json", b"other")
    code, output = cli("download", RUN, str(tmp_path / "out"))
    failure = json.loads(output)
    assert code == 1 and f"Ambiguous Drive path {RUN}/run.json" in failure["error"]
    assert twin.id in failure["error"] and "browser" in failure["next_step"]


def test_a_file_on_the_way_is_not_reported_as_a_missing_path(
    drive: ModuleType, backend: Any, run_files: dict[str, bytes]
) -> None:
    with pytest.raises(drive.DriveError, match="not a directory.*run.json"):
        backend.locate(f"{RUN}/run.json/child")


@pytest.mark.parametrize(
    "path", ["../data", "/data", "data/../../x", "x:y", "x\\y", "x\ny"]
)
def test_root_escape_rejected(drive: ModuleType, backend: Any, path: str) -> None:
    with pytest.raises(drive.DriveError, match="Unsafe"):
        backend.locate(path)


@pytest.mark.parametrize("name", ["../data", "/data", "data/../../x", "a\\b"])
def test_listed_names_cannot_escape_the_destination(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path, name: str
) -> None:
    account.add(account.folder("data"), name, b"escaped")
    with pytest.raises(drive.DriveError, match="Unsafe name"):
        drive.download(backend, "data", str(tmp_path / "out"))
    assert not list(tmp_path.glob("**/escaped"))


@pytest.mark.parametrize("project", ["missing", "a file"])
def test_a_project_folder_that_is_not_there_is_named(
    cli: Cli, account: FakeDrive, project: str
) -> None:
    if project == "missing":
        account.top.name = "renamed"
        problem = "project root does not exist: gdrive:tennis_lab"
    else:
        account.top.content = b""
        problem = "not a directory: gdrive:tennis_lab"
    code, output = cli("list")
    assert code == 1 and problem in json.loads(output)["error"]


def test_a_missing_path_shows_what_exists_there(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes]
) -> None:
    code, output = cli("cat", f"{RUN}/runs.json")
    failure = json.loads(output)
    assert code == 1 and failure["ok"] is False
    assert failure["error"] == f"Drive path does not exist: {RUN}/runs.json"
    assert failure["existing_folder"] == RUN
    assert failure["names_there"] == ["run.json", "checkpoints/", "stdout.log"]


# --- downloading ------------------------------------------------------------


def test_a_folder_is_downloaded_with_everything_in_it(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path
) -> None:
    files = {f"domain/{index:03d}.png": bytes([index % 256]) for index in range(259)}
    for name, content in files.items():
        account.put(f"{RUN}/{name}", content)
    account.folder(f"{RUN}/empty")
    receipt = drive.download(backend, RUN, str(tmp_path / "out"))
    assert _local(tmp_path / "out") == files
    assert (tmp_path / "out/empty").is_dir()
    assert receipt["verified"] is True
    assert (receipt["total_files"], receipt["transferred_files"]) == (259, 259)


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
    with pytest.raises(drive.DriveError, match="metrics.json matches no file"):
        drive.download(
            backend, RUN, str(tmp_path / "out"), include=["run.json", "metrics.json"]
        )
    assert not list(tmp_path.glob("*out*"))


def test_a_download_that_got_nothing_leaves_nothing_behind(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    account.fail("alt=media", 403, reason="cannotDownloadFile", times=100)
    code, output = cli("download", RUN, str(tmp_path / "out"))
    assert code == 1 and "partial_download" not in json.loads(output)
    assert not list(tmp_path.glob("*out*"))


def test_download_keeps_local_files_unless_overwrite_is_given(
    drive: ModuleType, backend: Any, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    drive.download(backend, RUN, str(out))
    (out / "run.json").write_bytes(b"mine")
    with pytest.raises(drive.DriveError, match="different content: run.json"):
        drive.download(backend, RUN, str(out))
    assert (out / "run.json").read_bytes() == b"mine"

    (out / "notes.txt").write_bytes(b"notes")
    receipt = drive.download(backend, RUN, str(out), overwrite=True)
    assert receipt["transferred_files"] == 1
    assert _local(out) == {**run_files, "notes.txt": b"notes"}
    with pytest.raises(drive.DriveError, match="only local: notes.txt"):
        drive.download(backend, RUN, str(out))


def test_a_failed_download_continues_and_never_shows_a_partial_destination(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    out, waiting = tmp_path / "out", tmp_path / ".out.drive-download"
    state = account.at(f"{RUN}/checkpoints/round-2/state.pt")
    assert state is not None
    # A file that fails is listed and fetched once more before the command gives up.
    account.fail(f"/{state.id}.alt=media", 403, reason="cannotDownloadFile", times=2)
    code, output = cli("download", RUN, str(out))
    failure = json.loads(output)
    assert code == 1 and "state.pt: " in failure["error"]
    assert failure["partial_download"] == str(waiting)
    assert not out.exists()
    assert {name for name, data in _local(waiting).items() if data} == {
        name for name in run_files if not name.endswith("state.pt")
    }

    # A name that has since left the Drive folder must not reach the destination.
    (waiting / "stale.bin").write_bytes(b"stale")
    account.requests.clear()
    assert cli("download", RUN, str(out))[0] == 0
    assert len(account.asked("alt=media")) == 1
    assert _local(out) == run_files
    assert not waiting.exists()


def test_file_replaced_during_the_transfer_is_fetched_as_drive_lists_it_afterwards(
    drive: ModuleType,
    backend: Any,
    account: FakeDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
) -> None:
    log = f"{RUN}/stdout.log"
    account.before("alt=media", lambda: account.put(log, b"four\n"))
    drive.download(backend, RUN, str(tmp_path / "out"))
    assert (tmp_path / "out/stdout.log").read_bytes() == b"four\n"


@pytest.mark.parametrize("single", [True, False])
def test_damaged_bytes_are_neither_published_nor_reused(
    drive: ModuleType,
    backend: Any,
    account: FakeDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
    single: bool,
) -> None:
    source = f"{RUN}/run.json" if single else RUN
    out, node = tmp_path / "out", account.at(f"{RUN}/run.json")
    assert node is not None
    account.fail(f"/{node.id}.alt=media", "damaged", times=2)
    with pytest.raises(drive.DriveError, match="run.json: The content differs"):
        drive.download(backend, source, str(out))
    assert not out.exists()
    assert not any(path.read_bytes() for path in tmp_path.glob("**/run.json"))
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
        with pytest.raises(drive.DriveError, match="still running"):
            drive.download(backend, RUN, str(tmp_path / "out"))
    finally:
        os.close(descriptor)
    assert waiting.exists() and not (tmp_path / "out").exists()


def test_a_google_document_is_refused_before_the_transfer(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    notes = account.add(account.folder(RUN), "Notes")
    notes.kind = "application/vnd.google-apps.document"
    for arguments in (("download", RUN, str(tmp_path / "out")), ("copy", RUN, "new")):
        code, output = cli(*arguments)
        assert code == 1 and "not files: Notes" in json.loads(output)["error"]
    assert "Google document" in json.loads(cli("cat", f"{RUN}/Notes")[1])["error"]
    assert not account.asked("alt=media") and not account.changes


# --- uploading --------------------------------------------------------------


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "logs").mkdir(parents=True)
    (source / "empty").mkdir()
    (source / "model.bin").write_bytes(b"weights")
    (source / "logs/train.log").write_bytes(b"log")
    return source


def test_upload_continues_but_never_replaces_or_merges_without_overwrite(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path
) -> None:
    source = _source(tmp_path)
    model = account.put("staging/run/model.bin", b"weights")
    receipt = drive.upload(backend, str(source), "staging/run")
    assert receipt["verified"] is True and receipt["transferred_files"] == 1
    assert receipt["id"] == account.folder("staging/run").id
    assert account.tree("staging/run") == {
        **_local(source),
        **{"logs": None, "empty": None},
    }

    account.requests.clear()
    assert drive.upload(backend, str(source), "staging/run")["transferred_files"] == 0
    assert not account.changes

    account.put("staging/run/other.txt", b"other")
    with pytest.raises(drive.DriveError, match="only on Drive: other.txt"):
        drive.upload(backend, str(source), "staging/run")
    (source / "model.bin").write_bytes(b"trained")
    with pytest.raises(drive.DriveError, match="different content: model.bin"):
        drive.upload(backend, str(source), "staging/run")
    assert account.files("staging/run")["model.bin"] == b"weights"

    drive.upload(backend, str(source), "staging/run", overwrite=True)
    assert account.files("staging/run") == {**_local(source), "other.txt": b"other"}
    assert account.at("staging/run/model.bin") is model


def test_an_upload_creates_the_folders_above_and_an_empty_folder_too(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path
) -> None:
    source = _source(tmp_path)
    drive.upload(backend, str(source / "model.bin"), "a/b/weights.bin")
    receipt = drive.upload(backend, str(source / "empty"), "a/c/empty")
    assert account.tree() == {
        **{"a": None, "a/b": None, "a/b/weights.bin": b"weights"},
        **{"a/c": None, "a/c/empty": None},
    }
    assert receipt["id"] == account.folder("a/c/empty").id


@pytest.mark.parametrize("single", [True, False])
def test_an_upload_that_arrived_damaged_is_never_reported_as_done(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path, single: bool
) -> None:
    source = _source(tmp_path)
    account.fail("^PUT /session", "damaged")
    with pytest.raises(drive.DriveError, match="stored other content than was sent"):
        drive.upload(backend, str(source / "model.bin" if single else source), "new")


def test_a_local_change_during_the_upload_is_noticed(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path
) -> None:
    source = _source(tmp_path)

    def change() -> None:
        (source / "model.bin").write_bytes(b"changed")

    after_the_upload = partial(account.before, "in parents", change)
    account.before("^PUT /session", after_the_upload)
    with pytest.raises(drive.DriveError, match="differs from the source.*model.bin"):
        drive.upload(backend, str(source), "new")


def test_an_upload_never_replaces_a_google_document(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path
) -> None:
    document = account.add(account.folder("new"), "model.bin")
    document.kind = "application/vnd.google-apps.document"
    with pytest.raises(drive.DriveError, match="without content hashes.*model.bin"):
        drive.upload(backend, str(_source(tmp_path)), "new", overwrite=True)
    assert not account.changes


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("command", ["download", "upload"])
@pytest.mark.parametrize("folder_on_drive", [True, False])
def test_overwrite_never_puts_a_file_in_the_place_of_a_folder(
    drive: ModuleType,
    backend: Any,
    account: FakeDrive,
    tmp_path: Path,
    command: str,
    folder_on_drive: bool,
    dry_run: bool,
) -> None:
    inside, outside = {"a": b"1", "x/y": b"2"}, {"a": b"3", "x": b"4"}
    if not folder_on_drive:
        inside, outside = outside, inside
    local = tmp_path / "local"
    for name, content in inside.items():
        account.put(f"data/v1/{name}", content)
    for name, content in outside.items():
        (local / name).parent.mkdir(parents=True, exist_ok=True)
        (local / name).write_bytes(content)
    ends = (str(local), "data/v1") if command == "upload" else ("data/v1", str(local))
    with pytest.raises(drive.DriveError, match="other: x\\."):
        getattr(drive, command)(backend, *ends, overwrite=True, dry_run=dry_run)
    assert _local(local) == outside and account.files("data/v1") == inside


def test_upload_reports_a_same_named_folder_another_client_created_meanwhile(
    drive: ModuleType, backend: Any, account: FakeDrive, tmp_path: Path
) -> None:
    staging = account.folder("staging")
    account.before("^PUT /session", lambda: account.add(staging, "run"))
    with pytest.raises(drive.DriveError, match="Ambiguous"):
        drive.upload(backend, str(_source(tmp_path)), "staging/run")


def test_a_long_transfer_shows_its_pace_or_that_nothing_arrives(
    drive: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    core = drive.DriveBackend.locate.__globals__
    clock = iter([0, 59, 60, 120, 180])
    monkeypatch.setitem(core, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    show = core["ProgressLines"]()
    for megabytes in (59, 60, 60, 180):
        show({"bytes": megabytes * 1_000_000, "total_bytes": 300_000_000})
    assert capsys.readouterr().err.splitlines() == [
        "# 60.0MB of 300.0MB, 1.0MB/s, about 5 min left",
        "# 60.0MB of 300.0MB, no data in the last minute; trying again by itself",
        "# 180.0MB of 300.0MB, 2.0MB/s, about 2 min left",
    ]


@pytest.mark.parametrize("command", ["copy", "move", "mkdir", "trash"])
def test_a_planned_change_changes_nothing(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], command: str
) -> None:
    paths = {"mkdir": ["staging/new"], "trash": [f"{RUN}/run.json"]}
    code, output = cli(command, *paths.get(command, [RUN, "staging/new"]), "--dry-run")
    assert (code, json.loads(output)["status"]) == (0, "planned")
    assert not account.changes


@pytest.mark.parametrize("command", ["download", "upload"])
def test_dry_run_reports_the_work_without_doing_it(
    cli: Cli,
    account: FakeDrive,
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
    assert not account.changes and not account.asked("alt=media")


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


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["download", RUN, "{tmp}/file"], "destination is an existing file"),
        (["download", RUN, "{tmp}/link"], "cannot be symbolic links"),
        (["download", f"{RUN}/run.json", "{tmp}/a", "--include", "x"], "--include"),
        (["download-tree", f"{RUN}/run.json", "{tmp}/a"], "existing Drive directory"),
        (["upload", "{tmp}/file", "."], "root cannot be overwritten"),
        (["upload", "{tmp}/link", "staging/a"], "cannot be symbolic links"),
        (["upload", "{tmp}/absent", "staging/a"], "does not exist: {tmp}/absent"),
        (["upload", "/dev/null", "staging/a"], "Only regular files"),
        (["search", "a", "--path", f"{RUN}/run.json"], "must be a Drive folder"),
    ],
)
def test_a_path_that_cannot_work_is_refused_before_any_transfer(
    cli: Cli,
    account: FakeDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
    arguments: list[str],
    message: str,
) -> None:
    (tmp_path / "file").touch()
    (tmp_path / "link").symlink_to(tmp_path / "file")
    before = sorted(tmp_path.iterdir())
    code, output = cli(*(value.format(tmp=tmp_path) for value in arguments))
    assert code == 1
    assert message.format(tmp=tmp_path) in json.loads(output)["error"]
    assert not account.changes and not account.asked("alt=media")
    assert sorted(tmp_path.iterdir()) == before


# --- comparing --------------------------------------------------------------


@pytest.mark.parametrize(
    ("local", "found"),
    [
        ({"a": b"1", "x/y": b"2"}, {}),
        ({"a": b"3", "x/y": b"2"}, {"changed": ["a"]}),
        ({"a": b"1", "x": b"2"}, {"changed": ["x"], "extra_on_drive": ["x/y"]}),
        (
            {"a/b": b"1", "x/y": b"2"},
            {"changed": ["a"], "missing_on_drive": ["a/b"]},
        ),
        ({"a": b"1"}, {"extra_on_drive": ["x", "x/y"]}),
        ({"a": b"1", "x/y": b"2", "z": b""}, {"missing_on_drive": ["z"]}),
        ({"a": b"1", "x/y": b"2", "document": b""}, {"unverifiable": ["document"]}),
        (None, {"changed": ["."]}),
    ],
)
def test_verify_names_every_difference(
    cli: Cli,
    account: FakeDrive,
    tmp_path: Path,
    local: dict[str, bytes] | None,
    found: dict[str, list[str]],
) -> None:
    account.put("data/v1/a", b"1")
    account.put("data/v1/x/y", b"2")
    folder = tmp_path / "local"
    if local is None:
        folder.write_bytes(b"a file")
    for name, content in (local or {}).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    if "unverifiable" in found:
        document = account.add(account.folder("data/v1"), "document")
        document.kind = "application/vnd.google-apps.document"
    code, output = cli("verify", str(folder), "data/v1")
    result = json.loads(output)
    assert (code, result["matches"]) == ((3, False) if found else (0, True))
    names = ("changed", "missing_on_drive", "extra_on_drive", "unverifiable")
    assert {name: result[name] for name in names if result[name]} == found


# --- closed folders with an expected manifest -------------------------------


@pytest.fixture
def closed(account: FakeDrive) -> dict[str, bytes]:
    files = {"evaluation.json": b"report", "domain/sample.png": b"image"}
    for name, content in files.items():
        account.put(f"{TREE_SOURCE}/{name}", content)
    return files


def test_closed_tree_reports_progress_and_verified_bytes(
    drive: ModuleType,
    backend: Any,
    account: FakeDrive,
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
    assert _local(destination) == closed
    assert receipt["verified"] is True and receipt["reused"] is False
    assert (receipt["total_files"], receipt["total_bytes"]) == (2, 11)
    assert {event["completed_files"] for event in progress} == {0, 1, 2}
    assert progress[-1]["operation"] == "completed"
    assert progress[-1]["completed_bytes"] == 11

    account.requests.clear()
    assert drive.download_tree(backend, TREE_SOURCE, destination)["reused"] is True
    assert not account.asked("alt=media")
    (destination / "domain/sample.png").write_bytes(b"other")
    with pytest.raises(drive.DriveError, match="existing destination differs"):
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
        ("damaged transfer", "domain/sample.png: The content differs"),
        ("changed meanwhile", "changed during"),
    ],
)
def test_closed_tree_refuses_ambiguous_changed_and_damaged_content(
    drive: ModuleType,
    backend: Any,
    account: FakeDrive,
    closed: dict[str, bytes],
    tmp_path: Path,
    fault: str,
    message: str,
) -> None:
    expected = _sha256(closed)
    root = account.folder(TREE_SOURCE)
    report, image = (account.at(f"{TREE_SOURCE}/{name}") for name in closed)
    assert report is not None and image is not None
    if fault == "duplicate file":
        account.add(root, "evaluation.json", b"report")
    elif fault == "duplicate folder":
        account.add(root, "domain")
    elif fault == "missing":
        account.trash(report)
    elif fault == "extra":
        account.add(root, "extra", b"")
    elif fault == "other content":
        image.content = b"other"
    elif fault == "damaged transfer":
        account.fail(f"/{image.id}.alt=media", "damaged")
    else:

        def replace_with_same_content() -> None:
            account.trash(report)
            account.add(root, report.name, report.content)

        account.before("alt=media", replace_with_same_content)
    destination = tmp_path / "recovered"
    with pytest.raises(drive.DriveError, match=message):
        drive.download_tree(backend, TREE_SOURCE, destination, expected_files=expected)
    assert not destination.exists()


def test_tree_cli_publishes_local_progress_and_refuses_stale_id(
    cli: Cli, closed: dict[str, bytes], tmp_path: Path
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "files": _sha256(closed)}))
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
    account: FakeDrive,
    tmp_path: Path,
    change: str,
    message: str,
) -> None:
    manifest = json.dumps({"schema_version": 1, "files": {"a": "0" * 64}}).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"schema_version": 1, "manifests": {"data/v1": digest}}))
    account.put("data/v1/a", b"a")
    sidecar = account.put("data/v1.files.json", manifest)
    assert drive.read_pinned_manifest(backend, "data/v1", pins) == (
        {"a": "0" * 64},
        digest,
    )
    if change == "other sidecar":
        sidecar.content = manifest.replace(b"0", b"1")
    elif change == "no sidecar":
        account.trash(sidecar)
    source = "data/v2" if change == "unregistered" else "data/v1"
    with pytest.raises(drive.DriveError, match=message):
        drive.read_pinned_manifest(backend, source, pins)


# --- reading ----------------------------------------------------------------


def test_list_and_search_print_lines_that_can_be_used_as_they_are(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes]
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

    twin = account.add(account.folder(RUN), "run.json", b"twin")
    assert f"[same name, id={twin.id}]" in cli("list", RUN)[1]


def test_cat_prints_exact_content_and_bounds_what_it_reads(
    cli: Cli,
    account: FakeDrive,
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

    account.put(f"{RUN}/large.log", b"0123456789abcde\n" * 70_000)
    assert printed(f"{RUN}/large.log", "--tail", "1") == "0123456789abcde\n"
    size = 16 * 70_000
    assert account.requests[-1].endswith(f"bytes={size - 1024 * 1024}-{size - 1}")

    account.put(f"{RUN}/weights.pt", b"PK\0\1")
    code, output = cli("cat", f"{RUN}/weights.pt")
    assert code == 1 and "not text" in json.loads(output)["error"]


@pytest.mark.parametrize(
    ("path", "message"), [("large.log", "Use --tail N"), ("checkpoints", "folder")]
)
def test_cat_refuses_before_reading_what_it_should_not_print(
    cli: Cli,
    account: FakeDrive,
    run_files: dict[str, bytes],
    path: str,
    message: str,
) -> None:
    account.put(f"{RUN}/large.log", b"x" * (1024 * 1024 + 1))
    code, output = cli("cat", f"{RUN}/{path}")
    assert code == 1 and message in json.loads(output)["error"]
    assert not account.asked("alt=media")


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
    account: FakeDrive,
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
        (tmp_path / name).write_text(backend.config_path.read_text())
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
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
        assert not account.requests
    else:
        assert code == 0 and result["rclone_config"] == str(tmp_path / expected)


def test_the_global_rclone_configuration_is_never_used(
    drive: ModuleType,
    account: FakeDrive,
    backend: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    (tmp_path / ".config/rclone").mkdir(parents=True)
    login = backend.config_path.read_text()
    (tmp_path / ".config/rclone/rclone.conf").write_text(login)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
    assert drive.main(["list"]) == 1
    assert "rclone-drive.conf" in json.loads(capsys.readouterr().out)["error"]
    assert not account.requests


def test_a_remote_that_is_not_drive_itself_is_refused(
    cli: Cli, backend: Any, account: FakeDrive, run_files: dict[str, bytes]
) -> None:
    login = backend.config_path.read_text()
    backend.config_path.write_text(login.replace("type = drive", "type = crypt"))
    code, output = cli("trash", f"{RUN}/run.json")
    assert code == 1 and "direct Google Drive" in json.loads(output)["error"]
    assert not account.requests


@pytest.mark.parametrize(
    "root", ["gdrive", "gdrive:", "gdrive:../x", ":x", "gdrive:/x"]
)
def test_only_a_folder_of_a_named_remote_can_be_the_project(
    cli: Cli, root: str
) -> None:
    code, output = cli("list", "--remote-root", root)
    assert code == 1 and "remote root" in json.loads(output)["error"]


# --- management -------------------------------------------------------------


@pytest.mark.parametrize("path", [".", "", "./"])
@pytest.mark.parametrize("command", ["mkdir", "trash"])
def test_management_cannot_target_project_root(
    cli: Cli, account: FakeDrive, command: str, path: str
) -> None:
    code, output = cli(command, path)
    assert code == 1 and "project root" in json.loads(output)["error"]
    assert not account.requests


@pytest.mark.parametrize("command", ["copy", "move"])
def test_reorganizing_keeps_the_content(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], command: str
) -> None:
    folder = account.folder(RUN)
    account.folder(f"{RUN}/empty")
    before = account.tree(RUN)
    for source, target in (
        (RUN, "new/place/run"),
        ("new/place/run/run.json", "r.json"),
    ):
        code, output = cli(command, source, target)
        receipt = json.loads(output)
        assert (code, receipt["verified"]) == (0, True)
        assert (receipt["source_id"] == receipt["destination_id"]) is (
            command == "move"
        )
    assert account.files()["r.json"] == b"{}"
    if command == "copy":
        assert account.tree(RUN) == account.tree("new/place/run") == before
    else:
        assert account.at(RUN) is None and account.at("new/place/run") is folder
        assert before.pop("run.json") and account.tree("new/place/run") == before


def test_a_folder_is_created_once_with_its_parents(
    cli: Cli, account: FakeDrive
) -> None:
    receipts = [json.loads(cli("mkdir", "staging/deep/er")[1]) for _ in range(2)]
    assert (
        receipts[0]["id"] == receipts[1]["id"] == account.folder("staging/deep/er").id
    )
    assert set(account.tree()) == {"staging", "staging/deep", "staging/deep/er"}


def test_an_inventory_keeps_every_entry_and_is_never_rewritten(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], tmp_path: Path
) -> None:
    twin = account.add(account.folder(RUN), "run.json", b"twin")
    output = tmp_path / "inventory.json"
    receipt = json.loads(cli("inventory", RUN, "--output", str(output))[1])
    assert (receipt["entries"], receipt["ambiguous_paths"]) == (9, ["run.json"])
    recorded = json.loads(output.read_text())["entries"]
    [found] = [entry for entry in recorded if entry["id"] == twin.id]
    assert (found["path"], found["size_bytes"]) == ("run.json", 4)
    assert found["hashes"]["sha256"] == hashlib.sha256(b"twin").hexdigest()
    before = output.read_bytes()
    code, answer = cli("inventory", RUN, "--output", str(output))
    assert code == 1 and "already exists" in json.loads(answer)["error"]
    assert output.read_bytes() == before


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
    account: FakeDrive,
    run_files: dict[str, bytes],
    arguments: list[str],
    message: str,
) -> None:
    account.put("outputs/other/file", b"other")
    code, output = cli(*arguments)
    assert code == 1 and message in json.loads(output)["error"]
    assert not account.changes


@pytest.mark.parametrize(
    "arguments",
    [
        ["download", RUN, "{tmp}/out"],
        ["download-tree", RUN, "{tmp}/out"],
        ["copy", RUN, "outputs/new"],
        ["move", RUN, "outputs/new"],
        ["trash", RUN, "--recursive"],
    ],
)
def test_an_id_that_the_path_no_longer_has_stops_every_command(
    cli: Cli,
    account: FakeDrive,
    run_files: dict[str, bytes],
    tmp_path: Path,
    arguments: list[str],
) -> None:
    words = [value.format(tmp=tmp_path) for value in arguments]
    code, output = cli(*words, "--expected-id", "old")
    assert code == 1 and "ID changed: expected old" in json.loads(output)["error"]
    assert not account.changes and not account.asked("alt=media")


@pytest.mark.parametrize(
    "case", ["copied while it changed", "moved back", "replaced", "trash undone"]
)
def test_a_change_that_drive_does_not_show_afterwards_is_a_failure(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes], case: str
) -> None:
    file, folder = account.at(f"{RUN}/run.json"), account.folder(RUN)
    assert file is not None

    def replace() -> None:
        account.trash(file)
        account.put("new.json", b"{}")

    def interfere() -> None:
        """Another client acts between the change and the look at its result."""
        account.before(
            "in parents",
            {
                "moved back": lambda: account.add(folder, "run.json", b"{}"),
                "replaced": replace,
                "trash undone": lambda: setattr(file, "trashed", False),
            }[case],
        )

    if case == "copied while it changed":
        account.before("/copy", lambda: setattr(file, "content", b"[]"))
        arguments = ["copy", f"{RUN}/run.json", "new.json"]
    else:
        account.before("^PATCH", interfere)
        arguments = ["move", f"{RUN}/run.json", "new.json"]
        if case == "trash undone":
            arguments = ["trash", f"{RUN}/run.json"]
    code, output = cli(*arguments)
    assert code == 1 and "before retrying" in json.loads(output)["error"]


def test_trash_needs_the_exact_target_and_always_uses_the_drive_trash(
    cli: Cli, account: FakeDrive, run_files: dict[str, bytes]
) -> None:
    folder = account.folder(RUN)

    def refused(*arguments: str) -> str:
        code, output = cli("trash", RUN, *arguments)
        assert code == 1 and account.files(RUN) == run_files
        error: str = json.loads(output)["error"]
        return error

    assert "--recursive" in refused()
    assert "ID changed" in refused("--recursive", "--expected-id", "old")
    assert cli("trash", RUN, "--recursive", "--dry-run")[0] == 0
    assert account.files(RUN) == run_files

    code, output = cli("trash", RUN, "--recursive", "--expected-id", folder.id)
    receipt = json.loads(output)
    assert (code, receipt["status"], receipt["permanent"]) == (0, "trashed", False)
    assert account.at(RUN) is None
    assert folder.trashed and account.nodes[folder.id] is folder  # recoverable


def test_size_without_hash_does_not_prove_content(drive: ModuleType) -> None:
    def item(identifier: str, size: int, **hashes: str) -> dict[str, Any]:
        return {"a": drive.DriveFile(identifier, "a", size=size, hashes=hashes)}

    same_content = drive.management.same_content
    before = item("1", 12, md5="abcd")
    assert same_content(before, item("2", 12, md5="abcd"))
    assert not same_content(before, item("2", 12))
    assert not same_content(item("1", 12), item("2", 12))
    assert not same_content(before, item("2", 12, md5="efgh"))
    assert not same_content(before, {})
