"""What the client finds, changes and transfers, also when requests fail halfway."""

from __future__ import annotations

import hashlib
import io
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from src.utils.google_drive import (
    DriveClient,
    DriveError,
    DriveFile,
    DriveLogin,
    DriveUnavailable,
    Incomplete,
    SameName,
)
from src.utils.google_drive import client as module
from tests.support.google_drive import TIME, FakeDrive
from tests.support.google_drive import account as account

CONTENT = bytes(range(256)) * 1000  # four blocks, and 256 steps of an upload
WHEN = 1_790_000_000.123


@pytest.fixture
def client(account: FakeDrive, tmp_path: Path) -> DriveClient:
    return DriveClient(DriveLogin.read(account.login(tmp_path), "gdrive"))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "source.bin"
    path.write_bytes(CONTENT)
    os.utime(path, (WHEN, WHEN))
    return path


def _file(client: DriveClient, path: str) -> DriveFile:
    return client.follow([f"tennis_lab/{path}"])[0][-1]


# --- finding entries ----------------------------------------------------------------


def test_a_listing_is_complete_over_several_pages_and_many_folders(
    client: DriveClient, account: FakeDrive
) -> None:
    names = {f"group-{number % 3}/folder-{number}/file" for number in range(130)}
    for name in names:
        account.put(name, b"")
    account.page = 7
    tree = client.tree(account.top.id)
    assert {name for name, file in tree.items() if not file.directory} == names
    assert set(tree) == set(account.tree())


def test_one_query_names_a_limited_number_of_folders(
    client: DriveClient, account: FakeDrive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.utils.google_drive.client.WORKERS", 1)
    names = {f"folder-{number}" for number in range(120)}
    for name in names:
        account.folder(name)
        account.put(f"{name}/file", b"")
    assert len(client.tree(account.top.id)) == 240
    named = [query.count("in parents") for query in account.asked("in parents")]
    assert named == [1, 50, 50, 20]  # The address of a request must not get too long.


def test_folders_for_which_drive_returns_nothing_together_are_listed_one_by_one(
    client: DriveClient, account: FakeDrive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.utils.google_drive.client.WORKERS", 1)
    for number in range(4):
        account.put(f"folder-{number}/file", b"")
    account.forgets_groups = True
    assert set(client.tree(account.top.id)) == set(account.tree())


def test_a_listing_always_comes_in_the_same_order(
    client: DriveClient, account: FakeDrive
) -> None:
    for name in ("b/2", "a/1", "b/1", "c"):
        account.put(name, b"")
    paths = [path for path, _ in client.walk(account.top.id)]
    assert paths == ["a", "a/1", "b", "b/1", "b/2", "c"]


def test_a_tree_can_stop_at_a_depth(client: DriveClient, account: FakeDrive) -> None:
    account.put("a/b/c/file", b"")
    assert set(client.tree(account.top.id, depth=2)) == {"a", "a/b"}
    assert len(account.asked("in parents")) == 2


def test_paths_are_followed_together_one_level_at_a_time(
    client: DriveClient, account: FakeDrive
) -> None:
    deep, other = account.put("a/b/c/file", b""), account.put("x/y/file", b"")
    found = client.follow(
        ["tennis_lab/a/b/c/file", "tennis_lab/x/y/file", "tennis_lab/a/b/none/file"]
    )
    assert [line[-1].id for line in found[:2]] == [deep.id, other.id]
    assert [file.name for file in found[2]] == ["tennis_lab", "a", "b"]
    listed = re.findall(r"'([^']+)' in parents", " ".join(account.requests))
    assert len(listed) == len(set(listed)) == 7  # each folder on the way once


def test_a_path_does_not_continue_below_a_file(
    client: DriveClient, account: FakeDrive
) -> None:
    account.put("a/file", b"")
    [found] = client.follow(["tennis_lab/a/file/below"])
    assert [file.name for file in found] == ["tennis_lab", "a", "file"]
    assert len(account.asked("in parents")) == 3


def test_a_name_is_matched_with_upper_and_lower_case(
    client: DriveClient, account: FakeDrive
) -> None:
    account.put("Run/file", b"")
    assert len(client.follow(["tennis_lab/run"])[0]) == 1


@pytest.mark.parametrize("path", ["twin", "twin/file"])
def test_a_path_with_several_entries_is_refused(
    client: DriveClient, account: FakeDrive, path: str
) -> None:
    first, second = (account.add(account.top, "twin") for _ in range(2))
    with pytest.raises(
        SameName, match="Ambiguous Drive path tennis_lab/twin;"
    ) as found:
        client.follow([f"tennis_lab/{path}"])
    assert first.id in str(found.value)
    assert second.id in str(found.value)
    assert "drive.py list" in found.value.details["next_step"]
    with pytest.raises(SameName, match="Ambiguous Drive path outputs/twin;"):
        client.tree(account.top.id, path="outputs")
    assert len(client.walk(account.top.id)) == 2


@pytest.mark.parametrize("name", ["..", ".", "a/b", "a\\b", ""])
def test_a_name_that_would_leave_its_folder_is_refused(
    client: DriveClient, account: FakeDrive, name: str
) -> None:
    account.add(account.top, name, b"")
    with pytest.raises(DriveError, match="Unsafe name"):
        client.tree(account.top.id)


def test_an_entry_can_be_looked_up_by_its_id(
    client: DriveClient, account: FakeDrive
) -> None:
    node = account.put("a/file.txt", b"text")
    file = client.get(node.id)
    assert file == DriveFile(
        id=node.id,
        name="file.txt",
        parent=node.parent,
        mime_type="application/octet-stream",
        modified=TIME,
        size=4,
        hashes={
            name: hashlib.new(name, b"text").hexdigest()
            for name in ("md5", "sha1", "sha256")
        },
    )
    assert client.get("unknown") is None


# --- changing entries ----------------------------------------------------------------


@pytest.mark.parametrize("what", ["folder", "copy", "upload"])
def test_an_entry_is_created_once_although_the_answer_was_lost(
    client: DriveClient, account: FakeDrive, source: Path, what: str
) -> None:
    original = account.put("original", b"content")
    account.fail("^POST .*(files|copy)\\?|^PUT /session", "lost", times=2)
    parent = account.folder("into")
    if what == "folder":
        made = client.make_folder("new", parent.id)
    elif what == "copy":
        client.copy({"new": _file(client, "original")}, parent.id)
        made = _file(client, "into/new")
    else:
        made = client.upload(source, "new", parent.id)
    [node] = account.inside(parent.id)
    assert (made.id, made.name) == (node.id, "new")
    contents = {"folder": None, "copy": b"content", "upload": CONTENT}
    assert node.content == contents[what]
    if what == "copy":
        assert made.modified == TIME
    assert original.content == b"content"


def test_a_new_entry_counts_even_if_a_listing_does_not_show_it_yet(
    client: DriveClient, account: FakeDrive
) -> None:
    made = client.make_folder("new", account.top.id)
    account.unlisted.add(made.id)
    assert client.tree(account.top.id) == {"new": made}
    account.trash(account.nodes[made.id])
    assert client.tree(account.top.id) == {}


def test_only_the_missing_part_of_a_path_is_created(
    client: DriveClient, account: FakeDrive
) -> None:
    existing = account.folder("a/b")
    made = client.open_folder("tennis_lab/a/b/c/d")
    assert account.at("a/b/c/d") == account.nodes[made.id]
    assert account.at("a/b") is existing
    assert client.open_folder("tennis_lab/a/b/c/d").id == made.id
    account.put("a/file", b"")
    with pytest.raises(DriveError, match="Not a Drive folder: tennis_lab/a/file$"):
        client.open_folder("tennis_lab/a/file/x")
    with pytest.raises(DriveError, match="no folder tennis-lab in My Drive"):
        client.open_folder("tennis-lab/a")
    assert set(account.tree()) == {"a", "a/b", "a/b/c", "a/b/c/d", "a/file"}


def test_a_folder_is_copied_with_everything_below_it(
    client: DriveClient, account: FakeDrive
) -> None:
    files = {f"a/{n % 3}/{n}": b"%d" % n for n in range(40)}
    for name, content in files.items():
        account.put(f"run/{name}", content)
    account.folder("run/empty")
    run = client.follow(["tennis_lab/run"])[0][-1]
    items = {f"new/copy/{name}": item for name, item in client.tree(run.id).items()}
    client.copy({"new/copy": run, **items}, account.top.id)
    assert account.tree("new/copy") == account.tree("run")
    assert not {n.id for n in account.inside(account.folder("new/copy").id)} & {
        n.id for n in account.inside(run.id)
    }


def test_a_move_keeps_the_id_the_content_and_the_time(
    client: DriveClient, account: FakeDrive
) -> None:
    folder, target = account.put("a/run/file", b"x"), account.folder("b")
    run = account.at("a/run")
    assert run is not None
    moved = client.move(_file(client, "a/run"), "renamed", target.id)
    assert account.at("b/renamed/file") is folder
    assert (moved.id, moved.parent, moved.modified) == (run.id, target.id, TIME)
    assert client.move(moved, "again", target.id).modified == TIME
    assert set(account.tree()) == {"a", "b", "b/again", "b/again/file"}


def test_trash_takes_a_folder_with_its_content(
    client: DriveClient, account: FakeDrive
) -> None:
    file = account.put("a/run/file", b"x")
    client.trash(_file(client, "a/run"))
    assert set(account.tree()) == {"a"}
    assert file.trashed
    assert client.get(file.id) is not None  # recoverable


def test_free_space_is_what_the_whole_account_leaves(
    client: DriveClient, account: FakeDrive
) -> None:
    account.put("kept", bytes(30))
    account.trash(account.put("gone", bytes(12)))
    account.limit = 1000
    space = {"used": 42, "trashed": 12, "other": 7}
    assert client.quota() == {**space, "total": 1000, "free": 951}
    account.limit = None
    assert client.quota() == space


# --- uploads -----------------------------------------------------------------------------


def test_an_upload_has_the_content_and_the_time_of_the_file(
    client: DriveClient, account: FakeDrive, source: Path
) -> None:
    counted: list[int] = []
    file = client.upload(source, "new.bin", account.top.id, count=counted.append)
    assert account.files() == {"new.bin": CONTENT}
    assert file.modified == "2026-09-21T14:13:20.123+00:00"
    assert file.md5 == hashlib.md5(CONTENT).hexdigest()
    assert sum(counted) == len(CONTENT)


def test_a_replaced_file_keeps_its_id(
    client: DriveClient, account: FakeDrive, source: Path
) -> None:
    node = account.put("file", b"old")
    client.upload(source, "file", account.top.id, replaces=node.id)
    assert account.at("file") is node
    assert node.content == CONTENT


@pytest.mark.parametrize("kind", ["cut", "stalled"])
def test_an_upload_continues_after_what_drive_has_kept(
    client: DriveClient, account: FakeDrive, source: Path, kind: str
) -> None:
    account.fail("^PUT /session", kind, after=150_999)
    account.fail("^PUT /session", kind, after=70_000)  # counts from 150,000
    client.connection.patience = 0  # What has arrived renews it.
    counted: list[int] = []
    client.upload(source, "file", account.top.id, count=counted.append)
    assert account.files() == {"file": CONTENT}
    assert account.sent == 150_999 + 70_000 + len(CONTENT) - 220_000
    assert sum(counted) == len(CONTENT)
    assert len(account.sessions) == 1


def test_an_upload_starts_again_when_drive_has_dropped_it(
    client: DriveClient, account: FakeDrive, source: Path
) -> None:
    account.fail("^PUT /session", "cut", after=100_000)
    account.fail("^PUT /session/1", 404, reason="notFound")
    client.upload(source, "file", account.top.id)
    assert account.files() == {"file": CONTENT}
    assert len(account.sessions) == 2


def test_a_refusal_during_an_upload_is_understood(
    client: DriveClient, account: FakeDrive, source: Path
) -> None:
    account.fail("^PUT /session", 403, reason="storageQuotaExceeded")
    with pytest.raises(DriveUnavailable, match="storageQuotaExceeded"):
        client.upload(source, "file", account.top.id)
    assert account.files() == {}


@pytest.mark.parametrize("trouble", [None, "lost", "silent"])
def test_an_empty_file_is_stored(
    client: DriveClient, account: FakeDrive, tmp_path: Path, trouble: str | None
) -> None:
    (tmp_path / "empty").touch()
    if trouble:
        account.fail("^PUT /session", trouble)
    assert client.upload(tmp_path / "empty", "empty", account.top.id).size == 0
    assert account.files() == {"empty": b""}


def _during_reading(monkeypatch: pytest.MonkeyPatch, source: Path, change: Any) -> None:
    """Change the file after its first block was read."""
    blocks = module._Reading.blocks

    def reading(self: Any, start: int) -> Any:
        for number, block in enumerate(blocks(self, start)):
            if number == 0:
                change(source)
            yield block

    monkeypatch.setattr(module._Reading, "blocks", reading)


def test_a_growing_file_is_stored_as_it_was_at_the_start(
    client: DriveClient,
    account: FakeDrive,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def grow(path: Path) -> None:
        with path.open("ab") as stream:
            stream.write(b"more")

    _during_reading(monkeypatch, source, grow)
    client.upload(source, "log", account.top.id)
    assert account.files() == {"log": CONTENT}


def test_a_file_that_shrinks_is_reported_and_drive_is_not_blamed(
    client: DriveClient,
    account: FakeDrive,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _during_reading(monkeypatch, source, lambda path: os.truncate(path, 100))
    with pytest.raises(DriveError, match="became shorter"):
        client.upload(source, "log", account.top.id)
    assert account.files() == {}
    assert len(account.sessions) == 1


def test_a_local_read_error_is_reported_at_once(
    client: DriveClient,
    account: FakeDrive,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken(io.BytesIO):
        def read(self, _: int | None = -1) -> bytes:
            raise OSError(5, "Input/output error")

    reading = module._Reading
    monkeypatch.setattr(
        module, "_Reading", lambda _, size, count: reading(Broken(), size, count)
    )
    with pytest.raises(DriveError, match="Cannot read the local file: .*Input/output"):
        client.upload(source, "file", account.top.id)


def test_content_that_drive_has_stored_differently_is_reported(
    client: DriveClient, account: FakeDrive, source: Path
) -> None:
    account.fail("^PUT /session", "damaged")
    with pytest.raises(DriveError, match="stored other content than was sent"):
        client.upload(source, "file", account.top.id)


# --- downloads ---------------------------------------------------------------------------


def test_a_download_has_the_content_and_the_time_of_the_entry(
    client: DriveClient, account: FakeDrive, tmp_path: Path
) -> None:
    account.put("file", CONTENT)
    counted: list[int] = []
    client.download(_file(client, "file"), tmp_path / "file", counted.append)
    assert (tmp_path / "file").read_bytes() == CONTENT
    # Drive has milliseconds; a comparison with its time must find no difference.
    assert (tmp_path / "file").stat().st_mtime_ns % 10**9 == 345_000_000
    assert sum(counted) == len(CONTENT)


@pytest.mark.parametrize("kind", ["cut", "stalled"])
def test_a_download_continues_after_what_has_arrived(
    client: DriveClient, account: FakeDrive, tmp_path: Path, kind: str
) -> None:
    account.put("file", CONTENT)
    account.fail("alt=media", kind, after=70_000, times=2)
    client.connection.patience = 0  # What has arrived renews it.
    counted: list[int] = []
    client.download(_file(client, "file"), tmp_path / "file", counted.append)
    assert (tmp_path / "file").read_bytes() == CONTENT
    assert sum(counted) == len(CONTENT)
    ranges = [request.split("bytes=")[1] for request in account.asked("alt=media")]
    first, second, third = (int(place.split("-")[0]) for place in ranges)
    assert first == 0
    assert 65_536 <= second <= 70_000
    assert second + 65_536 <= third <= second + 70_000


@pytest.mark.parametrize(
    ("kept", "requests"),
    [
        (CONTENT[:100_000], 1),
        (CONTENT, 0),
        (bytes(100_000), 2),  # from another version of the file
        (bytes(300_000), 1),  # longer than the file
    ],
)
def test_a_download_uses_what_an_earlier_one_has_left(
    client: DriveClient, account: FakeDrive, tmp_path: Path, kept: bytes, requests: int
) -> None:
    account.put("file", CONTENT)
    (tmp_path / "file").write_bytes(kept)
    counted: list[int] = []
    client.download(_file(client, "file"), tmp_path / "file", counted.append)
    assert (tmp_path / "file").read_bytes() == CONTENT
    assert len(account.asked("alt=media")) == requests
    assert sum(counted) == len(CONTENT)


@pytest.mark.parametrize("kept", [b"", b"from another version"])
def test_damaged_content_is_not_kept(
    client: DriveClient, account: FakeDrive, tmp_path: Path, kept: bytes
) -> None:
    account.put("file", CONTENT)
    file = _file(client, "file")
    (tmp_path / "file").write_bytes(kept)
    account.fail("alt=media", "damaged", times=100)
    counted: list[int] = []
    with pytest.raises(DriveError, match="differs from what Drive has listed"):
        client.download(file, tmp_path / "file", counted.append)
    assert (tmp_path / "file").read_bytes() == b""
    assert sum(counted) == 0
    assert len(account.asked("alt=media")) == (2 if kept else 1)
    with pytest.raises(DriveError, match="arrived damaged"):
        client.read(file)


def test_a_download_ends_when_no_connection_brings_anything(
    client: DriveClient, account: FakeDrive
) -> None:
    account.put("file", CONTENT)
    file = _file(client, "file")
    account.fail("alt=media", "cut", after=0, times=100)
    client.connection.patience = 0
    with pytest.raises(DriveUnavailable, match="ended early"):
        client.read(file)


@pytest.mark.parametrize(
    "content", [CONTENT + b"more", CONTENT[:9], b"?" + CONTENT[1:]]
)
def test_a_file_that_was_replaced_after_the_listing_is_not_accepted(
    client: DriveClient, account: FakeDrive, tmp_path: Path, content: bytes
) -> None:
    account.put("file", CONTENT)
    file = _file(client, "file")
    account.put("file", content)
    with pytest.raises(DriveError, match="replaced on Drive|has listed"):
        client.download(file, tmp_path / "file")


def test_a_download_waits_for_a_busy_drive(
    client: DriveClient, account: FakeDrive
) -> None:
    account.put("file", b"text")
    account.fail("alt=media", 503, times=3)
    assert client.read(_file(client, "file")) == b"text"


def test_a_part_of_a_large_file_can_be_read(
    client: DriveClient, account: FakeDrive
) -> None:
    account.put("log", CONTENT)
    file = _file(client, "log")
    assert client.read(file, 1000, 1010) == CONTENT[1000:1010]
    assert client.read(file, len(CONTENT) - 5) == CONTENT[-5:]
    assert client.read(file) == CONTENT


# --- many files -----------------------------------------------------------------------------


def _local(folder: Path, files: Mapping[str, bytes | None]) -> dict[str, Path]:
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if content is None:
            (folder / name).mkdir()
        else:
            (folder / name).write_bytes(content)
    return {name: folder / name for name in files}


def test_files_are_sent_with_their_folders(
    client: DriveClient, account: FakeDrive, tmp_path: Path
) -> None:
    changed = account.put("run/a/old", b"old")
    other = account.put("run/a/other", b"other")
    files = {"a/old": b"new", "a/b/c/deep": b"deep", "top": b"top", "empty": None}
    run = account.folder("run")
    reports: list[dict[str, int]] = []
    sent = client.send(
        _local(tmp_path / "run", files),
        run.id,
        client.tree(run.id),
        lambda state: reports.append(dict(state)),
    )
    assert account.tree("run") == {
        **files,
        **{"a": None, "a/b": None, "a/b/c": None, "a/other": b"other"},
    }
    assert account.at("run/a/old") is changed
    assert account.at("run/a/other") is other
    assert set(sent) == {"a/old", "a/b/c/deep", "top"}
    assert reports[-1] == {"bytes": 10, "files": 3, "total_bytes": 10}


def test_nothing_is_sent_when_a_file_would_take_the_place_of_a_folder(
    client: DriveClient, account: FakeDrive, tmp_path: Path
) -> None:
    account.put("run/name/file", b"")
    run = account.folder("run")
    paths = _local(tmp_path / "run", {"name": b"now a file", "new": b""})
    with pytest.raises(DriveError, match="Nothing was changed.* name"):
        client.send(paths, run.id, client.tree(run.id))
    assert set(account.tree("run")) == {"name", "name/file"}


def test_one_file_that_fails_does_not_hold_up_the_others(
    client: DriveClient, account: FakeDrive, tmp_path: Path
) -> None:
    files: dict[str, bytes | None] = {f"file-{n}": b"%d" % n for n in range(30)}
    paths = _local(tmp_path / "run", files)
    paths["file-7"].unlink()
    with pytest.raises(Incomplete, match="Not transferred: file-7: .*No such") as sent:
        client.send(paths, account.top.id, {})
    assert isinstance(sent.value.failures["file-7"], FileNotFoundError)
    del files["file-7"]
    assert account.tree() == files

    account.fail("alt=media", 403, reason="cannotDownloadFile")
    with pytest.raises(Incomplete, match="cannotDownloadFile") as fetched:
        client.fetch(client.tree(account.top.id), tmp_path / "back")
    [failed] = fetched.value.failures
    arrived = {path.name: path.read_bytes() for path in (tmp_path / "back").iterdir()}
    assert arrived.pop(failed) == b""
    assert arrived == {name: data for name, data in files.items() if name != failed}


def test_a_transfer_ends_when_the_account_is_full(
    client: DriveClient, account: FakeDrive, tmp_path: Path
) -> None:
    account.limit = 100
    paths = _local(tmp_path / "run", {f"file-{n}": bytes(60) for n in range(200)})
    with pytest.raises(DriveUnavailable, match="storageQuotaExceeded"):
        client.send(paths, account.top.id, {})
    assert 0 < len(account.files()) < 200
