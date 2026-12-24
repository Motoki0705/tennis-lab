"""A run tree and its folder on Google Drive, with an account in memory."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.utils.artifact_store import (
    ArtifactStoreError,
    GoogleDriveArtifactStore,
    google_drive,
)
from src.utils.google_drive import local_tree
from tests.support.google_drive import FakeDrive
from tests.support.google_drive import account as account

RUN = "outputs/task/run"


@pytest.fixture
def store(tmp_path: Path, account: FakeDrive) -> GoogleDriveArtifactStore:
    root = tmp_path / "run"
    root.mkdir()
    return GoogleDriveArtifactStore(
        root,
        remote="gdrive",
        remote_root=f"tennis_lab/{RUN}",
        config_path=account.login(tmp_path),
    )


def _write(store: GoogleDriveArtifactStore, name: str, content: bytes) -> Path:
    path = store.local_root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (1_790_000_000, 1_790_000_000))
    return path


# --- the whole tree ------------------------------------------------------------------


def test_a_save_sends_only_what_has_changed_and_deletes_nothing(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    _write(store, "config.yaml", b"seed: 1")
    _write(store, "logs/events", b"step 1")
    store.sync_tree()
    assert account.files(RUN) == {"config.yaml": b"seed: 1", "logs/events": b"step 1"}

    config, events = account.at(f"{RUN}/config.yaml"), account.at(f"{RUN}/logs/events")
    account.put(f"{RUN}/notes.txt", b"written on Drive")
    _write(store, "logs/events", b"step 2")  # with the same size and time
    account.requests.clear()
    store.sync_tree()
    assert account.files(RUN) == {
        **{"config.yaml": b"seed: 1", "logs/events": b"step 2"},
        "notes.txt": b"written on Drive",
    }
    assert account.at(f"{RUN}/config.yaml") is config
    assert account.at(f"{RUN}/logs/events") is events
    assert len(account.asked("^PUT")) == 1
    account.requests.clear()
    store.sync_tree()
    assert not account.changes


def test_a_large_file_is_not_read_again_for_every_save(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    _write(store, "last.ckpt", b"weights")
    store.sync_tree()
    store.sync_tree()  # reads it once to compare it
    # Only by reading it again could a save see this change without a new time.
    _write(store, "last.ckpt", b"WEIGHTS")
    store.sync_tree()
    assert account.files(RUN) == {"last.ckpt": b"weights"}


def test_a_run_folder_that_was_trashed_is_created_again(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    _write(store, "config.yaml", b"seed: 1")
    store.sync_tree()
    first = account.folder(RUN)
    account.trash(first)
    store.sync_tree()
    assert account.files(RUN) == {"config.yaml": b"seed: 1"}
    assert account.folder(RUN) is not first


def test_a_project_folder_that_does_not_exist_is_not_created(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    account.top.name = "renamed"
    with pytest.raises(ArtifactStoreError, match="no folder tennis_lab in My Drive"):
        store.sync_tree()
    assert not account.changes


@pytest.mark.parametrize("stored", [False, True])
def test_temporary_files_that_come_and_go_do_not_fail_the_save(
    store: GoogleDriveArtifactStore,
    account: FakeDrive,
    monkeypatch: pytest.MonkeyPatch,
    stored: bool,
) -> None:
    _write(store, "metrics.json", b"{}")
    if stored:
        account.put(f"{RUN}/metrics.json.tmp", b"{")

    def listed(root: Path) -> dict[str, Path]:
        """Every listing still has a file that is gone a moment later."""
        return {**local_tree(root), "metrics.json.tmp": root / "metrics.json.tmp"}

    monkeypatch.setattr(google_drive, "local_tree", listed)
    store.sync_tree()
    content = account.files(RUN)
    assert content.pop("metrics.json") == b"{}"
    assert content == ({"metrics.json.tmp": b"{"} if stored else {})


def test_a_file_that_is_shortened_during_the_save_is_saved_as_it_is_then(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    log = _write(store, "train.log", b"a long first version")
    account.before("^POST /upload", lambda: log.write_bytes(b"new"))
    store.sync_tree()
    assert account.files(RUN) == {"train.log": b"new"}


def test_a_file_that_cannot_be_saved_is_named_and_the_others_are_saved(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    _write(store, "good", b"1")
    account.put(f"{RUN}/bad", b"before")
    _write(store, "bad", b"after")
    account.fail("^PATCH /upload", 403, reason="forbidden", times=100)
    with pytest.raises(ArtifactStoreError, match="Not transferred: bad: .*forbidden"):
        store.sync_tree()
    assert account.files(RUN) == {"good": b"1", "bad": b"before"}


def test_an_outage_is_waited_out(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    _write(store, "last.ckpt", b"weights")
    account.fail("in parents", 503, times=40)
    account.fail("^PUT", "lost", times=40)
    store.sync_tree()
    assert account.files(RUN) == {"last.ckpt": b"weights"}


@pytest.mark.parametrize("here", ["a file", "a folder"])
def test_an_entry_of_the_other_kind_on_drive_is_an_error(
    store: GoogleDriveArtifactStore, account: FakeDrive, here: str
) -> None:
    """The save must not pass over it, because Drive would lack the content."""
    if here == "a file":
        _write(store, "result", b"1")
        account.put(f"{RUN}/result/inner", b"2")
    else:
        _write(store, "result/inner", b"1")
        account.put(f"{RUN}/result", b"2")
    before = account.files()
    with pytest.raises(ArtifactStoreError, match="result"):
        store.sync_tree()
    assert account.files() == before


@pytest.mark.parametrize("root", ["missing", "a link"])
def test_a_tree_that_is_not_a_folder_is_an_error(
    store: GoogleDriveArtifactStore, account: FakeDrive, tmp_path: Path, root: str
) -> None:
    store.local_root.rmdir()
    if root == "a link":
        (tmp_path / "elsewhere").mkdir()
        store.local_root.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ArtifactStoreError, match="not a regular directory"):
        store.sync_tree()
    assert not account.changes


def test_a_symbolic_link_in_the_tree_is_refused(
    store: GoogleDriveArtifactStore, account: FakeDrive, tmp_path: Path
) -> None:
    (store.local_root / "latest").symlink_to(tmp_path)
    with pytest.raises(ArtifactStoreError, match="Symbolic links"):
        store.sync_tree()
    assert not account.files()


# --- single files --------------------------------------------------------------------


def test_one_file_is_published_without_the_rest_of_the_tree(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    _write(store, "logs/other", b"not asked for")
    checkpoint = _write(store, "logs/checkpoints/last.ckpt", b"epoch 1")
    store.publish_file(checkpoint)
    assert account.files(RUN) == {"logs/checkpoints/last.ckpt": b"epoch 1"}
    first = account.at(f"{RUN}/logs/checkpoints/last.ckpt")
    checkpoint.write_bytes(b"epoch 2")
    store.publish_file(checkpoint)
    assert account.files(RUN) == {"logs/checkpoints/last.ckpt": b"epoch 2"}
    assert account.at(f"{RUN}/logs/checkpoints/last.ckpt") is first


def test_a_name_that_exists_twice_is_refused_with_both_ids(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    twins = [account.add(account.folder(RUN), "last.ckpt", b"old") for _ in range(2)]
    checkpoint = _write(store, "last.ckpt", b"new")
    with pytest.raises(ArtifactStoreError, match="Ambiguous") as refused:
        store.publish_file(checkpoint)
    assert all(twin.id in str(refused.value) for twin in twins)
    assert not account.changes


def test_only_a_regular_file_of_the_tree_can_be_published(
    store: GoogleDriveArtifactStore, account: FakeDrive, tmp_path: Path
) -> None:
    link = store.local_root / "link"
    link.symlink_to(_write(store, "file", b"1"))
    outside = tmp_path / "outside"
    outside.touch()
    for path, problem in (
        (outside, "outside local_root"),
        (store.local_root / "absent", "not a regular file"),
        (link, "not a regular file"),
    ):
        with pytest.raises(ArtifactStoreError, match=problem):
            store.publish_file(path)
    assert not account.files()


def test_a_published_file_can_be_fetched_and_removed(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    checkpoint = _write(store, "checkpoints/last.ckpt", b"weights")
    store.publish_file(checkpoint)
    checkpoint.unlink()
    checkpoint.parent.rmdir()
    store.fetch_file(checkpoint)
    assert checkpoint.read_bytes() == b"weights"

    entry = account.at(f"{RUN}/checkpoints/last.ckpt")
    assert entry is not None
    store.remove_file(checkpoint)
    assert entry.trashed and account.nodes[entry.id] is entry  # recoverable
    for operation in (store.fetch_file, store.remove_file):
        with pytest.raises(ArtifactStoreError, match=f"no such file .*{RUN}/check"):
            operation(checkpoint)


@pytest.mark.parametrize("on_drive", ["last.ckpt/inner", "last.ckpt"])
def test_only_the_named_file_can_be_fetched(
    store: GoogleDriveArtifactStore, account: FakeDrive, on_drive: str
) -> None:
    """Neither a folder of that name, nor a file on the way to it."""
    account.put(f"{RUN}/{on_drive}", b"something else")
    wanted = "last.ckpt" if on_drive.endswith("inner") else "last.ckpt/inner"
    with pytest.raises(ArtifactStoreError, match=f"no such file .*{wanted}"):
        store.fetch_file(store.local_root / wanted)
    assert not list(store.local_root.iterdir())


def test_damaged_content_does_not_take_the_place_of_a_file(
    store: GoogleDriveArtifactStore, account: FakeDrive
) -> None:
    checkpoint = _write(store, "last.ckpt", b"mine")
    account.put(f"{RUN}/last.ckpt", b"weights")
    account.fail("alt=media", "damaged")
    with pytest.raises(ArtifactStoreError, match="differs"):
        store.fetch_file(checkpoint)
    assert [path.name for path in store.local_root.iterdir()] == ["last.ckpt"]
    assert checkpoint.read_bytes() == b"mine"


def test_a_login_that_is_not_drive_is_refused(
    account: FakeDrive, tmp_path: Path
) -> None:
    login = account.login(tmp_path)
    login.write_text(login.read_text().replace("type = drive", "type = alias"))
    with pytest.raises(ArtifactStoreError, match="not a direct Google Drive login"):
        GoogleDriveArtifactStore(
            tmp_path, remote="gdrive", remote_root="tennis_lab/x", config_path=login
        )
