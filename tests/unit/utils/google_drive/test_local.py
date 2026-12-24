"""What counts as a local file, and when its content is read again."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from src.utils.google_drive import DriveError, LocalHashes, local_tree


def test_a_folder_is_described_with_its_empty_folders(tmp_path: Path) -> None:
    (tmp_path / "a/empty").mkdir(parents=True)
    (tmp_path / "a/file").touch()
    assert local_tree(tmp_path) == {
        name: tmp_path / name for name in ("a", "a/empty", "a/file")
    }


@pytest.mark.parametrize("kind", ["file", "folder", "missing", "pipe"])
def test_only_files_and_folders_are_transferred(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "file").touch()
    if kind == "pipe":
        os.mkfifo(root / "entry")
    else:
        target = {"file": "file", "folder": "root", "missing": "nothing"}[kind]
        (root / "entry").symlink_to(tmp_path / target)
    with pytest.raises(DriveError, match=r"transferred: .*root/entry"):
        local_tree(root)


def test_a_file_is_read_again_only_after_a_change(tmp_path: Path) -> None:
    path, read = tmp_path / "file", []
    hashes = LocalHashes(also=["sha256"], count=lambda _, size: read.append(size))

    def write(content: bytes, age: float) -> None:
        path.write_bytes(content)
        changed = path.stat().st_mtime - age
        os.utime(path, (changed, changed))

    write(b"one", age=100)
    for _ in range(3):
        assert hashes(path) == hashlib.md5(b"one").hexdigest()
        assert hashes(path, "sha256") == hashlib.sha256(b"one").hexdigest()
    assert read == [3]

    write(b"two", age=50)
    assert hashes(path) == hashlib.md5(b"two").hexdigest()
    assert read == [3, 3]


def test_a_file_written_just_now_is_not_trusted_to_stay_the_same(
    tmp_path: Path,
) -> None:
    path, hashes = tmp_path / "file", LocalHashes()
    path.write_bytes(b"one")
    before = path.stat()
    hashes(path)
    path.write_bytes(b"two")  # the same size, and possibly the same time
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert hashes(path) == hashlib.md5(b"two").hexdigest()
