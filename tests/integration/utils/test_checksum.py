"""Other processes hash large sets of files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.utils import checksum

CONTENTS = {
    "large": b"0123456789",
    "名前 with\nbreak": b"abcd",
    "small": b"xy",
    "empty": b"",
    "other": b"123456",
}


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """A set that counts as large, although this process must not read it."""
    monkeypatch.setattr(checksum, "_GROUP_BYTES", 8)
    monkeypatch.setattr(
        checksum, "_read_and_hash", MagicMock(side_effect=AssertionError("read here"))
    )
    monkeypatch.chdir(tmp_path)
    for name, data in CONTENTS.items():
        Path(name).write_bytes(data)
    return [Path(name) for name in CONTENTS]


def test_other_processes_read_a_large_set(
    files: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    newest = max(path.stat().st_ctime_ns for path in files)
    monkeypatch.setattr(checksum.time, "time_ns", lambda: newest + 10**9)
    with checksum.files_read_once():
        digests = checksum.hash_files(files)
        assert [checksum.dual_sha256(path) for path in files] == [*digests.values()]
    assert list(digests.items()) == [
        (Path(name), hashlib.sha256(data).hexdigest())
        for name, data in CONTENTS.items()
    ]


def test_other_process_reports_the_file_it_cannot_read(files: list[Path]) -> None:
    with pytest.raises(checksum.FileIntegrityError, match="No such file") as caught:
        checksum.hash_files([*files, Path("missing")])
    assert caught.value.details["path"] == "missing"


def test_no_other_way_is_tried_when_the_process_fails(
    files: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checksum.sys, "executable", "/bin/false")
    with pytest.raises(RuntimeError, match="hashing process failed"):
        checksum.hash_files(files)
