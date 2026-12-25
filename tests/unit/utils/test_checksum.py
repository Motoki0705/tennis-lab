from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.utils import checksum


@pytest.mark.parametrize("data", [b"", b"abc", b"abc" * (1024 * 1024)])
def test_known_digest_and_chunked_input(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "data"
    path.write_bytes(data)
    assert checksum.dual_sha256(path) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_links(tmp_path: Path, link: str) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    target = tmp_path / "link"
    if link == "symbolic":
        target.symlink_to(path)
    else:
        os.link(path, target)
    assert checksum.dual_sha256(target) == hashlib.sha256(b"abc").hexdigest()


@pytest.mark.parametrize("provider", ["primary", "independent"])
def test_disagreement_fails_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    faulty = MagicMock()
    faulty.hexdigest.return_value = "0" * 64
    factory = MagicMock(return_value=faulty)
    if provider == "primary":
        monkeypatch.setattr(checksum.hashlib, "sha256", factory)
    else:
        monkeypatch.setattr(
            checksum.importlib.import_module(checksum._INDEPENDENT_PROVIDER),
            "sha256",
            factory,
        )
    with pytest.raises(
        checksum.FileIntegrityError, match="providers disagree"
    ) as caught:
        checksum.dual_sha256(path)
    factory.assert_called_once_with()
    assert caught.value.details["bytes_read"] == 3
    assert caught.value.details["path"] == str(path)
    assert (
        caught.value.details["hashlib_sha256"] != caught.value.details["cpython_sha256"]
    )


def test_unavailable_independent_provider_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(checksum.importlib, "import_module", unavailable)
    with pytest.raises(checksum.FileIntegrityError, match="provider is required"):
        checksum.dual_sha256(tmp_path / "data")


@pytest.mark.parametrize("change", ["overwrite", "replace", "short_read"])
def test_file_changed_during_read_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    original_open = Path.open
    handle = original_open(path, "rb")
    wrapper = MagicMock()
    wrapper.__enter__.return_value = wrapper
    wrapper.__exit__.side_effect = lambda *args: handle.close()
    wrapper.fileno.side_effect = handle.fileno
    mutated = False

    def read(size: int) -> bytes:
        nonlocal mutated
        if change == "short_read":
            return b""
        data = handle.read(size)
        if not mutated:
            mutated = True
            if change == "overwrite":
                with original_open(path, "wb") as output:
                    output.write(b"defgh")
            else:
                replacement = tmp_path / "replacement"
                replacement.write_bytes(b"abc")
                replacement.replace(path)
        return data

    wrapper.read.side_effect = read

    def patched_open(self: Path, mode: str = "r") -> object:
        if self == path:
            return wrapper
        return original_open(self, mode)

    monkeypatch.setattr(Path, "open", patched_open)
    with pytest.raises(checksum.FileIntegrityError) as caught:
        checksum.dual_sha256(path)
    assert caught.value.details["descriptor_after"] is not None
    assert caught.value.details["path_after"] is not None


def test_providers_receive_same_immutable_chunk_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"x" * (1024 * 1024 + 7))
    primary = MagicMock(wraps=hashlib.sha256())
    independent = MagicMock(
        wraps=checksum.importlib.import_module(checksum._INDEPENDENT_PROVIDER).sha256()
    )
    monkeypatch.setattr(checksum.hashlib, "sha256", lambda: primary)
    monkeypatch.setattr(
        checksum.importlib.import_module(checksum._INDEPENDENT_PROVIDER),
        "sha256",
        lambda: independent,
    )
    checksum.dual_sha256(path)
    assert [len(call.args[0]) for call in primary.update.call_args_list] == [
        1024 * 1024,
        7,
    ]
    for left, right in zip(
        primary.update.call_args_list, independent.update.call_args_list, strict=True
    ):
        assert type(left.args[0]) is bytes
        assert left.args[0] is right.args[0]


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Every full read starts one digest of the primary provider."""
    factory = MagicMock(wraps=hashlib.sha256)
    monkeypatch.setattr(checksum.hashlib, "sha256", factory)
    return factory


def _set_age(monkeypatch: pytest.MonkeyPatch, path: Path, seconds: float) -> None:
    """Let the clock show this time after the last change of the file."""
    now = path.stat().st_ctime_ns + int(seconds * 1e9)
    monkeypatch.setattr(checksum.time, "time_ns", lambda: now)


def test_unchanged_file_is_read_once_until_the_context_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: MagicMock
) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    link = tmp_path / "link"
    os.link(path, link)
    _set_age(monkeypatch, path, 1)
    with checksum.files_read_once():
        digests = {checksum.dual_sha256(name) for name in (path, link, path)}
        assert reads.call_count == 1
    with checksum.files_read_once():
        digests.add(checksum.dual_sha256(path))
    digests.add(checksum.dual_sha256(path))
    assert reads.call_count == 3
    assert digests == {hashlib.sha256(b"abc").hexdigest()}


@pytest.mark.parametrize("change", ["overwrite", "restore_mtime", "replace"])
def test_changed_file_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    path, other = tmp_path / "data", tmp_path / "other"
    path.write_bytes(b"abc")
    before = path.stat()
    _set_age(monkeypatch, path, 1)
    with checksum.files_read_once():
        checksum.dual_sha256(path)
        if change == "replace":
            other.write_bytes(b"xyz")
            other.replace(path)
        else:
            # The file system's clock may still show the time of the first write.
            while path.stat().st_ctime_ns == before.st_ctime_ns:
                path.write_bytes(b"xyz")
        if change == "restore_mtime":
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert checksum.dual_sha256(path) == hashlib.sha256(b"xyz").hexdigest()


def test_file_changed_a_moment_ago_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: MagicMock
) -> None:
    """Another change within the same clock tick would leave the timestamps as they are."""
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    _set_age(monkeypatch, path, 0.004)
    with checksum.files_read_once():
        checksum.dual_sha256(path)
        checksum.dual_sha256(path)
    assert reads.call_count == 2


def test_missing_file_is_reported_in_the_context(tmp_path: Path) -> None:
    with (
        checksum.files_read_once(),
        pytest.raises(checksum.FileIntegrityError, match="could not be verified"),
    ):
        checksum.dual_sha256(tmp_path / "data")


def test_every_file_of_a_set_gets_its_digest(tmp_path: Path) -> None:
    contents = {"b": b"abc", "a": b"", "c": b"abc" * 1000}
    for name, data in contents.items():
        (tmp_path / name).write_bytes(data)
    digests = checksum.hash_files(tmp_path / name for name in (*contents, "b"))
    assert list(digests.items()) == [
        (tmp_path / name, hashlib.sha256(data).hexdigest())
        for name, data in contents.items()
    ]


def test_missing_file_of_a_set_is_reported(tmp_path: Path) -> None:
    (tmp_path / "data").write_bytes(b"abc")
    with pytest.raises(checksum.FileIntegrityError) as caught:
        checksum.hash_files([tmp_path / "data", tmp_path / "missing"])
    assert caught.value.details["path"] == str(tmp_path / "missing")


def test_sets_and_single_files_share_the_known_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: MagicMock
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"abc")
    second.write_bytes(b"xyz")
    _set_age(monkeypatch, second, 1)
    with checksum.files_read_once():
        single = checksum.dual_sha256(first)
        digests = checksum.hash_files([first, second])
        assert checksum.dual_sha256(second) == digests[second]
    assert reads.call_count == 2
    assert digests == {first: single, second: hashlib.sha256(b"xyz").hexdigest()}
