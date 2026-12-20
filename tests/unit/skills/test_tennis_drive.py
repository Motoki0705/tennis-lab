"""Failure boundaries for the Drive skill without access to a real remote."""

from __future__ import annotations

import argparse
import hashlib
import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_drive import TREE_SOURCE
from tests.support.tennis_drive import backend as backend
from tests.support.tennis_drive import modules as modules
from tests.support.tennis_drive import recording_tree_backend as recording_tree_backend


@pytest.mark.parametrize("file_count", [1, 259])
def test_tree_download_batches_rclone_calls_and_reports_verified_bytes(
    recording_tree_backend: Any, tmp_path: Path, file_count: int
) -> None:
    tree = importlib.import_module("drive_tree")
    backend = recording_tree_backend
    files = {
        f"domain/{index:03d}.png": bytes([index % 256]) * (index + 1)
        for index in range(file_count)
    }
    backend.configure(files)
    progress: list[dict[str, Any]] = []
    expected = {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }
    destination = tmp_path / "recovered"
    receipt = tree.download_tree(
        backend,
        TREE_SOURCE,
        destination,
        expected_files=expected,
        progress=lambda **fields: progress.append(fields),
    )
    # Six path components including tennis_lab: 12 ancestor listings, two
    # recursive snapshots, one copy. No local rclone stat or per-file process.
    assert len(backend.commands) == 15
    assert sum(args[0] == "copy" for args in backend.commands) == 1
    assert sum("--recursive" in args for args in backend.commands) == 2
    assert not any("--stat" in args for args in backend.commands)
    assert {
        path.relative_to(destination).as_posix(): path.read_bytes()
        for path in destination.rglob("*.png")
    } == files
    assert receipt["verified"] is True
    assert receipt["total_files"] == file_count
    assert receipt["total_bytes"] == sum(map(len, files.values()))
    assert {event["completed_files"] for event in progress} == set(
        range(file_count + 1)
    )
    assert progress[-1]["completed_bytes"] == sum(map(len, files.values()))
    assert progress[-1]["operation"] == "completed"


@pytest.mark.parametrize("file_count", [1, 259])
def test_single_file_download_retains_its_existing_verification_contract(
    recording_tree_backend: Any,
    tmp_path: Path,
    file_count: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drive = importlib.import_module("drive")
    backend = recording_tree_backend
    backend.configure(
        {f"domain/{index:03d}.png": b"image" for index in range(file_count)}
    )
    for name in backend.files:
        args = drive.build_parser().parse_args(
            [
                "download",
                f"{TREE_SOURCE}/{name}",
                str(tmp_path / "old" / name),
                "--verify",
            ]
        )
        assert drive._run_download(args, backend) == 0
    capsys.readouterr()
    # Keep the existing eight-component file path preflight/readback and hashes.
    assert len(backend.commands) == 19 * file_count
    assert sum(args[0] == "copyto" for args in backend.commands) == file_count
    assert sum("--stat" in args for args in backend.commands) == 2 * file_count


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("duplicate-ancestor", "Ambiguous"),
        ("duplicate-directory", "Ambiguous"),
        ("duplicate-file", "Ambiguous"),
        ("late-duplicate-ancestor", "Ambiguous"),
        ("missing", "file set"),
        ("extra", "file set"),
        ("unverifiable", "hashes"),
        ("modified", "hash changed"),
        ("corrupt-transfer", "hash changed"),
        ("during-transfer", "changed during"),
        ("unsafe", "Unsafe"),
    ],
)
def test_tree_download_refuses_ambiguous_changed_and_corrupt_content(
    recording_tree_backend: Any, tmp_path: Path, fault: str, message: str
) -> None:
    tree = importlib.import_module("drive_tree")
    backend = recording_tree_backend
    backend.fault = fault
    expected = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in backend.files.items()
    }
    destination = tmp_path / "recovered"
    with pytest.raises(tree.DriveToolError, match=message):
        tree.download_tree(backend, TREE_SOURCE, destination, expected_files=expected)
    assert not destination.exists()
    assert not list(tmp_path.glob(".recovered.fetching-*"))


def test_tree_download_checks_pinned_sha_even_when_drive_hash_matches(
    recording_tree_backend: Any, tmp_path: Path
) -> None:
    tree = importlib.import_module("drive_tree")
    backend = recording_tree_backend
    expected = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in backend.files.items()
    }
    backend.configure({**backend.files, "domain/sample.png": b"other"})
    with pytest.raises(tree.DriveToolError, match="Expected subtree SHA-256 changed"):
        tree.download_tree(
            backend, TREE_SOURCE, tmp_path / "recovered", expected_files=expected
        )


def test_tree_existing_directory_is_verified_without_overwriting(
    recording_tree_backend: Any, tmp_path: Path
) -> None:
    tree = importlib.import_module("drive_tree")
    backend = recording_tree_backend
    destination = tmp_path / "recovered"
    tree.download_tree(backend, TREE_SOURCE, destination)
    backend.commands.clear()
    assert tree.download_tree(backend, TREE_SOURCE, destination)["reused"] is True
    assert len(backend.commands) == 14
    (destination / "domain/sample.png").write_bytes(b"other")
    with pytest.raises(tree.DriveToolError, match="hash changed"):
        tree.download_tree(backend, TREE_SOURCE, destination)
    assert (destination / "domain/sample.png").read_bytes() == b"other"
    assert not any(args[0] == "copy" for args in backend.commands)


@pytest.mark.parametrize(
    "path", ["../data", "/data", "data/../../x", "x:y", "x\\y", "x\ny"]
)
def test_root_escape_rejected(
    modules: tuple[ModuleType, ModuleType], path: str
) -> None:
    core, _ = modules
    with pytest.raises(core.DriveToolError):
        core.RcloneBackend.normalize_relative(path)


def test_duplicate_ancestor_stops_before_descending(
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    backend: Any,
) -> None:
    core, _ = modules
    calls: list[list[str]] = []

    def listing(args: list[str]) -> list[dict[str, Any]]:
        calls.append(args)
        return [
            {"Name": "tennis_lab", "IsDir": True, "ID": "first"},
            {"Name": "tennis_lab", "IsDir": True, "ID": "second"},
        ]

    monkeypatch.setattr(backend, "json", listing)
    with pytest.raises(core.DriveToolError, match="Ambiguous.*first.*second"):
        backend.resolve("data/new", must_exist=False)
    assert len(calls) == 1


def test_duplicate_leaf_is_not_silently_collapsed_in_verification(
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    backend: Any,
) -> None:
    core, _ = modules
    monkeypatch.setattr(backend, "stat", lambda *a, **k: {"IsDir": True})
    monkeypatch.setattr(
        backend,
        "json",
        lambda args: [
            {"Path": "a.bin", "IsDir": False, "Size": 1, "Hashes": {"MD5": "aaa"}},
            {"Path": "a.bin", "IsDir": False, "Size": 1, "Hashes": {"MD5": "bbb"}},
        ],
    )
    with pytest.raises(core.DriveToolError, match="Duplicate path"):
        core._manifest(backend, "gdrive:tennis_lab/data")


@pytest.mark.parametrize("path", [".", "", "./"])
def test_management_cannot_target_project_root(
    modules: tuple[ModuleType, ModuleType],
    path: str,
    backend: Any,
) -> None:
    core, management = modules
    with pytest.raises(core.DriveToolError, match="project root"):
        management._child(backend, path)


def test_trash_requires_drive_and_forces_trash_even_if_config_disables_it(
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    backend: Any,
) -> None:
    core, management = modules
    arguments = argparse.Namespace(
        path="staging/file",
        recursive=False,
        expected_id="item-1",
        dry_run=False,
        format="json",
    )
    monkeypatch.setattr(
        backend,
        "json",
        lambda args: {"gdrive": {"type": "drive", "use_trash": "false"}},
    )
    monkeypatch.setattr(
        backend, "resolve", lambda path: {"ID": "item-1", "IsDir": False}
    )
    monkeypatch.setattr(backend, "stat", lambda path: None)
    mutations: list[list[str]] = []
    monkeypatch.setattr(backend, "run", lambda args, **kwargs: mutations.append(args))
    assert management._run_trash(arguments, backend) == 0
    assert mutations == [
        ["deletefile", "gdrive:tennis_lab/staging/file", "--drive-use-trash=true"]
    ]
    monkeypatch.setattr(backend, "json", lambda args: {"gdrive": {"type": "local"}})
    with pytest.raises(core.DriveToolError, match="direct Google Drive"):
        management._run_trash(arguments, backend)
    assert len(mutations) == 1


def test_stale_identity_and_directory_without_recursive_never_mutate(
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    backend: Any,
) -> None:
    core, management = modules
    args = argparse.Namespace(
        path="staging/data",
        expected_id="old",
        recursive=False,
        dry_run=False,
        format="json",
    )
    monkeypatch.setattr(backend, "json", lambda args: {"gdrive": {"type": "drive"}})
    monkeypatch.setattr(backend, "resolve", lambda path: {"ID": "new", "IsDir": True})
    mutations: list[object] = []
    monkeypatch.setattr(backend, "run", lambda *a, **k: mutations.append(a))
    with pytest.raises(core.DriveToolError, match="ID changed"):
        management._run_trash(args, backend)
    args.expected_id = "new"
    with pytest.raises(core.DriveToolError, match="recursive"):
        management._run_trash(args, backend)
    args.recursive = True
    args.dry_run = True
    assert management._run_trash(args, backend) == 0
    assert not mutations


def test_size_without_hash_does_not_prove_content(
    modules: tuple[ModuleType, ModuleType],
) -> None:
    core, management = modules
    before = {"a": ("file", 12, {"md5": "abcd"})}
    assert not management._same_content(before, {"a": ("file", 12, {})})
    assert not management._same_content(before, {"a": ("file", 12, {"md5": "efgh"})})
    with pytest.raises(core.DriveToolError, match="hashes"):
        management._require_hashes({"a": ("file", 12, {})})


def test_failed_config_read_never_exposes_configuration(
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    backend: Any,
) -> None:
    core, management = modules

    def failed(args: list[str]) -> None:
        raise core.DriveToolError("SECRET_CONFIG_CONTENT")

    monkeypatch.setattr(backend, "json", failed)
    with pytest.raises(core.DriveToolError) as error:
        management._run_trash(argparse.Namespace(path="staging/item"), backend)
    assert "withheld" in str(error.value)
    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize("path", ["../data", "/data", "data/../../x"])
def test_listed_paths_cannot_escape_the_subtree(
    modules: tuple[ModuleType, ModuleType], path: str
) -> None:
    core, _ = modules
    with pytest.raises(core.DriveToolError):
        core.RcloneBackend.normalize_listed_relative(path)
