"""Unit contracts for the launch context and read-only compatibility probes."""

from __future__ import annotations

import importlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
ID = "000014-a123456789ab"
SHA = "a123456789ab" + "c" * 28


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    return importlib.import_module("runtime.context")


@pytest.fixture
def generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    root = tmp_path / "source"
    ops = root / ".agents/ops/runtime"
    ops.mkdir(parents=True)
    (ops / "entries.json").write_text(
        '{"schema_version":1,"entries":{"parent":{"module":"parent"}}}'
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    home = tmp_path / "runtime"
    home.mkdir()
    env = {
        "TL_RUNTIME_GENERATION": ID,
        "TL_RUNTIME_SOURCE_SHA": SHA,
        "TL_RUNTIME_ROOT": str(root),
        "TL_REPO_ROOT": str(repo),
        "TL_RUNTIME_HOME": str(home),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return env


def test_launch_forms_keep_source_and_target_distinct(
    context: ModuleType, generation: dict[str, str]
) -> None:
    checkout = context.current({})
    assert checkout.mode == "checkout"
    assert checkout.code_root == checkout.repo_root == ROOT
    assert (
        checkout.runtime_home == Path.home() / ".local/state/tennis-lab-agents/runtime"
    )

    dev_env = {
        key: value
        for key, value in generation.items()
        if key != "TL_RUNTIME_GENERATION"
    }
    dev = context.current(dev_env)
    assert dev.mode == "dev"
    assert dev.code_root == Path(generation["TL_RUNTIME_ROOT"])
    assert dev.repo_root == Path(generation["TL_REPO_ROOT"])
    assert dev.generation is None

    pinned = context.current(generation)
    assert pinned.mode == "generation"
    assert pinned.generation == ID
    assert pinned.source_sha == SHA
    assert pinned.code_root != pinned.repo_root


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("TL_RUNTIME_ROOT", None),
        ("TL_REPO_ROOT", None),
        ("TL_RUNTIME_SOURCE_SHA", None),
        ("TL_RUNTIME_GENERATION", ""),
        ("TL_REPO_ROOT", "relative/repo"),
    ],
)
def test_incomplete_generation_refuses_to_guess(
    context: ModuleType, generation: dict[str, str], key: str, value: str | None
) -> None:
    if value is None:
        del generation[key]
    else:
        generation[key] = value
    with pytest.raises(
        context.RuntimeContextError, match="runtime_environment_invalid"
    ):
        context.current(generation)


def test_child_command_uses_current_generation_after_active_changes(
    context: ModuleType, generation: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Path(generation["TL_RUNTIME_HOME"])
    active = home / "active"
    active.symlink_to(f"generations/{ID}")
    assert context.active_changed() is False
    new_active = home / "next"
    new_active.symlink_to("generations/000015-b123456789ab")
    new_active.replace(active)
    assert context.active_changed() is True
    assert context.child_command("parent", "--parent", "7", "status") == [
        str(home / "bin/tl"),
        "--generation",
        ID,
        "parent",
        "--parent",
        "7",
        "status",
    ]
    active.unlink()
    with pytest.raises(
        context.RuntimeContextError, match="active_generation_unavailable"
    ):
        context.active_changed()
    active.symlink_to("../unsafe")
    with pytest.raises(context.RuntimeContextError, match="active_generation_invalid"):
        context.active_changed()

    monkeypatch.delenv("TL_RUNTIME_GENERATION")
    assert context.child_command("parent", "--help") == [
        str(home / "bin/tl"),
        "--dev",
        generation["TL_RUNTIME_ROOT"],
        "parent",
        "--help",
    ]
    assert context.active_changed() is False
    for key in generation:
        monkeypatch.delenv(key, raising=False)
    assert context.child_command("parent", "--help") == [
        sys.executable,
        "-m",
        "parent",
        "--help",
    ]


def test_native_binary_is_specific_to_the_source(
    context: ModuleType, generation: dict[str, str]
) -> None:
    name = "tl-native"
    code = Path(generation["TL_RUNTIME_ROOT"]) / ".native/bin" / name
    repo = Path(generation["TL_REPO_ROOT"]) / ".native/bin" / name
    repo.parent.mkdir(parents=True)
    repo.touch(mode=0o700)
    with pytest.raises(context.RuntimeContextError, match="native_binary_unavailable"):
        context.native_binary(name)
    with pytest.raises(context.RuntimeContextError, match="native_name_invalid"):
        context.native_binary("../tl-native")
    code.parent.mkdir(parents=True)
    code.touch(mode=0o700)
    assert context.native_binary(name) == code


def test_runtime_response_explicitly_handles_status_availability(
    context: ModuleType, generation: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = {
        "mode": "generation",
        "generation": ID,
        "source_sha": SHA,
        "pending": None,
    }
    assert context.response() == expected
    status = Path(generation["TL_RUNTIME_HOME"]) / "status.json"
    status.write_text(json.dumps({"pending": "state_incompatible"}))
    assert context.response() == {**expected, "pending": "state_incompatible"}
    status.write_text("{")
    with pytest.raises(context.RuntimeContextError, match="runtime_status_invalid"):
        context.response()
    for key in generation:
        monkeypatch.delenv(key)
    assert context.response() == {"mode": "checkout"}


def test_board_probe_reads_live_wal_without_creating_or_writing_sidecars(
    context: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    storage = importlib.import_module("board.storage")
    contract = importlib.import_module("runtime.state_contract")
    root = tmp_path / "tennis-lab-agents/board"
    store = storage.Store(root)
    with store.transaction():
        pass

    def state_bytes() -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in root.iterdir()}

    clean = state_bytes()
    assert not any(name.endswith(("-wal", "-shm")) for name in clean)
    assert "board/board.sqlite3" in contract.check()
    assert state_bytes() == clean
    with closing(sqlite3.connect(store.path, isolation_level=None)) as connection:
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("PRAGMA user_version=999")
        before = state_bytes()
        assert before["board.sqlite3"] == clean["board.sqlite3"]
        assert "board.sqlite3-wal" in before
        with pytest.raises(
            contract.StateIncompatible, match="unknown board schema version"
        ):
            contract.check()
        assert state_bytes() == before
