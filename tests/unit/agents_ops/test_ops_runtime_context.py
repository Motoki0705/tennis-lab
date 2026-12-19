"""Unit contracts for the launch context and read-only compatibility probes."""

from __future__ import annotations

import importlib
import os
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
def generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: ModuleType
) -> dict[str, str]:
    root = tmp_path / "source"
    ops = root / ".agents/ops/runtime"
    ops.mkdir(parents=True)
    (ops / "entries.json").write_text(
        '{"schema_version":1,"entries":{"cleanup":{"module":"cleanup"}}}'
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
    monkeypatch.setattr(context, "_SOURCE_FILE", ops / "context.py")
    return env


def test_launch_forms_keep_source_and_target_distinct(
    context: ModuleType, generation: dict[str, str]
) -> None:
    # Without a launcher environment nothing is guessed from the checkout.
    with pytest.raises(context.RuntimeContextError) as refused:
        context.current({})
    assert refused.value.code == "runtime_launcher_required"

    dev_env = {
        key: value
        for key, value in generation.items()
        if key not in {"TL_RUNTIME_GENERATION", "TL_RUNTIME_SOURCE_SHA"}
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
        ("TL_RUNTIME_GENERATION", None),
        ("TL_RUNTIME_HOME", None),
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


@pytest.mark.parametrize(
    "key", ["TL_RUNTIME_HOME", "TL_RUNTIME_LAUNCH_NS", "TL_RUNTIME_CALLER_PYTHONPATH"]
)
def test_partial_launcher_environment_is_not_a_checkout(
    context: ModuleType, key: str
) -> None:
    with pytest.raises(
        context.RuntimeContextError, match="runtime_environment_invalid"
    ):
        context.current({key: "/tmp/fixture"})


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
    assert context.child_command("cleanup", "status", "7").argv == [
        str(home / "bin/tl"),
        "--generation",
        ID,
        "cleanup",
        "status",
        "7",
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
    monkeypatch.delenv("TL_RUNTIME_SOURCE_SHA")
    assert context.child_command("cleanup", "--help").argv == [
        str(home / "bin/tl"),
        "--dev",
        generation["TL_RUNTIME_ROOT"],
        "cleanup",
        "--help",
    ]
    assert context.active_changed() is False
    for key in generation:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(context.RuntimeContextError, match="runtime_launcher_required"):
        context.child_command("cleanup", "--help")


@pytest.mark.parametrize(
    "invalid_fd", ["invalid", "1", "2147483647", "other_directory"]
)
def test_child_command_rejects_invalid_generation_fd(
    context: ModuleType,
    generation: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    invalid_fd: str,
) -> None:
    fd = os.open(generation["TL_REPO_ROOT"], os.O_RDONLY | os.O_DIRECTORY)
    try:
        monkeypatch.setenv(
            "TL_RUNTIME_GENERATION_FD",
            str(fd) if invalid_fd == "other_directory" else invalid_fd,
        )
        command = context.child_command("cleanup", "--help")
        with pytest.raises(
            context.RuntimeContextError, match="TL_RUNTIME_GENERATION_FD"
        ):
            command.subprocess_options()
    finally:
        os.close(fd)


def test_launcher_source_follows_package_precedence(
    tmp_path: Path, context: ModuleType
) -> None:
    entries = importlib.import_module("runtime.entries")
    first = tmp_path / ".agents/ops/example"
    second = tmp_path / "example"
    first.mkdir(parents=True)
    second.mkdir()
    (first / "__main__.py").touch()
    assert entries.runnable_source(tmp_path, "example") == first / "__main__.py"
    (second / "__init__.py").touch()
    with pytest.raises(ValueError, match="has no runnable source"):
        entries.runnable_source(tmp_path, "example")
    (second / "tool.py").touch()
    assert entries.runnable_source(tmp_path, "example.tool") == second / "tool.py"
