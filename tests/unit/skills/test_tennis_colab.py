"""Colab ownership, transport and recovery decisions with isolated inputs."""

from __future__ import annotations

import argparse
import importlib
import shlex
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.support.colab_modules import modules as modules


@pytest.mark.parametrize("transport", ["ssh", "kernel"])
def test_missing_registry_cannot_implicitly_allocate(
    modules: tuple[ModuleType, ModuleType],
    tmp_path: Path,
    transport: str,
) -> None:
    core, _ = modules
    session = core.Session("owned", state_root=tmp_path)
    session.save(phase="ready")
    with pytest.raises(core.ColabError, match="refusing an implicit allocation"):
        if transport == "ssh":
            session.ssh_argv(["true"])
        else:
            session.kernel_argv(tmp_path / "worker.py", timeout_seconds=86400)
    core.atomic_json(session.registry, {"different": {"token": "PRIVATE"}})
    with pytest.raises(core.ColabError, match="refusing an implicit allocation"):
        if transport == "ssh":
            session.ssh_argv(["true"])
        else:
            session.kernel_argv(tmp_path / "worker.py", timeout_seconds=86400)


def test_ssh_preserves_argv_and_uses_owned_registry_and_single_transport(
    modules: tuple[ModuleType, ModuleType],
    tmp_path: Path,
) -> None:
    core, _ = modules
    binary = tmp_path / "colab"
    binary.touch()
    session = core.Session("owned", state_root=tmp_path, colab_bin=binary)
    session.save(phase="ready")
    core.atomic_json(session.registry, {"owned": {"token": "PRIVATE"}})
    command = ["python3", "-c", "print('quoted $HOME `literal`')"]
    argv = session.ssh_argv(command)
    assert shlex.split(argv[-1]) == command
    proxy = next(item for item in argv if item.startswith("ProxyCommand=")).split(
        "=", 1
    )[1]
    parsed = shlex.split(proxy)
    assert parsed[parsed.index("--config") + 1] == str(session.registry)
    assert parsed[parsed.index("--auth") + 1] == "oauth2"
    assert "--proxy-mode" in parsed and "--rm" not in parsed
    assert "ControlMaster=auto" in argv
    assert "PRIVATE" not in " ".join(argv)
    assert argv == session.ssh_argv(command)


@pytest.mark.parametrize(
    "url",
    [
        "https://token@github.com/x/y",
        "git@github.com:x/y",
        "https://github.com/x/y?token=x",
        "https://github.com/../x",
    ],
)
def test_git_credentials_and_ambiguous_urls_rejected(
    modules: tuple[ModuleType, ModuleType], url: str
) -> None:
    core, _ = modules
    with pytest.raises(core.ColabError):
        core.github_url(url)


@pytest.mark.parametrize("unrecovered_code", [False, True])
def test_stop_allows_storage_exclusions_but_keeps_source_recovery_guard(
    modules: tuple[ModuleType, ModuleType], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, unrecovered_code: bool,
) -> None:
    frontend = importlib.import_module("colab")
    excluded = ["data/images.bin"] + (["private.key"] if unrecovered_code else [])
    monkeypatch.setattr(frontend, "recover_diff", lambda *a: {
        "excluded": excluded, "storage_excluded": ["data/images.bin"],
    })
    commands = []
    session = SimpleNamespace(
        name="owned", directory=tmp_path,
        state=lambda: {"phase": "ready"},
        rpc=lambda action: {"jobs": [{"job_id": "train", "status": "completed", "drive_saved_at": "saved"}]},
        close_transport=lambda: None,
        cli=lambda *args: commands.append(args),
        save=lambda **kwargs: None,
    )
    if unrecovered_code:
        with pytest.raises(RuntimeError, match="source files"):
            frontend.stop(argparse.Namespace(), session)
        assert not commands
    else:
        assert frontend.stop(argparse.Namespace(), session)["status"] == "stopped"
        assert commands == [("stop", "-s", "owned")]


@pytest.mark.parametrize("assignment_expired", [False, True])
def test_reconnect_rechecks_refreshed_ownership_and_never_allocates(
    modules: tuple[ModuleType, ModuleType], monkeypatch: pytest.MonkeyPatch,
    assignment_expired: bool,
) -> None:
    frontend = importlib.import_module("colab")
    calls = []

    def require_registered() -> None:
        calls.append("guard")
        if assignment_expired and calls.count("guard") == 2:
            raise RuntimeError("assignment expired")

    def rpc(action: str, **kwargs: Any) -> dict[str, Any]:
        if "close_transport" not in calls:
            raise RuntimeError("stale SSH transport")
        calls.append(action)
        return {"jobs": [{"job_id": "train", "status": "running"}]}

    session = SimpleNamespace(
        require_registered=require_registered,
        cli=lambda command, **kwargs: calls.append(command),
        close_transport=lambda: calls.append("close_transport"),
        rpc=rpc,
    )
    if assignment_expired:
        with pytest.raises(RuntimeError, match="assignment expired"):
            frontend.reconnect(session)
        assert calls == ["guard", "sessions", "guard"]
    else:
        result = frontend.reconnect(session)
        assert result["connection"] == "reconnected"
        assert result["jobs"] == [{"job_id": "train", "status": "running"}]
        assert calls == ["guard", "sessions", "guard", "close_transport", "status"]
