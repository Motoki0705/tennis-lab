"""Scene setup preserves local work in actual DINO and dinov3 Git checkouts."""

import subprocess
from pathlib import Path

import pytest

from src.tennis_scene import installation
from src.utils.checkout_setup import SetupLog


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "core.hooksPath=/dev/null",
            "-C",
            str(repo),
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.rstrip("\n")


@pytest.fixture
def scene_submodules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SetupLog, str, str]:
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    upstream, parent, checkout = (
        tmp_path / name for name in ("upstream", "parent", "checkout")
    )
    for directory in (upstream, parent):
        directory.mkdir()
        _git(directory, "init", "--quiet")
    payload = upstream / "source.txt"
    payload.write_text("pinned source\n")
    _git(upstream, "add", "source.txt")
    _git(upstream, "commit", "-qm", "Pinned source")
    pin = _git(upstream, "rev-parse", "HEAD")
    payload.write_text("new upstream source\n")
    _git(upstream, "commit", "-qam", "New upstream source")
    newest = _git(upstream, "rev-parse", "HEAD")
    for path in installation.SUBMODULES:
        _git(parent, "submodule", "add", "--quiet", str(upstream), path)
        _git(parent / path, "switch", "--detach", pin)
        _git(parent, "add", path)
    _git(parent, "commit", "-qm", "Pin two submodules")
    _git(tmp_path, "clone", "--quiet", str(parent), str(checkout))
    logs = tmp_path / "logs"
    logs.mkdir()
    return SetupLog(checkout, logs), pin, newest


def test_scene_initializes_submodules_at_gitlinks(
    scene_submodules: tuple[SetupLog, str, str],
) -> None:
    log, pin, newest = scene_submodules
    assert pin != newest
    assert all(
        not (log.repo / path / ".git").exists() for path in installation.SUBMODULES
    )

    installation._prepare_submodules(log)

    for path in installation.SUBMODULES:
        assert _git(log.repo / path, "rev-parse", "HEAD") == pin
        assert (log.repo / path / "source.txt").read_text() == "pinned source\n"
    assert installation._check_submodules(log.repo) == []


@pytest.mark.parametrize(
    "local_work", ["other-commit", "unstaged", "staged", "untracked"]
)
def test_scene_rejects_local_submodule_work_without_updates(
    scene_submodules: tuple[SetupLog, str, str],
    local_work: str,
) -> None:
    log, pin, newest = scene_submodules
    path, other = installation.SUBMODULES
    _git(log.repo, "submodule", "update", "--init", "--checkout", "--", path)
    module = log.repo / path
    _git(
        module,
        "switch",
        "-c",
        "local-work",
        newest if local_work == "other-commit" else pin,
    )
    if local_work in {"unstaged", "staged"}:
        (module / "source.txt").write_text("local source\n")
    if local_work == "staged":
        _git(module, "add", "source.txt")
    if local_work == "untracked":
        (module / "scratch.txt").write_text("local notes\n")

    def checkout_state() -> tuple[str, str, str, dict[str, bytes]]:
        return (
            _git(module, "rev-parse", "HEAD"),
            _git(module, "branch", "--show-current"),
            _git(module, "status", "--porcelain=v1"),
            {
                item.name: item.read_bytes()
                for item in module.iterdir()
                if item.name != ".git"
            },
        )

    before = checkout_state()
    reason = (
        "differs from gitlink"
        if local_work == "other-commit"
        else "working tree or index has changes"
    )
    with pytest.raises(RuntimeError, match=reason) as error:
        installation._prepare_submodules(log)
    assert f"git -C {path} switch --detach {pin}" in str(error.value)
    with pytest.raises(RuntimeError, match=reason):
        installation._check_submodules(log.repo)

    assert checkout_state() == before
    assert not (log.repo / other / ".git").exists()
    assert not (log.directory / "submodules.log").exists()
