from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

import pytest

from src.utils.configuration import PathContractError
from tests.support.tasks.detection_cli import SCRIPTS, _script_module


def _run_cli(task: str, script: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the public ball router, while court keeps its direct commands."""
    if task == "ball_detection":
        module = importlib.import_module("src.tasks.ball_detection.scripts.review")
        mode = {"review_dataset": "dataset", "inference_ui": "inference"}[script]
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", [sys.argv[0], "--mode", mode, *sys.argv[1:]])
            module.main()
    else:
        _script_module(task, script).main()


def _record_serve_calls(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        module,
        "serve",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    return calls


@pytest.mark.parametrize("task,script,mode,port", SCRIPTS)
def test_help_exits_without_serving(
    task: str,
    script: str,
    mode: str,
    port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script_module(task, script)
    calls = _record_serve_calls(monkeypatch, module)
    monkeypatch.setattr(sys, "argv", [script, "--help"])

    with pytest.raises(SystemExit) as exit_info:
        _run_cli(task, script, monkeypatch)

    assert exit_info.value.code == 0
    assert calls == []


@pytest.mark.parametrize("task,script,mode,port", SCRIPTS)
def test_validated_defaults_reach_serve(
    task: str,
    script: str,
    mode: str,
    port: int,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script_module(task, script)
    calls = _record_serve_calls(monkeypatch, module)
    repository = tmp_path / "repo"
    (repository / "data").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", [script, "--project-root", str(repository)])

    _run_cli(task, script, monkeypatch)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (task, mode)
    assert kwargs["port"] == port
    values = kwargs["values"]
    project = repository.resolve()
    assert values == {
        "project_root": project,
        "data_root": project / "data",
        "outputs_root": project / "outputs" / task,
        "checkpoints_root": project / "ckpt" / task,
    }


@pytest.mark.parametrize("task,script,mode,port", SCRIPTS)
def test_explicit_path_options_override_defaults(
    task: str,
    script: str,
    mode: str,
    port: int,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script_module(task, script)
    calls = _record_serve_calls(monkeypatch, module)
    repository = tmp_path / "repo"
    (repository / "data").mkdir(parents=True)
    custom_data = tmp_path / "custom-data"
    custom_data.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            script,
            "--project-root",
            str(repository),
            "--data-root",
            str(custom_data),
            "--outputs-root",
            str(tmp_path / "out"),
            "--checkpoints-root",
            str(tmp_path / "ckpt"),
        ],
    )

    _run_cli(task, script, monkeypatch)

    assert len(calls) == 1
    values = calls[0][1]["values"]
    assert values["data_root"] == custom_data.resolve()
    assert values["outputs_root"] == (tmp_path / "out").resolve()
    assert values["checkpoints_root"] == (tmp_path / "ckpt").resolve()


@pytest.mark.parametrize("task,script,mode,port", SCRIPTS)
def test_invalid_root_is_rejected_before_serve(
    task: str,
    script: str,
    mode: str,
    port: int,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script_module(task, script)
    calls = _record_serve_calls(monkeypatch, module)
    monkeypatch.setattr(
        sys,
        "argv",
        [script, "--project-root", str(tmp_path / "missing")],
    )

    with pytest.raises(PathContractError):
        _run_cli(task, script, monkeypatch)

    assert calls == []


@pytest.mark.parametrize("valid", [True, False])
def test_ball_pose_review_path_is_checked_before_serving(tmp_path, monkeypatch, valid) -> None:
    module = _script_module("ball_detection", "review_dataset")
    calls = _record_serve_calls(monkeypatch, module)
    (tmp_path / "data").mkdir()
    poses = tmp_path / ("data/poses" if valid else "missing-poses")
    if valid:
        poses.mkdir()
    monkeypatch.setattr(sys, "argv", ["review_dataset", "--project-root", str(tmp_path),
                                     "--play-poses", str(poses)])
    if valid:
        _run_cli("ball_detection", "review_dataset", monkeypatch)
        assert calls[0][1]["values"]["play_poses"] == poses
    else:
        with pytest.raises(PathContractError):
            _run_cli("ball_detection", "review_dataset", monkeypatch)
        assert calls == []
