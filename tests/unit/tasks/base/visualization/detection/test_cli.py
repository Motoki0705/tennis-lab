"""Coverage for public detection commands and their validated task handlers.

Each task handler owns its ``argparse`` parser and validates its
module-level ``NonHydraPathBoundary`` before the shared launcher imports a task
service, so these tests pin both the runtime ordering and the source-level
boundary binding the configuration audit discovers.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from src.utils.configuration import PathContractError
from src.utils.configuration.inventory import DEFAULT_AUDIT_INVENTORY, BoundaryKind
from tests.support.configuration_discovery import discover_script_boundaries

SCRIPTS: tuple[tuple[str, str, str, int], ...] = (
    ("ball_detection", "review_dataset", "review", 8776),
    ("ball_detection", "inference_ui", "inference", 8777),
    ("court_detection", "review_dataset", "review", 8774),
    ("court_detection", "inference_ui", "inference", 8775),
)

_NON_HYDRA_VALIDATOR = "src.utils.configuration.paths.NonHydraPathBoundary.validate"


def _script_module(task: str, script: str) -> ModuleType:
    if task == "ball_detection":
        handler = {"review_dataset": "review", "inference_ui": "inference"}[script]
        return importlib.import_module(f"src.tasks.ball_detection.visualization.{handler}.cli")
    return importlib.import_module(f"src.tasks.{task}.scripts.{script}")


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


def test_detection_scripts_bind_their_inventory_boundary(tmp_path: Path) -> None:
    modules = [_script_module(task, script).__name__ for task, script, _, _ in SCRIPTS]
    discovered = {
        (boundary.module, boundary.callable_name): boundary
        for boundary in discover_script_boundaries(
            tmp_path,
            *modules,
            "src.tasks.ball_detection.scripts.review",
            "src.tasks.base.visualization.detection.cli",
        )
    }
    inventory = {
        (boundary.module, boundary.callable_name): boundary
        for boundary in DEFAULT_AUDIT_INVENTORY.boundaries
    }

    for task, script, _mode, _port in SCRIPTS:
        key = (_script_module(task, script).__name__, "main")
        source = discovered[key]
        declared = inventory[key]
        assert source.kind is BoundaryKind.ARGPARSE
        assert source.validator_key == f"{task}.{script}"
        assert source.validator_callable == _NON_HYDRA_VALIDATOR
        assert source.executable_module == (task != "ball_detection")
        assert (
            source.kind,
            source.validator_key,
            source.validator_callable,
            source.executable_module,
        ) == (
            declared.kind,
            declared.validator_key,
            declared.validator_callable,
            declared.executable_module,
        )

    router = discovered[("src.tasks.ball_detection.scripts.review", "main")]
    assert router.executable_module
    assert router.routes == (
        ("mode", "dataset", "src.tasks.ball_detection.visualization.review.cli"),
        ("mode", "inference", "src.tasks.ball_detection.visualization.inference.cli"),
    )
    assert {entry[0] for entry in router.delegated_boundaries} == {
        _script_module("ball_detection", script).__name__
        for script in ("review_dataset", "inference_ui")
    }
    assert ("src.tasks.base.visualization.detection.cli", "serve") not in discovered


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
