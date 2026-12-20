"""Process-exit tests for the tennis-scene dataset generation entrypoint."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.structured_dataset import (
    structured_dataset as structured_dataset,
)

_EXIT_CODE_ENV = "TENNIS_LAB_GENERATE_DATASET_TEST_EXIT_CODE"
_ENTRYPOINT_HARNESS = f"""
import os
import runpy
from unittest.mock import patch


def fake_hydra_main(*args, **kwargs):
    del args, kwargs

    def decorate(function):
        del function
        return lambda: int(os.environ[{_EXIT_CODE_ENV!r}])

    return decorate


with (
    patch("src.utils.hydra.hydra_main", fake_hydra_main),
    patch("src.utils.hydra.register_boundary_validator", lambda *args: None),
):
    runpy.run_module(
        "src.tennis_scene.scripts.generate_dataset",
        run_name="__main__",
    )
"""


@pytest.mark.parametrize("expected_exit_code", [0, 1])
def test_generate_dataset_cli_propagates_main_result(
    expected_exit_code: int,
) -> None:
    environment = {
        **os.environ,
        _EXIT_CODE_ENV: str(expected_exit_code),
    }

    completed = subprocess.run(
        [sys.executable, "-c", _ENTRYPOINT_HARNESS],
        cwd=PROJECT_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == expected_exit_code, completed.stderr


def test_real_hydra_cli_fails_when_a_clip_fails(
    structured_dataset: Path,
) -> None:
    harness = """
import runpy
from types import SimpleNamespace
from unittest.mock import patch
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator

def fail(**kwargs):
    raise ValueError("deliberate clip failure")

def no_export():
    raise AssertionError("A failed clip must not reach publication")

with patch.object(TennisSceneOrchestrator, "from_runtime_config",
                  return_value=SimpleNamespace(run=fail, publication_identity=lambda: {"test": "fixed"}, last_receipt={},
                                               completed_scene_export=no_export, require_match_shared_stores=lambda _: None)):
    runpy.run_module("src.tennis_scene.scripts.generate_dataset", run_name="__main__")
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            harness,
            f"paths.data_root={structured_dataset.parent}",
            f"paths.checkpoint_root={structured_dataset.parent / 'ckpt'}",
            f"paths.output_root={structured_dataset.parent / 'logs'}",
            "match_directory=match_001",
            'pipeline_overrides=["event_detection.method=rule"]',
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "deliberate clip failure" in completed.stdout + completed.stderr
