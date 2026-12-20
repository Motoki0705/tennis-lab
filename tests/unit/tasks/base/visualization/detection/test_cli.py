"""Coverage for public detection commands and their validated task handlers.

Each task handler owns its ``argparse`` parser and validates its
module-level ``NonHydraPathBoundary`` before the shared launcher imports a task
service, so these tests pin both the runtime ordering and the source-level
boundary binding the configuration audit discovers.
"""

from __future__ import annotations

from pathlib import Path

from src.utils.configuration.inventory import DEFAULT_AUDIT_INVENTORY, BoundaryKind
from tests.support.configuration_discovery import discover_script_boundaries
from tests.support.tasks.detection_cli import SCRIPTS, _script_module

_NON_HYDRA_VALIDATOR = "src.utils.configuration.paths.NonHydraPathBoundary.validate"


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
