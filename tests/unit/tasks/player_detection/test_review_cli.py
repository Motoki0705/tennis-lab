"""The review CLI validates read-only roots before starting its server."""

from __future__ import annotations

from pathlib import Path

from src.tasks.player_detection.scripts import review_dataset
from src.utils.configuration.inventory import EXPECTED_RUNTIME_BOUNDARIES, BoundaryKind
from tests.support.configuration_discovery import discover_script_boundaries


def test_review_cli_has_one_discoverable_validated_boundary(tmp_path: Path) -> None:
    module = "src.tasks.player_detection.scripts.review_dataset"
    boundary = next(item for item in EXPECTED_RUNTIME_BOUNDARIES if item.module == module)
    assert boundary.kind == BoundaryKind.ARGPARSE
    assert boundary.executable_module
    assert boundary.validator_key == review_dataset.PATH_BOUNDARY.name
    discovered = discover_script_boundaries(tmp_path, module)
    assert any(item.module == module and item.callable_name == "main" for item in discovered)
    assert {field.name for field in review_dataset.PATH_BOUNDARY.fields} == {"project_root", "data_root"}
