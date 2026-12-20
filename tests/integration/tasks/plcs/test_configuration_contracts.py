from __future__ import annotations

import subprocess
import sys

import pytest

from src.utils.paths import PROJECT_ROOT


@pytest.mark.parametrize(
    "modules",
    [
        (
            "src.tasks.plcs.configuration",
            "src.tasks.plcs.configuration_contracts",
            "src.tasks.plcs.generate_dataset.config",
        ),
        (
            "src.tasks.plcs.generate_dataset.config",
            "src.tasks.plcs.configuration_contracts",
            "src.tasks.plcs.configuration",
        ),
        (
            "src.tasks.plcs.configuration_contracts",
            "src.tasks.plcs.configuration",
            "src.tasks.plcs.generate_dataset.config",
        ),
    ],
)
def test_plcs_configuration_modules_import_cold_in_either_order(
    modules: tuple[str, ...],
) -> None:
    imports = "; ".join(f"import {module}" for module in modules)
    result = subprocess.run(
        [sys.executable, "-c", imports],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
