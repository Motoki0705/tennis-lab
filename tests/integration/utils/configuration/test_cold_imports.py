"""Cold imports exercise catalog construction and all configuration adapters."""

import subprocess
import sys

import pytest

from src.utils.paths import PROJECT_ROOT


@pytest.mark.parametrize(
    "modules",
    [
        ("src.utils.configuration.audit", "src.utils.configuration.catalog"),
        ("src.utils.configuration.catalog", "src.utils.configuration.audit"),
    ],
)
def test_configuration_modules_import_cold_in_either_order(
    modules: tuple[str, str],
) -> None:
    imports = "; ".join(f"import {module}" for module in modules)
    result = subprocess.run(
        [sys.executable, "-c", imports],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        # A cold catalog import took 90 s on the original CPU baseline.
        timeout=180,
    )

    assert result.returncode == 0, result.stdout + result.stderr
