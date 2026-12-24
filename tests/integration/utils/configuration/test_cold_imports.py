"""Cold imports stay light, and the catalog then loads every adapter."""

import subprocess
import sys

import pytest

from src.utils.paths import PROJECT_ROOT

_SCRIPT = """
import ast
import sys

parse = ast.parse
def refuse(*args, **kwargs):
    raise AssertionError("importing configuration modules parsed source")
ast.parse = refuse
{imports}
ast.parse = parse

domains = ("src.tasks.", "src.tennis_scene.", "src.synthetic_data_generation.")
loaded = sorted(name for name in sys.modules if name.startswith(domains))
assert not loaded, f"importing configuration modules loaded adapters: {{loaded}}"
assert src.utils.configuration.catalog.source_contract_declarations().all_symbols
assert src.utils.configuration.catalog.boundary_contracts()
"""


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
    """Every adapter loads after either module, but only once the catalog is used."""
    imports = "\n".join(f"import {module}" for module in modules)
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(imports=imports)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        # Building the catalog from cold takes about 25 s of CPU time.
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
