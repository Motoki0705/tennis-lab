"""Keep the production dependency group and unit templates self-contained."""

from __future__ import annotations

import ast
import configparser
import importlib.metadata
import re
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT

UNITS = PROJECT_ROOT / "src/tennis_web/deployment/systemd"
WEB = PROJECT_ROOT / "src/tennis_web/backend"
ANALYTICS = PROJECT_ROOT / "src/tennis_scene/analytics"
# What production runs, plus the migration scripts that Alembic loads by path.
ENTRY_POINTS = (
    WEB / "app.py",
    WEB / "admin/__main__.py",
    ANALYTICS / "__main__.py",
    *(WEB / "migrations").rglob("*.py"),
    *(ANALYTICS / "db/migrations").rglob("*.py"),
)


def _imports(path: Path) -> Iterator[str]:
    """Names imported when the module loads, and at any time inside the Web API."""
    pending: list[ast.AST] = [ast.parse(path.read_text(encoding="utf-8"))]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None and node.level == 0, f"relative import in {path}"
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            pending.extend(node.orelse)
        elif not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or path.is_relative_to(WEB):
            pending.extend(ast.iter_child_nodes(node))


def _files(module: str) -> Iterator[Path]:
    parts = module.split(".")
    for length in range(1, len(parts) + 1):
        stem = PROJECT_ROOT.joinpath(*parts[:length])
        for path in (stem / "__init__.py", stem.with_suffix(".py")):
            if path.is_file():
                yield path


def _third_party_imports() -> dict[str, Path]:
    found: dict[str, Path] = {}
    seen: set[Path] = set()
    pending = list(ENTRY_POINTS)
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for module in _imports(path):
            top = module.partition(".")[0]
            if top == "src":
                pending.extend(_files(module))
            elif top not in sys.stdlib_module_names:
                found.setdefault(top, path)
    return found


def _locked_distributions(*groups: str) -> set[str]:
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages: dict[str, list[dict[str, object]]] = {}
    for package in lock["package"]:
        packages.setdefault(package["name"], []).append(package)
    [project] = packages["tennis-lab"]
    pending = [item for group in groups for item in project["dev-dependencies"][group]]  # type: ignore[index]
    found: set[str] = set()
    while pending:
        name = pending.pop()["name"]
        if name not in found:
            found.add(name)
            for package in packages[name]:
                pending.extend(package.get("dependencies", []))  # type: ignore[arg-type]
    return found


def test_production_groups_install_everything_the_api_and_its_clis_import() -> None:
    installed = importlib.metadata.packages_distributions()
    locked = _locked_distributions("web", "cpu")
    imports = _third_party_imports()
    assert {"fastapi", "sqlalchemy", "alembic", "torch"} <= imports.keys()
    missing = {
        name: str(path.relative_to(PROJECT_ROOT))
        for name, path in imports.items()
        if not {re.sub(r"[-_.]+", "-", item).lower() for item in installed[name]} & locked
    }
    assert missing == {}


def _unit(name: str) -> configparser.ConfigParser:
    unit = configparser.ConfigParser(interpolation=None)
    unit.optionxform = str  # type: ignore[assignment, method-assign]
    unit.read_string((UNITS / name).read_text(encoding="utf-8"))
    return unit


def test_api_unit_imports_only_from_the_active_release() -> None:
    service = _unit("tennis-web-production-api.service")["Service"]
    current = "%h/.config/tennis-web-production/current"
    assert service["WorkingDirectory"] == current
    # Without a leading "-", a missing file fails the unit instead of being ignored.
    assert service["EnvironmentFile"] == "%h/.config/tennis-web-production/api.env"
    assert service["Restart"] == "on-failure"
    command = service["ExecStart"].split()
    assert command[:4] == [f"{current}/.venv/bin/python", "-m", "uvicorn", "src.tennis_web.backend.app:app"]
    assert command[command.index("--port") + 1] == "${TENNIS_WEB_API_PORT}"
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert {"PYTHONPATH", "PYTHONHOME"} <= set(service["UnsetEnvironment"].split())


@pytest.mark.parametrize("name", [path.name for path in sorted(UNITS.iterdir())])
def test_units_name_only_user_manager_dependencies_and_no_private_values(name: str) -> None:
    unit = _unit(name)
    ordered = [unit["Unit"].get(key, "") for key in ("After", "Before", "Wants", "Requires")]
    assert set(" ".join(ordered).split()) <= {path.name for path in UNITS.iterdir()}
    assert unit["Install"]["WantedBy"] == "default.target"
    text = (UNITS / name).read_text(encoding="utf-8")
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-|https?://|postgres(?:ql)?[:+]|/home/", text)
