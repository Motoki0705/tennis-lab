"""Import boundaries for tennis-scene runtime configuration."""

from __future__ import annotations

import ast
from importlib.util import resolve_name

import pytest

from src.utils.paths import PROJECT_ROOT

_PACKAGE = "src.tennis_scene.configuration"
_CONFIGURATION = PROJECT_ROOT.joinpath(*_PACKAGE.split("."))


def test_configuration_package_contains_only_a_docstring() -> None:
    tree = ast.parse((_CONFIGURATION / "__init__.py").read_bytes())
    assert len(tree.body) == 1 and ast.get_docstring(tree) is not None


@pytest.mark.parametrize(
    ("name", "allowed_dependencies"),
    [
        ("common", set()),
        ("pipeline", {"common", "dataset"}),
        ("human_annotation", {"common"}),
        ("dataset", {"common"}),
        ("visualization", {"common"}),
        ("blender", {"common"}),
    ],
)
def test_configuration_module_imports_only_related_settings(
    name: str, allowed_dependencies: set[str]
) -> None:
    tree = ast.parse((_CONFIGURATION / f"{name}.py").read_bytes())
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = resolve_name("." * node.level + (node.module or ""), _PACKAGE)
            imports.add(target)
            if target == _PACKAGE:
                imports.update(f"{target}.{alias.name}" for alias in node.names)

    prefix = f"{_PACKAGE}."
    dependencies = {
        dependency.removeprefix(prefix).split(".", maxsplit=1)[0]
        for dependency in imports
        if dependency.startswith(prefix)
    }
    assert dependencies <= allowed_dependencies
