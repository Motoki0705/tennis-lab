"""Import boundaries for tennis-scene runtime configuration."""

from __future__ import annotations

import ast
import subprocess
import sys
from importlib.util import resolve_name
from textwrap import dedent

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


def test_configuration_imports_keep_saved_batch_and_visualization_isolated() -> None:
    script = dedent("""
        import importlib
        import sys

        pipeline = "src.tennis_scene.configuration.pipeline"
        importlib.import_module("src.tennis_scene.multiview_scene.configuration")
        unexpected = sys.modules.keys() & {
            pipeline,
            "src.tennis_scene.configuration.dataset",
            "src.submodules.models.ecpose.runtime",
            "src.submodules.models.fasthmr.assets",
            "src.tennis_scene.pipeline.components.ball_detection",
        }
        assert not unexpected, sorted(unexpected)

        importlib.import_module(pipeline)
        renderers = {
            name
            for name in sys.modules
            if name in {"matplotlib.pyplot", "src.utils.rendering"}
            or name.startswith("src.utils.rendering.")
            or (name.startswith("src.") and "visualization" in name.split("."))
        }
        assert not renderers, sorted(renderers)
    """)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
