"""Auto modules never reach the outcome GT through any chain of imports."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
# Auto inference: the scene pipeline and the point outcome Auto rows.
AUTO_ENTRIES = (
    "src.tennis_scene.pipeline",
    "src.tennis_scene.analytics.point_outcome.inputs",
    "src.tennis_scene.analytics.point_outcome.rules",
    "src.tennis_scene.analytics.point_outcome.auto_score",
)
GT_MODULES = (
    "src.tennis_scene.analytics.outcome_gt",
    "src.tennis_scene.analytics.statistics_outcome_gt",
    "src.tennis_scene.analytics.db.outcome_gt",
    "src.tennis_scene.analytics.point_outcome.ground_truth",
)


def _entry_files(module: str) -> list[Path]:
    base = ROOT.joinpath(*module.split("."))
    return sorted(base.rglob("*.py")) if base.is_dir() else [base.with_suffix(".py")]


def _loaded_files(module: str) -> list[Path]:
    """The files Python runs to import a module: its packages, then the module."""
    parts = module.split(".")
    files = [ROOT.joinpath(*parts[:end], "__init__.py") for end in range(1, len(parts))]
    base = ROOT.joinpath(*parts)
    files.append(base / "__init__.py" if base.is_dir() else base.with_suffix(".py"))
    return [file for file in files if file.is_file()]


def _module(file: Path) -> str:
    parts = file.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(file: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in found if name.startswith("src.")}


def _closure(entries: tuple[str, ...]) -> dict[str, str]:
    """Every reachable module, mapped to the module that first imported it."""
    seen: dict[str, str] = {}
    pending = [(file, "<entry>") for entry in entries for file in _entry_files(entry)]
    while pending:
        file, parent = pending.pop()
        name = _module(file)
        if name in seen:
            continue
        seen[name] = parent
        for imported in _imports(file):
            pending.extend((target, name) for target in _loaded_files(imported))
    return seen


def test_auto_entries_exist_and_never_import_the_outcome_gt() -> None:
    for entry in AUTO_ENTRIES:
        assert all(file.is_file() for file in _entry_files(entry)), entry
    reachable = _closure(AUTO_ENTRIES)
    leaks = {
        module: parent
        for module, parent in reachable.items()
        if any(module == gt or module.startswith(f"{gt}.") for gt in GT_MODULES)
    }
    assert leaks == {}


def test_the_boundary_detects_a_module_that_reads_the_gt() -> None:
    reachable = _closure(("src.tennis_scene.analytics.statistics",))
    assert "src.tennis_scene.analytics.statistics_outcome_gt" in reachable
