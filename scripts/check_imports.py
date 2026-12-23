"""Find imports of repository modules or names that do not exist, without importing them.

Ruff checks one file at a time, and the commit hook runs mypy with
``--follow-imports=skip``, so a renamed function or a deleted module can leave broken
imports in files that no unit test loads. This check parses every file once, including
``scripts``, ``.agents`` and ``.spin``, which ``spin typecheck --cross-module`` leaves out,
and compares the imports with the definitions.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNED = ("src", "scripts", "tests", ".agents", ".spin")
# Packages importable from the repository root. Imports of anything else are not checked.
PACKAGES = frozenset({"src", "scripts", "tests"})
SKIPPED_DIRECTORIES = frozenset({"__pycache__", "node_modules"})
# Files whose broken imports are accepted until their owner decides what to do with them.
# An entry that is no longer broken fails the check, so this list can only shrink.
KNOWN_BROKEN = {
    "tests/support/synthetic_data_generation/composed_nht.py": (
        "unused helper for a removed renderer API; its deletion awaits the owner"
    ),
}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclass(frozen=True)
class Reference:
    """One use of a repository module; ``name`` is None for ``import module``."""

    line: int
    module: str
    name: str | None


@dataclass(frozen=True)
class Source:
    path: str
    module: str
    names: frozenset[str]
    open_ended: bool  # A star import or module __getattr__ can define any name.
    references: tuple[Reference, ...]


def _targets(node: ast.expr) -> Iterator[str]:
    return (item.id for item in ast.walk(node) if isinstance(item, ast.Name))


def _module_scope(body: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield statements run at import time, including those inside if/try/with/for."""
    for node in body:
        yield node
        if isinstance(node, _SCOPES):
            continue
        for field in ("body", "orelse", "finalbody"):
            yield from _module_scope(getattr(node, field, ()))
        for handler in getattr(node, "handlers", ()):
            yield from _module_scope(handler.body)
        for case in getattr(node, "cases", ()):
            yield from _module_scope(case.body)


def _definitions(tree: ast.Module) -> tuple[frozenset[str], bool]:
    names: set[str] = {"__name__", "__file__", "__doc__", "__path__", "__spec__"}
    open_ended = False
    for node in _module_scope(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            open_ended |= node.name == "__getattr__"
        elif isinstance(node, ast.Import):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            open_ended |= any(alias.name == "*" for alias in node.names)
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            names.update(name for item in node.targets for name in _targets(item))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            names.update(_targets(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names.update(_targets(item.optional_vars))
    for child in ast.walk(tree):
        if isinstance(child, ast.Global):
            names.update(child.names)
        elif isinstance(child, ast.NamedExpr):
            names.add(child.target.id)
    return frozenset(names), open_ended


def _imported_module(node: ast.ImportFrom, module: str, is_package: bool) -> str:
    if not node.level:
        return node.module or ""
    parts = module.split(".")
    keep = len(parts) - node.level + (1 if is_package else 0)
    return ".".join([*parts[:keep], *([node.module] if node.module else [])])


def _references(tree: ast.Module, module: str, is_package: bool) -> list[Reference]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [Reference(node.lineno, a.name, None) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            source = _imported_module(node, module, is_package)
            found += [Reference(node.lineno, source, alias.name) for alias in node.names]
    return [item for item in found if item.module.split(".")[0] in PACKAGES]


def read_source(root: Path, path: Path) -> Source:
    relative = path.relative_to(root)
    parts = list(relative.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    module = ".".join(parts[:-1] if is_package else parts)
    tree = ast.parse(path.read_bytes(), filename=str(relative))
    names, open_ended = _definitions(tree)
    references = tuple(_references(tree, module, is_package))
    return Source(relative.as_posix(), module, names, open_ended, references)


def python_files(root: Path) -> list[Path]:
    files = []
    for name in SCANNED:
        for directory, folders, entries in os.walk(root / name):
            folders[:] = sorted(set(folders) - SKIPPED_DIRECTORIES)
            files += [Path(directory, e) for e in sorted(entries) if e.endswith(".py")]
    return files


def broken_imports(sources: Sequence[Source]) -> list[str]:
    modules = {source.module: source for source in sources}
    packages = {
        module.rsplit(".", depth)[0]
        for module in modules
        for depth in range(1, module.count(".") + 1)
    }
    problems = []
    for source in sources:
        for item in source.references:
            place = f"{source.path}:{item.line}"
            target = modules.get(item.module)
            if target is None and item.module not in packages:
                problems.append(f"{place}: module {item.module} does not exist")
                continue
            if item.name is None or item.name == "*":
                continue
            submodule = f"{item.module}.{item.name}"
            if submodule in modules or submodule in packages:
                continue
            if target is None or not (target.open_ended or item.name in target.names):
                problems.append(f"{place}: {item.module} does not define {item.name}")
    return problems


def _read(arguments: tuple[Path, Path]) -> Source:
    return read_source(*arguments)


def unaccepted(problems: Sequence[str], accepted: Iterable[str]) -> list[str]:
    """Drop accepted files, and report accepted files that have no broken import."""
    remaining, stale = [], set(accepted)
    for problem in problems:
        path = problem.partition(":")[0]
        stale.discard(path)
        if path not in accepted:
            remaining.append(problem)
    return remaining + [
        f"{path}: has no broken import; remove it from KNOWN_BROKEN"
        for path in sorted(stale)
    ]


def check(root: Path, *, workers: int = 1) -> tuple[int, list[str]]:
    """Return the number of files read and the broken imports among them."""
    arguments = [(root, path) for path in python_files(root)]
    if workers == 1:
        sources = [_read(item) for item in arguments]
    else:
        with ProcessPoolExecutor(workers) as executor:
            sources = list(executor.map(_read, arguments, chunksize=64))
    return len(sources), broken_imports(sources)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    count, problems = check(root, workers=args.workers)
    if root == REPO_ROOT:
        problems = unaccepted(problems, KNOWN_BROKEN)
    if not count:
        print(f"No Python files under {args.root}", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    print(f"Checked imports in {count} files: {len(problems)} broken")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
