"""Parsed source modules for every inspector of configuration declarations.

The repository parses into millions of syntax nodes. An inspector takes one
module at a time and keeps only what it extracted, so several inspectors can
share one pass without holding every tree in memory. Nothing is cached between
passes or on disk: a later pass always reads current source.
"""

from __future__ import annotations

import ast
import gc
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "SourceModule",
    "iter_source_modules",
    "parse_source",
    "parse_source_module",
    "source_module_name",
]


@dataclass(frozen=True, slots=True)
class SourceModule:
    """One source file as read, with its freshly parsed tree."""

    name: str
    path: Path
    text: str
    tree: ast.Module


def source_module_name(source_root: Path, path: Path) -> str:
    """Return the import path for ``path`` below an absolute ``src`` root."""
    return ".".join(path.relative_to(source_root.parent).with_suffix("").parts)


def parse_source(text: str, filename: str) -> ast.Module:
    """Parse ``text`` without cyclic garbage collection in the middle.

    A new tree has no cycles to find, but its thousands of nodes would trigger
    collections that scan every live object in the process, doubling the cost.
    """
    collecting = gc.isenabled()
    gc.disable()
    try:
        return ast.parse(text, filename=filename)
    finally:
        if collecting:
            gc.enable()


def parse_source_module(source_root: Path, path: Path) -> SourceModule:
    """Parse one file below ``source_root``."""
    text = path.read_text(encoding="utf-8")
    return SourceModule(
        name=source_module_name(source_root, path),
        path=path,
        text=text,
        tree=parse_source(text, str(path)),
    )


def iter_source_modules(source_root: Path) -> Iterator[SourceModule]:
    """Parse every Python file below ``source_root`` once, in path order."""
    for path in sorted(source_root.rglob("*.py")):
        yield parse_source_module(source_root, path)
