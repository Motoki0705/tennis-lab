"""Shared source dependencies belong to one discovery snapshot."""

from pathlib import Path

from src.utils.configuration.contracts import (
    RuntimeBoundaryReference,
    discover_boundary_authorities,
)


def test_shared_reexport_is_resolved_again_after_source_changes(tmp_path: Path) -> None:
    root = tmp_path / "src"
    package = root / "pkg"
    package.mkdir(parents=True)
    (root / "entry.py").write_text(
        "from src.pkg import check\n"
        "def helper(): check()\n"
        "def first(): helper()\n"
        "def second(): helper()\n"
    )
    (package / "rules.py").write_text("def old(): pass\ndef new(): pass\n")
    boundaries = [
        RuntimeBoundaryReference(name, "src.entry", name, None, None)
        for name in ("first", "second")
    ]
    for target in ("old", "new"):
        (package / "__init__.py").write_text(
            f"from src.pkg.rules import {target} as check\n"
        )
        result = discover_boundary_authorities(root, boundaries, ())
        for entry in ("first", "second"):
            assert set(result[entry].semantic_authorities) == {
                f"src.entry.{entry}",
                "src.entry.helper",
                f"src.pkg.rules.{target}",
            }
