"""Verify the installed ops dependencies against the candidate's uv.lock."""

from __future__ import annotations

import platform
import tomllib
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from typing import Any

# Imports used by ops entrypoints and their command bodies, including lazy imports.
# The lock supplies their versions and transitive requirements for this platform.
OPS_DISTRIBUTIONS = (
    "fastapi",
    "jsonschema",
    "markdown-it-py",
    "packaging",
    "pillow",
    "pydantic",
    "pytest",
    "pytest-xdist",
    "pyyaml",
    "requests",
    "uvicorn",
)


class DependencyMismatch(ValueError):
    pass


def locked_versions(code_root: Path) -> dict[str, str]:
    try:
        from packaging.markers import Marker
        from packaging.specifiers import SpecifierSet
    except ModuleNotFoundError as exc:
        raise DependencyMismatch(
            "packaging is required in the shared environment"
        ) from exc

    with (code_root / "uv.lock").open("rb") as stream:
        lock = tomllib.load(stream)
    if lock.get("version") != 1:
        raise ValueError("unsupported uv.lock format")
    if not SpecifierSet(lock["requires-python"]).contains(
        platform.python_version(), prereleases=True
    ):
        raise DependencyMismatch(
            "shared Python does not satisfy uv.lock requires-python"
        )

    packages = defaultdict[str, list[dict[str, Any]]](list)
    for package in lock["package"]:
        markers = package.get("resolution-markers", [])
        if not markers or any(Marker(marker).evaluate() for marker in markers):
            packages[package["name"]].append(package)
    pending: list[dict[str, Any]] = [{"name": name} for name in OPS_DISTRIBUTIONS]
    expected: dict[str, str] = {}
    while pending:
        requirement = pending.pop()
        name = requirement["name"]
        matches = [
            row
            for row in packages[name]
            if all(
                row[key] == requirement[key]
                for key in ("version", "source")
                if key in requirement
            )
        ]
        if len(matches) != 1:
            raise ValueError(f"uv.lock must select one applicable version for {name}")
        package = matches[0]
        if name in expected:
            if expected[name] != package["version"]:
                raise ValueError(f"conflicting uv.lock versions for {name}")
            continue
        expected[name] = package["version"]
        pending.extend(
            dep
            for dep in package.get("dependencies", [])
            if "marker" not in dep or Marker(dep["marker"]).evaluate()
        )

    return expected


def check(code_root: Path) -> int:
    expected = locked_versions(code_root)
    from packaging.version import Version

    mismatches = []
    for name, pinned in sorted(expected.items()):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            mismatches.append(f"{name}: requires {pinned}, missing")
        else:
            if Version(installed) != Version(pinned):
                mismatches.append(f"{name}: requires {pinned}, installed {installed}")
    if mismatches:
        raise DependencyMismatch(", ".join(mismatches))
    return len(expected)
