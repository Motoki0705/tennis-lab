"""Exercise discovery against real CLI source without scanning unrelated tasks."""

from pathlib import Path
from shutil import copyfile

from src.utils.configuration.discovery import (
    DiscoveredRuntimeBoundary,
    discover_runtime_boundaries,
)
from src.utils.paths import PROJECT_ROOT


def discover_script_boundaries(
    tmp_path: Path, *modules: str
) -> tuple[DiscoveredRuntimeBoundary, ...]:
    for module in modules:
        relative = Path(*module.split(".")).with_suffix(".py")
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(PROJECT_ROOT / relative, target)
    boundaries: tuple[DiscoveredRuntimeBoundary, ...] = discover_runtime_boundaries(
        tmp_path / "src"
    )
    return boundaries
