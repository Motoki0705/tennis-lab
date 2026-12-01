"""Put the testing binary into an explicitly prepared checkout or generation."""

from pathlib import Path
from shutil import copy2

REGISTRY_BINARY = Path(__file__).resolve().parents[3] / ".native/bin/tl-registry"


def place_registry(root: Path) -> None:
    target = root / ".native/bin/tl-registry"
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(REGISTRY_BINARY, target)
