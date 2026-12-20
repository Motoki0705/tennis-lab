from __future__ import annotations

import runpy
from collections.abc import Callable
from typing import Any, cast

import pytest

from src.utils.paths import PROJECT_ROOT


@pytest.fixture
def exporter() -> Callable[..., dict[str, Any]]:
    script = runpy.run_path(str(PROJECT_ROOT / "scripts/export_detector_weights.py"))
    return cast(Callable[..., dict[str, Any]], script["export_checkpoint"])
