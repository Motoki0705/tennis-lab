import importlib
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / ".agents/skills/tennis-colab/scripts"))
    return importlib.import_module("colab_core"), importlib.import_module(
        "colab_remote"
    )
