from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-codetr-dinov3-detection"
)


@pytest.fixture(scope="module")
def adapter():
    # Loading the run as a module must work with no upstream packages installed.
    before = sys.path.copy()
    cuda_initialized = torch.cuda.is_initialized()
    namespace = runpy.run_path(str(RUN / "codino.py"))
    assert sys.path == before
    assert torch.cuda.is_initialized() == cuda_initialized
    return SimpleNamespace(**namespace)
