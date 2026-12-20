from __future__ import annotations

import runpy
from pathlib import Path

_RUNS = Path(__file__).resolve().parents[3] / "knowledge/runs"


_SCRIPT = runpy.run_path(str(_RUNS / "run-meiji-player-model-comparison/rfdetr.py"))
