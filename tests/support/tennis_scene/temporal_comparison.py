import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-temporal-detr-detection"
)


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN))
    return SimpleNamespace(
        **{
            name: importlib.import_module(name)
            for name in (
                "baseline_inputs",
                "codino_speed",
                "compare_pt16",
                "compare_trt16",
                "paired_speed",
                "pareto",
                "protocol",
                "recall_audit",
                "render_overlay",
                "sequence_contract",
            )
        }
    )
