"""Check that execution provenance leaves the C21 content comparison intact."""

from __future__ import annotations

from copy import deepcopy
from runpy import run_path
from typing import Any

import pytest

from src.utils.paths import PROJECT_ROOT


def test_c21_parity_filters_generation_before_comparing_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = PROJECT_ROOT / "knowledge/runs/run-i3449-sequence-error-propagation"
    monkeypatch.syspath_prepend(str(run))
    different_sections = run_path(str(run / "control_parity.py"))["c21_different_sections"]
    fixed: dict[str, Any] = {
        "generation": "fixed-head",
        "manual_supplement_sha256": None,
        "metric_snapshots": [
            {
                "numerator": 7,
                "denominator": 11,
                "filters": {
                    "generation": "fixed-head",
                    "confirmation_evidence": {"terminal_event_id": 13},
                },
            }
        ],
    }
    current = deepcopy(fixed)
    current["generation"] = "current-head"
    cell = current["metric_snapshots"][0]
    cell["filters"]["generation"] = "current-head"
    assert different_sections(fixed, current) == []

    cell["filters"]["confirmation_evidence"]["terminal_event_id"] = 19
    del current["manual_supplement_sha256"]
    assert different_sections(fixed, current) == [
        "manual_supplement_sha256", "metric_snapshots",
    ]
