"""Test how the E005 breakdown reads the real court and the refused images."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

RUN = Path(__file__).parents[3] / "knowledge/runs/run-court-weak-views"


@pytest.fixture
def breakdown(monkeypatch: pytest.MonkeyPatch) -> Any:
    names = (
        "pipeline_breakdown", "adopt_reconstruction", "adopt", "compare",
        "report", "train", "evaluate",
    )  # fmt: skip
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("pipeline_breakdown")
    for name in names:
        sys.modules.pop(name, None)


@pytest.mark.parametrize(("shift", "expected"), [(400.0, 80.7), (290.0, -29.3)])
def test_margin_includes_the_point_that_the_image_cuts_off(
    breakdown: Any, shift: float, expected: float
) -> None:
    """Seen from above at 20 px a metre, only the court's left edge can leave."""
    points = np.asarray(breakdown.TEMPLATE, float) * 20 + [shift - 209.6, 540]
    uv = [None if x < 0 else [x, y] for x, y in points.tolist()]
    view = {"uv": uv, "width": 1920, "height_px": 1080}
    left = points[:, 0].min()
    assert left == pytest.approx(expected, abs=0.1)
    assert breakdown.true_margin(view) == pytest.approx(left, abs=1e-3)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "refused: outside image only"),
        ({"inliers": 7}, "refused: other"),
        ({"convex": False}, "refused: other"),
        ({"status": "joint_optimization_failed"}, "refused: other"),
    ],
)
def test_refusal_is_blamed_on_the_edge_only_when_nothing_else_failed(
    breakdown: Any, change: dict[str, Any], expected: str
) -> None:
    region = {"status": "ok", "convex": True, "inside_content": False,
              "area_ratio": 0.1, "inliers": 8} | change  # fmt: skip
    row = {"h_px": None, "h_ok": False, "error": f"No Court region meets model support/geometry requirements: {[region]}"}  # fmt: skip
    assert breakdown.outcome(row) == expected


def test_found_courts_are_split_by_position(breakdown: Any) -> None:
    assert breakdown.outcome({"h_px": 2.0, "h_ok": True}) == "correct"
    assert breakdown.outcome({"h_px": 7.0, "h_ok": False}) == "wrong"


def test_paired_errors_keep_wrong_courts_and_drop_refused_images(breakdown: Any) -> None:
    """Every accepted court counts, so a wrong one raises the median."""

    def rows(errors: list[float | None]) -> dict[str, dict[str, Any]]:
        return {str(i): {"clip": f"c{i // 4}", "h_px": e} for i, e in enumerate(errors)}

    base = rows([2.0] * 16 + [None] * 4)
    other = rows([3.0] * 7 + [7.0] * 8 + [None] + [1.0] * 4)
    result = breakdown.paired_medians(base, other)
    assert (result["images"], result["larger"]) == (15, 15)
    assert result["medians"] == [2.0, 7.0]
    low, high = result["interval"]
    assert 1.0 <= low <= high <= 5.0
