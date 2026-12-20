from __future__ import annotations

from pathlib import Path

from src.tasks.court_side.review.diagnostics import SavedDiagnostics
from src.tasks.court_side.review.store import StoreCase
from tests.unit.tasks.court_side.review.conftest import (
    saved_diagnostics as saved_diagnostics,
)
from tests.unit.tasks.court_side.review.conftest import stored_case as stored_case


def test_saved_scores_and_non_scored_states(
    stored_case: Path, saved_diagnostics: Path
) -> None:
    diagnosis = SavedDiagnostics(saved_diagnostics, StoreCase(stored_case))
    assert diagnosis.frame(2)["scores"]["costs"] == [0.2, 0.8]
    assert diagnosis.frame(2)["scores"]["cameras"] == ["cam0", "cam1"]
    assert diagnosis.frame(0) == {"state": "fewer_than_two_views", "scores": None}
    assert diagnosis.frame(1) == {"state": "not_sampled", "scores": None}
