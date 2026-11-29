from __future__ import annotations

import json
from pathlib import Path

import compare
import numpy as np
import pytest
from compare import family_choice, load_selection, recommend
from diagnose import bounded_holes
from measure import match_counts, summarize_oracle


def test_width_changes_location_matches_and_not_scored_denominators() -> None:
    # Known visible on frames 0–4. A verified negative on frame 5 has an output.
    present = np.array([[1, 1, 1, 1, 1, 0]], bool)
    emitted = np.array([[1, 1, 1, 0, 1, 1]], bool)
    raw_emitted = np.array([[1, 1, 0, 1, 1, 1]], bool)
    error = np.array([[4, 10, 20, 0, 3, np.nan]], float)
    raw_error = np.array([[1, 13, 0, 2, 10, np.nan]], float)
    base = {
        "outputs": 5,
        "positives": 5,
        "eligible": 6,
        "outputs_all": 5,
        "camera_frames": 6,
        "present_missing": 1,
        "gross_error": {20: {"count": 0}},
    }
    rows = [
        match_counts(base, error, emitted, raw_error, raw_emitted, present, width)
        for width in (4, 10, 20)
    ]
    assert [r["tp"] for r in rows] == [1, 2, 3]
    assert [r["f1"] for r in rows] == [0.2, 0.4, 0.6]
    assert rows[1]["recovered"] == 1
    assert rows[1]["false_rejected"] == 1
    assert rows[0]["regressed"] == 1
    assert all(
        r["scored_output_rate"] == 5 / 6 and r["gross_error"] == base["gross_error"]
        for r in rows
    )


def test_candidate_upper_bound_distinguishes_raw_misplacement_and_missing_score() -> (
    None
):
    before = np.array([[[0, 1], [0, 1], [1, 0], [1, 0]]], bool)
    after = np.array([[[0, 1], [0, 0], [1, 0], [0, 0]]], bool)
    rates = summarize_oracle(
        before, after, np.array([[1, 0, 1, 1]], bool), np.array([[1, 1, 1, 0]], bool)
    )
    assert rates["top8_before"] == {"hits": 3, "eligible": 3, "rate": 1.0}
    assert rates["top8_after"]["hits"] == 2
    assert rates["raw_wrong_top8_after"] == {"hits": 1, "eligible": 1, "rate": 1.0}


def test_family_choice_guards_both_k_and_recommendation_can_keep_current() -> None:
    clean = {"event_excess": 0, "global_quality": 0.6, "passes_recommendation": False}
    good = {**clean, "global_quality": 0.8, "passes_recommendation": True}
    harmful = {**good, "event_excess": 0.02}
    assert family_choice([("mixed", good, harmful), ("clean", clean, clean)]) == "clean"
    rows = dict.fromkeys(compare.CONDITIONS[2:], clean)
    assert recommend(rows) == "C"
    rows["W8"], rows["G8"] = good, good
    assert recommend(rows) == "W8"


def test_only_short_bracketed_gaps_qualify() -> None:
    observed = np.array([0, 1, 0, 0, 1, 0, 1, 0], bool)
    timestamps = np.array([0.0, 0.01, 0.05, 0.10, 0.15, 0.30, 0.36, 0.40])
    assert bounded_holes(observed, timestamps).tolist() == [
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_test_gate_checks_committed_choice_before_receipt_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = tmp_path / "selection.json"
    freeze.write_text(json.dumps({"code": {"sha": "expected"}}))
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    monkeypatch.setattr(compare, "SELECTION_FILE", freeze)
    monkeypatch.setattr(compare, "git", lambda *args: "")
    with pytest.raises(ValueError, match="Commit the val selection"):
        load_selection(tmp_path, "revision", {"sha": "expected"})
    (tmp_path / "val").mkdir()
    (tmp_path / "val/selection-candidate.json").write_text(freeze.read_text())
    monkeypatch.setattr(compare, "git", lambda *args: "blob")
    with pytest.raises(ValueError, match="production code"):
        load_selection(tmp_path, "revision", {"sha": "different"})
