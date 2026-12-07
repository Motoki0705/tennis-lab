"""Bind each human decision to the preceding estimates and review state."""

from __future__ import annotations

import json

import pytest

from src.tennis_scene.point_outcomes import (
    PointOutcomeReview,
    apply_point_reviews,
    review_input_sha256,
)


def test_reviews_keep_the_original_draft_and_apply_both_rounds_in_order() -> None:
    clip_id = "match_001/clip_008"
    draft = {"clip_id": clip_id, "terminal_cause": "unreturned", "provenance": "ai_draft", "reviewer": "ai:fixture"}
    first = {**draft, "terminal_cause": "out_long", "provenance": "human_corrected", "reviewer": "human:owner"}
    evidence = {clip_id: "a" * 64}
    data = {
        "schema_version": 1, "match_id": "match_001", "created_by": "human",
        "rounds": [
            {"date": date, "reviewer": {"kind": "human", "role": role}, "points": [{
                "clip_name": "clip_008", "input_sha256": review_input_sha256(prior, evidence[clip_id]),
                "provenance": provenance, "changes": changes, "reviewed": None, "note": None,
            }]}
            for date, role, prior, provenance, changes in (
                ("2026-11-29", "owner", draft, "human_corrected", {"terminal_cause": "out_long"}),
                ("2026-12-05", "human", first, "human_reviewed", {}),
            )
        ],
    }
    review = PointOutcomeReview.model_validate_json(json.dumps(data))
    assert apply_point_reviews({clip_id: draft}, review, evidence) == {
        clip_id: {**first, "provenance": "human_reviewed", "reviewer": "human:human"},
    }
    assert draft["terminal_cause"] == "unreturned"
    with pytest.raises(ValueError, match="different input"):
        apply_point_reviews({clip_id: draft}, review.model_copy(update={"rounds": review.rounds[1:]}), evidence)
    with pytest.raises(ValueError, match="different input"):
        apply_point_reviews({clip_id: draft}, review, {clip_id: "b" * 64})
