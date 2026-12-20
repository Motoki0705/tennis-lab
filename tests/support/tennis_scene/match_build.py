from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcomes import (
    read_match_point_outcomes,
    review_input_sha256,
)
from src.utils.io import write_json_atomic
from tests.support.tennis_scene.analytics_identity import make_reviewable_match


@pytest.fixture
def match(tmp_path: Path) -> MatchLayout:
    return make_reviewable_match(tmp_path)


def _review_payload(layout: MatchLayout, names: tuple[str, ...]) -> dict[str, Any]:
    outcome = read_match_point_outcomes(layout)
    result: dict[str, Any] = outcome.review.model_dump(mode="json")
    digests = outcome.annotation_digests()
    points: list[dict[str, Any]] = []
    for name in names:
        clip_id = layout.clip_id(name)
        points.append({
            "clip_name": name,
            "input_sha256": review_input_sha256(outcome.points[clip_id], digests[clip_id]),
            "provenance": "human_reviewed",
            "changes": {},
            "reviewed": None,
            "note": None,
        })
    result["rounds"].append({
        "date": "2026-12-09",
        "reviewer": {"kind": "human", "role": "human"},
        "points": points,
    })
    return result


def _save_timed_correction(layout: MatchLayout, name: str) -> None:
    review = _review_payload(layout, (name,))
    review["rounds"][0]["points"][0].update(
        provenance="human_corrected",
        changes={"terminal_frame": 30, "terminal_time_s": 1.0},
    )
    write_json_atomic(layout.point_outcome_review_json, review)
