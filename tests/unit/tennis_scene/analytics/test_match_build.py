"""Exercise the analytics receipt workflow without requiring PostgreSQL."""

from __future__ import annotations

import json

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.match_build.database import DatabaseSpec
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    annotated_clip_timeline,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcome_review import server as review_server
from src.tennis_scene.point_outcomes import (
    read_match_point_outcomes,
)
from tests.support.tennis_scene.match_build import (
    _review_payload,
    _save_timed_correction,
)
from tests.support.tennis_scene.match_build import match as match


def test_reconfirming_a_clip_preserves_the_original_correction(
    match: MatchLayout,
) -> None:
    name = match.clip_names()[0]
    _save_timed_correction(match, name)
    prior = read_match_point_outcomes(match)
    release = read_annotated_match(match.root)
    timelines = tuple(annotated_clip_timeline(clip) for clip in release.clips)
    new_round = _review_payload(match, (name,))["rounds"][-1]
    review_path = match.point_outcome_review_json
    original_bytes = review_path.read_bytes()

    new_round["date"] = "2026-12-08"
    with pytest.raises(ValueError, match="Point review rounds must follow the review dates"):
        review_server._save_review(
            match, prior, timelines, (name,), json.dumps(new_round).encode(),
        )
    assert review_path.read_bytes() == original_bytes

    new_round["date"] = "2026-12-10"
    review_server._save_review(
        match, prior, timelines, (name,), json.dumps(new_round).encode(),
    )
    saved = read_match_point_outcomes(match)
    assert len(saved.review.rounds) == 2
    assert saved.review.rounds[0].canonical_bytes() == prior.review.rounds[0].canonical_bytes()
    assert type(saved.review.rounds[0].points[0].changes["terminal_time_s"]) is float
    assert saved.review.rounds[1].model_dump(mode="json") == new_round
    assert saved.points[match.clip_id(name)]["provenance"] == "human_reviewed"


def test_shared_database_names_are_rejected_for_both_resources() -> None:
    for container, volume in (
        ("tennis-web-dev-match", "data"),
        ("temporary-db", "tennis-lab-3714-data"),
    ):
        with pytest.raises(ValueError, match="Shared databases are refused"):
            DatabaseSpec(container, volume, "test-owner")
