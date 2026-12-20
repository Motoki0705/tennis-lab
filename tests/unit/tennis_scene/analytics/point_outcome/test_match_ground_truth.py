"""Bind match-local point estimates to the selected ingest timeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import (
    read_scores,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    load_match_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.match_layout import MatchLayout
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture, write_json
from tests.support.tennis_scene.analytics_outcome_gt import (
    outcome_gt_document,
    write_match_outcome_fixture,
)


@pytest.fixture
def match_reference(tmp_path: Path) -> tuple[MatchLayout, str, tuple[ClipTimeline, ...]]:
    inputs = make_ingest_fixture(tmp_path)
    release = read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256)
    video = read_scores(release, inputs.match_directory, inputs.resolver())
    write_match_outcome_fixture(
        inputs.layout, video, outcome_gt_document(video),
        first_serve_observations=({"source_event_id": "e001", "result": "let", "fault_cause": None},),
    )
    return inputs.layout, release.dataset_id, tuple(scored_clip_timeline(clip) for clip in video.clips)


def test_match_reference_keeps_reviewed_points_and_service_evidence(
    match_reference: tuple[MatchLayout, str, tuple[ClipTimeline, ...]],
) -> None:
    layout, dataset, clips = match_reference
    receipt = load_match_ground_truth(layout, clips, release_dataset_id=dataset)
    first_id = clips[0].clip_id
    first = receipt.reference.points[first_id]
    assert (first.terminal_cause, first.provenance, first.reviewer) == (
        "net_error", "human_reviewed", "human:human",
    )
    assert set(receipt.reference.points) == {clip.clip_id for clip in clips}
    assert receipt.serve_observations == {first_id: {"e001": ("let", None)}}


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        pytest.param({"num_frames": 37}, "disagree with the clip grid", id="frame-count"),
        pytest.param({"fps": 24.0}, "disagree with the clip grid", id="fps"),
        pytest.param({"camera_ids": frozenset({"cam1"})}, "disagree with the clip grid", id="camera-grid"),
        pytest.param({"adopted_events": ()}, "ingested contacts differ", id="contact-inventory"),
    ],
)
def test_match_reference_rejects_a_different_ingest_timeline(
    match_reference: tuple[MatchLayout, str, tuple[ClipTimeline, ...]],
    edit: dict[str, Any], message: str,
) -> None:
    layout, dataset, (first, *others) = match_reference
    with pytest.raises(ValueError, match=message):
        load_match_ground_truth(layout, (replace(first, **edit), *others), release_dataset_id=dataset)


def test_match_reference_rejects_a_missing_ingest_clip(
    match_reference: tuple[MatchLayout, str, tuple[ClipTimeline, ...]],
) -> None:
    layout, dataset, clips = match_reference
    with pytest.raises(ValueError, match="exactly one point estimate per ingested clip"):
        load_match_ground_truth(layout, clips[:-1], release_dataset_id=dataset)


def test_match_reference_rejects_replaced_media(
    match_reference: tuple[MatchLayout, str, tuple[ClipTimeline, ...]],
) -> None:
    layout, dataset, clips = match_reference
    layout.clip_video("clip_009", "cam0").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="point review media SHA-256 differs"):
        load_match_ground_truth(layout, clips, release_dataset_id=dataset)


def test_match_reference_rejects_replaced_event_evidence(
    match_reference: tuple[MatchLayout, str, tuple[ClipTimeline, ...]],
) -> None:
    layout, dataset, clips = match_reference
    path = layout.ball_events_json("clip_009")
    document = json.loads(path.read_bytes())
    document["events"][0]["evidence"] = "Replaced evidence."
    write_json(path, document)
    with pytest.raises(ValueError, match="Point review refers to different input"):
        load_match_ground_truth(layout, clips, release_dataset_id=dataset)
