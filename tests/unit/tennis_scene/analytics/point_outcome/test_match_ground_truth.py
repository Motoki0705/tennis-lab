"""Bind match-local point estimates to the selected ingest timeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.score_adapter import (
    read_evaluation_scores,
    read_scores,
)
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    load_match_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.point_outcome.sequence import meiji
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.match_layout import MatchLayout
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_scoring import ScoreCount
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture, write_json
from tests.support.tennis_scene.analytics_outcome_gt import (
    outcome_gt_document,
    write_match_outcome_fixture,
)


@pytest.fixture
def match_reference(tmp_path: Path) -> tuple[MatchLayout, str, tuple[ClipTimeline, ...]]:
    inputs = make_ingest_fixture(tmp_path)
    release = read_v4(inputs.root, manifest_sha256=inputs.manifest_sha256, verify_scene_exports=False)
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


def test_evaluation_scores_use_match_split_instead_of_release_split(tmp_path: Path) -> None:
    inputs = make_ingest_fixture(tmp_path)
    release = read_v4(inputs.root, manifest_sha256=inputs.manifest_sha256, verify_scene_exports=False)
    video = read_scores(release, inputs.match_directory, inputs.resolver())
    write_match_outcome_fixture(inputs.layout, video, outcome_gt_document(video))
    write_json(inputs.layout.evaluation_splits_json, {
        "schema_version": 1, "match_id": "match_001",
        "splits": {"train": ["clip_012"], "val": ["clip_030"], "test": ["clip_009"]},
    })
    scored, _ = read_evaluation_scores(release, inputs.layout, inputs.resolver())
    assert [clip.v4.split for clip in scored.clips] == ["test", "train", "val"]


def test_meiji_reference_scores_without_an_earlier_release_and_rejects_wrong_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = make_ingest_fixture(tmp_path, full_match=True)
    release = read_v4(inputs.root, manifest_sha256=inputs.manifest_sha256, verify_scene_exports=False)
    video = read_scores(release, inputs.match_directory, inputs.resolver())
    write_match_outcome_fixture(inputs.layout, video, outcome_gt_document(video))
    names = list(inputs.layout.clip_names())
    write_json(inputs.layout.evaluation_splits_json, {
        "schema_version": 1, "match_id": "match_001",
        "splits": {"train": names[1:], "val": [], "test": names[:1]},
    })
    monkeypatch.setattr(meiji, "MATCH_ANNOTATION_SHA256", inputs.annotation_sha256)
    setup = MatchSetup(video.match.rules, "doubles", (InitialCondition(ScoreCount()),))
    observed_clips = tuple(
        ClipObservation(clip.clip_id, clip.global_start_sec, clip.global_end_sec, BallTrajectory(
            np.zeros((clip.clip.num_frames, 3)), np.zeros(clip.clip.num_frames, dtype=np.bool_), clip.clip.fps,
        ), ())
        for clip in release.clips
    )
    observed = meiji.MeijiObservations(MatchInput(setup, SOFT_TENNIS_STANDARD, observed_clips, "observed"), release, {})
    receipt = meiji.read_meiji_references(tmp_path, observed, resolver=inputs.resolver())
    assert [point.split for point in receipt.points] == ["test"] + ["train"] * (len(names) - 1)
    with pytest.raises(ValueError, match="differs from the requested reference"):
        meiji.read_meiji_references(
            tmp_path, observed, resolver=inputs.resolver(), terminal_reference_sha256="d" * 64,
        )
