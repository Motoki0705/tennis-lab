from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo
from src.tennis_scene.analytics.point_outcome import __main__ as outcome_cli
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
    MatchGroundTruth,
)
from tests.support.tennis_scene.analytics_ingest import (
    digest,
    write_json,
)
from tests.support.tennis_scene.analytics_outcome_gt import load_ground_truth


def test_loader_keeps_unknown_as_covered_gt_row_and_checks_file_digest(
    tmp_path: Path,
    gt_inputs: tuple[ScoredVideo, dict[str, Any]],
) -> None:
    video, data = gt_inputs
    data["points"][0].update(confidence="high", provenance="human_corrected")
    data["points"][1].update(provenance="ai_draft", reviewer="ai:fixture")
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    checksum = digest(file)
    gt = load_ground_truth(file, video, expected_sha256=checksum)
    first, second, _ = gt.points.values()
    assert first.terminal_time_s == pytest.approx(26 / 30)
    assert (first.deciding_contact_event_id, first.terminal_event_id) == (
        "e006",
        "e007",
    )
    assert (first.confidence, first.provenance) == ("high", "human_corrected")
    assert (second.terminal_cause, second.terminal_frame) == ("unknown", None)
    assert (second.confidence, second.provenance) == ("low", "ai_draft")
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Terminal GT SHA-256 mismatch"):
        load_ground_truth(file, video, expected_sha256=checksum)


def test_pinned_reviewed_reference_requires_correction_opt_in_and_preserves_conflict_reason(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]],
) -> None:
    video, data = gt_inputs
    data["version"] = 2
    unknown = data["points"][1]
    reason = "reviewed_winner_disagrees_with_ledger"
    unknown.update(
        provenance="human_reviewed",
        reviewer="human:fixture",
        review_conflict={"reason": reason, "status": "pending_human_review"},
    )
    path = tmp_path / "reviewed-terminal-cause.json"
    write_json(path, data)
    checksum = digest(path)
    with pytest.raises(ValueError, match="schema, version, or input pins"):
        load_ground_truth(path, video, expected_sha256=checksum)
    reviewed = load_ground_truth(path, video, expected_sha256=checksum, accepted_versions=(1, 2))
    assert reviewed.points[unknown["clip_id"]].terminal_cause == "unknown"
    assert reviewed.review_conflicts == {unknown["clip_id"]: reason}


def test_only_accepted_human_corrections_can_cite_excluded_annotated_contacts(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]],
) -> None:
    video, data = gt_inputs
    first, *remaining = video.clips
    label = data["points"][0]
    deciding_id = label["deciding_contact_event_id"]
    events = tuple(
        replace(event, adopted=False, in_point=False)
        if event.source_event_id == deciding_id else event
        for event in first.annotated_clip.events
    )
    video = replace(video, clips=(replace(first, annotated_clip=replace(first.annotated_clip, events=events)), *remaining))
    path = tmp_path / "review.json"
    label.update(provenance="human_corrected", reviewer="human:fixture")
    write_json(path, data)
    with pytest.raises(ValueError, match="Unknown or incompatible annotated event ID"):
        load_ground_truth(path, video, expected_sha256=digest(path))

    data["version"] = 2
    write_json(path, data)
    reviewed = load_ground_truth(path, video, expected_sha256=digest(path), accepted_versions=(2,))
    assert reviewed.points[label["clip_id"]].deciding_contact_event_id == deciding_id

    label["provenance"] = "human_reviewed"
    write_json(path, data)
    with pytest.raises(ValueError, match="Unknown or incompatible annotated event ID"):
        load_ground_truth(path, video, expected_sha256=digest(path), accepted_versions=(2,))


@pytest.mark.parametrize(
    ("number", "result", "next_number", "next_replay", "legal"),
    [
        pytest.param(1, "fault", 2, 0, True, id="first-fault"),
        pytest.param(2, "let", 2, 1, True, id="second-let"),
        pytest.param(2, "let", 2, 0, False, id="wrong-replay"),
        pytest.param(2, "fault", None, None, False, id="second-fault"),
    ],
)
def test_loader_checks_the_service_transition(
    tmp_path: Path,
    gt_inputs: tuple[ScoredVideo, dict[str, Any]],
    number: int,
    result: str,
    next_number: int | None,
    next_replay: int | None,
    legal: bool,
) -> None:
    video, data = gt_inputs
    data["points"][0]["serve_attempts"] = [
        {
            "serve_number": number,
            "replay_index": 0,
            "result": result,
            "source_event_id": "e001",
            "fault_cause": None,
        },
        {
            "serve_number": next_number,
            "replay_index": next_replay,
            "result": "in",
            "source_event_id": "e004",
            "fault_cause": None,
        },
    ]
    path = tmp_path / "service-labels.json"
    write_json(path, data)
    checksum = digest(path)
    if not legal:
        with pytest.raises(ValueError, match="previous attempt result or numbering"):
            load_ground_truth(path, video, expected_sha256=checksum)
        return

    first = load_ground_truth(path, video, expected_sha256=checksum).points[
        "match_001/clip_009"
    ]
    assert [
        (attempt.serve_number, attempt.replay_index, attempt.result)
        for attempt in first.serve_attempts
    ] == [(number, 0, result), (next_number, next_replay, "in")]


def test_loader_rejects_unfrozen_file_by_default(
    tmp_path: Path,
    gt_inputs: tuple[ScoredVideo, dict[str, Any]],
) -> None:
    video, data = gt_inputs
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    with pytest.raises(ValueError, match="Terminal GT SHA-256 mismatch"):
        load_ground_truth(file, video)


def test_cli_checks_the_composed_outcome_pin(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    video, _ = gt_inputs
    composed = MatchGroundTruth(GroundTruth("a" * 64, "fixture protocol", {}), {}, "c" * 64)
    monkeypatch.setattr(outcome_cli, "load_match_ground_truth", lambda *args, **kwargs: composed)
    args = Namespace(match_directory=tmp_path / "match_001", terminal_gt_sha256="b" * 64)
    with pytest.raises(ValueError, match="differs from the composed match outcomes"):
        outcome_cli._match_references(args, video)
    args.terminal_gt_sha256 = "a" * 64
    assert outcome_cli._match_references(args, video) is composed


@pytest.mark.parametrize(
    ("field", "invalid", "message"),
    [
        ("winner_team", "B", "winner disagrees"),
        ("winner_team", None, "winner disagrees"),
        ("winner_side", True, "court side"),
        ("terminal_event_id", "e008", "Unknown or incompatible annotated event"),
        ("terminal_time_s", 2.0, "annotation timeline"),
        ("terminal_cause", "unknown", "undetermined_reason"),
        ("match_point_key", None, "Point identity"),
        ("reviewer", "ai:fixture", "review provenance"),
        (
            "evidence",
            {"cameras": ["cam0"], "frames": [0], "note": "x"},
            "requires cameras and frames",
        ),
    ],
)
def test_loader_rejects_mismatched_gt_evidence(
    tmp_path: Path,
    gt_inputs: tuple[ScoredVideo, dict[str, Any]],
    field: str,
    invalid: object,
    message: str,
) -> None:
    video, data = gt_inputs
    data["points"][0][field] = invalid
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    with pytest.raises(ValueError, match=message):
        load_ground_truth(file, video, expected_sha256=digest(file))


def test_loader_requires_one_row_per_clip(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]]
) -> None:
    video, data = gt_inputs
    data["points"].pop()
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    with pytest.raises(ValueError, match="exactly one terminal GT row"):
        load_ground_truth(file, video, expected_sha256=digest(file))


def test_loader_rejects_gt_pinned_to_another_release(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]]
) -> None:
    video, data = gt_inputs
    data["inputs"]["match_manifest_sha256"] = "4" * 64
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    with pytest.raises(ValueError, match="input pins differ"):
        load_ground_truth(file, video, expected_sha256=digest(file))
