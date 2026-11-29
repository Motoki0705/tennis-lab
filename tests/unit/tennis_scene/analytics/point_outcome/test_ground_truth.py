from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.point_outcome.__main__ import main
from src.tennis_scene.analytics.point_outcome.ground_truth import load_ground_truth
from tests.support.tennis_scene.analytics_ingest import (
    digest,
    make_ingest_fixture,
    write_json,
)


@pytest.fixture
def gt_inputs(tmp_path: Path) -> tuple[ScoredVideo, dict[str, Any]]:
    fixture = make_ingest_fixture(tmp_path)
    release = read_v4(
        fixture.root,
        manifest_sha256=fixture.manifest_sha256,
        verify_scene_exports=False,
    )
    video = read_scores(release, fixture.projects, fixture.resolver())
    rows = []
    for clip in video.clips:
        score = clip.confirmed
        assert score is not None
        rows.append(
            {
                "clip_id": clip.v4.clip_id,
                "point_key": "point",
                "match_point_key": clip.match_point_key,
                "terminal_cause": "unknown",
                "cause_detail": None,
                "undetermined_reason": "clip_truncated",
                "deciding_contact_event_id": None,
                "deciding_contact_side": None,
                "winner_side": -1,
                "winner_team": score.winner,
                "terminal_event_id": None,
                "terminal_frame": None,
                "terminal_time_s": None,
                "serve_attempts": [],
                "confidence": "low",
                "rationale": "Point leaves view.",
                "evidence": {"cameras": ["cam0"], "frames": [0]},
                "provenance": "human_reviewed",
                "reviewer": "human:fixture",
                "winner_consistency": "consistent",
            }
        )
    rows[0].update(
        terminal_cause="net_error",
        undetermined_reason=None,
        deciding_contact_event_id="e006",
        deciding_contact_side=1,
        terminal_event_id="e007",
        terminal_frame=26,
        terminal_time_s=26 / 30,
        serve_attempts=[
            {
                "serve_number": 1,
                "replay_index": 0,
                "result": "let",
                "fault_cause": None,
                "source_event_id": "e001",
            },
            {
                "serve_number": 1,
                "replay_index": 1,
                "result": "in",
                "fault_cause": None,
                "source_event_id": "e004",
            },
        ],
    )
    return video, {
        "schema": "tennis_point_outcome_gt",
        "version": 1,
        "dataset_id": video.release.dataset_id,
        "video_id": video.release.video_id,
        "inputs": {
            "v4_manifest_sha256": video.release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
        },
        "protocol": "knowledge/runs/fixture/README.md",
        "points": rows,
    }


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


def test_loader_rejects_unfrozen_file_by_default(
    tmp_path: Path,
    gt_inputs: tuple[ScoredVideo, dict[str, Any]],
) -> None:
    video, data = gt_inputs
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    with pytest.raises(ValueError, match="Terminal GT SHA-256 mismatch"):
        load_ground_truth(file, video)


def test_cli_rejects_an_explicit_alternate_gt_pin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = tmp_path / "synthetic-labels.json"
    projects = tmp_path / "projects.json"
    write_json(labels, {})
    write_json(projects, {})
    assert (
        main(
            [
                "evaluate",
                "--scope",
                "full",
                "--data-root",
                str(tmp_path),
                "--benchmark",
                str(tmp_path),
                "--projects",
                str(projects),
                "--terminal-gt",
                str(labels),
                "--terminal-gt-sha256",
                digest(labels),
            ]
        )
        == 1
    )
    assert "differs from the frozen Meiji pin" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("field", "invalid", "message"),
    [
        ("winner_team", "B", "winner disagrees"),
        ("winner_side", True, "court side"),
        ("terminal_event_id", "e008", "Unknown or incompatible V4 event"),
        ("terminal_time_s", 2.0, "V4 timeline"),
        ("terminal_cause", "unknown", "undetermined_reason"),
        ("match_point_key", None, "Point identity"),
        ("reviewer", "ai:fixture", "review provenance"),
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
