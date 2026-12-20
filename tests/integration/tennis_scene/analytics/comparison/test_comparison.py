from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.comparison import substitutions
from src.tennis_scene.analytics.comparison.inputs import (
    FrozenRelease,
    validate_match_rules,
)
from src.tennis_scene.analytics.comparison.substitutions import (
    _replay_scores,
    replay_annotation,
)
from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from src.tennis_scene.analytics.statistics import aggregate_cells
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture
from tests.support.tennis_scene.analytics_statistics import (
    MatchFixture,
)
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SECOND_BOUNCE,
    SERVE,
    ace_arrays,
)


def _write(path: Path, value: Any) -> str:
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _settings(tmp_path: Path) -> Any:
    path = tmp_path / "match-settings.json"
    _write(
        path,
        {
            "rules": {"type": "soft_tennis", "match_games": 3},
            "first_server": "A",
            "initial_score": {"games": [0, 0], "points": [0, 0]},
            "team_a_court_side": 1,
            "match_format": "singles",
        },
    )
    return read_settings(path)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
    ],
)
def test_comparison_and_auto_settings_reject_incompatible_rules(
    tmp_path: Path, extra: dict[str, Any], message: str
) -> None:
    settings = _settings(tmp_path)
    path = tmp_path / "match-settings.json"
    raw = json.loads(path.read_bytes())
    raw["rules"].update(extra)
    _write(path, raw)
    with pytest.raises(ValueError, match=message):
        read_settings(path)

    tables = MatchFixture().tables
    tables["match_contexts"][0].update(first_server="A", rules_json=raw["rules"])
    with pytest.raises(ValueError, match=message):
        validate_match_rules(tables, settings.match)


def test_comparison_accepts_explicit_version_equal_to_legacy_rules(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    tables = MatchFixture().tables
    match = tables["match_contexts"][0]
    match["first_server"] = "A"
    match["rules_json"]["version"] = "jsta-2021.v1"
    validate_match_rules(tables, settings.match)


def test_comparison_rejects_mismatched_pin_and_overlapping_clip_boundaries(
    tmp_path: Path,
) -> None:
    inputs = make_ingest_fixture(tmp_path / "disjoint")
    release = FrozenRelease.read(inputs.root, inputs.manifest_sha256)
    assert release.timeline["match_001/clip_030"] == ("test", 30, 36, 30, 31.2)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FrozenRelease.read(inputs.root, "a" * 64)
    overlap = make_ingest_fixture(tmp_path / "overlap", duplicate="shared_serve")
    with pytest.raises(ValueError, match="disjoint source intervals"):
        FrozenRelease.read(overlap.root, overlap.manifest_sha256)


def test_state_machine_replays_selected_annotated_contacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_id = "video_000/clip_000"
    observed = ObservationClip(clip_id, FRAMES, FPS, "a" * 64, ace_arrays())
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        substitutions, "read_observations", lambda *_args, **_kwargs: observed
    )
    rows = {clip_id: {"ball_events": {"component": {"sha256": "b" * 64}}}}
    release = FrozenRelease(tmp_path, "c" * 64, rows, {})
    fixture = MatchFixture()
    clip = fixture.clip()
    clip.update(clip_id=clip_id, fps=FPS, num_frames=FRAMES)
    point = fixture.point(clip)
    fixture.event(point, SERVE, "serve_overhead", 1, source_event_id="labeled-serve")
    fixture.event(
        point, LANDING, "bounce", kind="bounce", source_event_id="labeled-bounce"
    )
    last = fixture.event(
        point,
        SECOND_BOUNCE,
        "bounce",
        kind="bounce",
        source_event_id="labeled-second-bounce",
    )
    fixture.tables["match_contexts"][0]["dataset_id"] = "meiji_4cam"
    fixture.tables["event_streams"] = [
        {
            "clip_id": clip["id"],
            "coverage": [[0, FRAMES]],
            "input_sha256": "b" * 64,
            "source_kind": "annotation",
        }
    ]
    automatic = {
        "clips": [{**clip, "metadata_json": {"scene_assembly": {"sha256": "a" * 64}}}]
    }
    result = replay_annotation(release, fixture.tables, automatic, settings)[clip_id]
    assert result.outcome.winner_side == 1
    assert result.outcome.terminal_event_id == "labeled-second-bounce"
    assert result.outcome.serve_attempts[0].source_event_id == "labeled-serve"
    fixture.tables["ball_events"].remove(last)
    changed = replay_annotation(release, fixture.tables, automatic, settings)[clip_id]
    assert changed.outcome.terminal_event_id != "labeled-second-bounce"
    assert changed.provenance["contacts_sha256"] != result.provenance["contacts_sha256"]


def test_p0_rebuilds_the_selected_winners_and_leaves_score_rates_bounded(
    tmp_path: Path,
) -> None:
    fixture = MatchFixture()
    settings = _settings(tmp_path)
    fixture.tables["ingest_runs"] = [{"summary_json": {}}]
    for winner in ("A", "A", "A", "B"):
        clip = fixture.clip()
        fixture.point(
            clip, winner=winner, score_before_json={"games": [0, 1], "points": [0, 0]}
        )
    _replay_scores(fixture.tables, settings, reference_results=True)
    points = fixture.tables["points"]
    assert points[-1]["score_before_json"] == {"games": [0, 0], "points": [3, 0]}
    assert points[-1]["score_after_json"] == {"games": [0, 0], "points": [3, 1]}
    assert points[-1]["evidence_json"][SCORE_EVIDENCE]["observations"] == {
        "point_source": "projects_json"
    }
    data = statistics_input(
        fixture.tables, confirmed_outcomes=frozenset(point["id"] for point in points)
    )
    cells = {
        cell.record.metric_id: cell.record
        for cell in aggregate_cells(fixture.tables, data, scope={}, reference=True)
        if cell.record.subject_type == "team" and cell.record.subject_id == "A"
    }
    wins = cells["point.win_rate"]
    assert (wins.numerator, wins.denominator, wins.value) == (3, 4, 0.75)
    opportunities = cells["score.game_point_conversion_rate"]
    assert (
        opportunities.estimate_kind,
        opportunities.value,
        opportunities.lower_bound,
        opportunities.upper_bound,
    ) == (
        "bounds",
        None,
        0.0,
        1.0,
    )


def test_oracle_score_substitution_branches_on_a_point_rule_hold(
    tmp_path: Path,
) -> None:
    fixture = MatchFixture()
    fixture.tables["ingest_runs"] = [{"summary_json": {}}]
    clip = fixture.clip()
    fixture.point(
        clip, point_key="point", evidence_json={"hold_reason": "contact_side_unknown"}
    )
    _replay_scores(fixture.tables, _settings(tmp_path), reference_results=False)
    [point] = fixture.tables["points"]
    evidence = point["evidence_json"][SCORE_EVIDENCE]
    assert evidence["hold_reason"] is None
    assert evidence["observations"]["point_inference_hold"] == "contact_side_unknown"
    assert {edge["winner"] for edge in evidence["transitions"]} == {"A", "B"}
    assert (
        fixture.tables["clips"][0]["metadata_json"]["point_inference"]["boundaries"]
        == "oracle_clip"
    )
