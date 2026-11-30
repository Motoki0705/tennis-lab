"""Contracts shared by the fixed-input comparison and component substitutions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.comparison import substitutions
from src.tennis_scene.analytics.comparison.components import (
    identity_accuracy,
    point_score_accuracy,
)
from src.tennis_scene.analytics.comparison.inputs import FrozenRelease, match_contacts
from src.tennis_scene.analytics.comparison.report import changes, compare_cells
from src.tennis_scene.analytics.comparison.substitutions import (
    AUTOMATIC,
    REFERENCE,
    _replay_scores,
    replay_annotation,
    substitution_paths,
)
from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from src.tennis_scene.analytics.statistics import aggregate_cells
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import DEFAULT_OUTCOME_GT_POLICY
from tests.support.tennis_scene.analytics_statistics import MatchFixture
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


def test_frozen_release_rejects_mismatched_pin_and_overlapping_clip_boundaries(
    tmp_path: Path,
) -> None:
    entries: list[dict[str, Any]] = []
    splits: dict[str, dict[str, Any]] = {}
    for split, count in (("train", 47), ("val", 11), ("test", 11)):
        split_ids = []
        for _ in range(count):
            i = len(entries)
            name = f"video_000/clip_{i:03d}"
            path = tmp_path / f"clip-{i}.json"
            pin = _write(
                path,
                {
                    "dataset_id": "meiji_4cam",
                    "video_id": "video_000",
                    "clip_id": name,
                    "fps": 10,
                    "num_frames": 10,
                    "global_start_sec": i,
                    "global_end_sec": i + 1,
                },
            )
            entries.append(
                {
                    "clip_id": name,
                    "clip_json": {"path": path.name, "sha256": pin},
                    "fps": 10,
                    "frames": 10,
                }
            )
            split_ids.append(name)
        splits[split] = {"clip_ids": split_ids}
    manifest = {
        "benchmark_id": "meiji_4cam/example",
        "clips": entries,
        "splits": splits,
    }
    pin = _write(tmp_path / "manifest.json", manifest)
    release = FrozenRelease.read(tmp_path, pin)
    assert release.timeline["video_000/clip_068"] == ("test", 10, 10, 68, 69)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FrozenRelease.read(tmp_path, "a" * 64)
    path = tmp_path / "clip-1.json"
    clip = json.loads(path.read_bytes())
    entries[1]["clip_json"]["sha256"] = _write(path, {**clip, "global_start_sec": 0.5})
    with pytest.raises(ValueError, match="disjoint source intervals"):
        FrozenRelease.read(tmp_path, _write(tmp_path / "manifest.json", manifest))


def test_substitution_paths_replace_one_component_at_each_step() -> None:
    directions = substitution_paths()
    for name, endpoints in (
        ("gt_to_auto", (REFERENCE, AUTOMATIC)),
        ("auto_to_gt", (AUTOMATIC, REFERENCE)),
    ):
        path = directions[name]
        assert (path[0][1], path[-1][1]) == endpoints
        assert {part for part, _ in path[1:]} == set(asdict(REFERENCE))
        for (_, before), (part, after) in zip(path, path[1:], strict=False):
            assert before == replace(after, **{part: getattr(before, part)})
    with pytest.raises(ValueError, match="matching confirmed point results"):
        replace(AUTOMATIC, score="projects_json")


def test_contact_matching_is_one_to_one_and_scoped_by_clip_and_kind() -> None:
    def event(
        key: int, clip: int, frame: int, kind: str = "shot", eligible: bool = True
    ) -> dict[str, Any]:
        return {
            "id": key,
            "clip_id": clip,
            "frame": frame,
            "kind": kind,
            "statistical_eligible": eligible,
        }

    reference = {
        "clips": [{"id": 1, "clip_id": "first"}, {"id": 2, "clip_id": "second"}],
        "ball_events": [
            event(10, 1, 8),
            event(11, 1, 11),
            event(12, 2, 11),
            event(13, 1, 22, "bounce"),
        ],
    }
    predicted = {
        "clips": [{"id": 4, "clip_id": "first"}, {"id": 3, "clip_id": "second"}],
        "ball_events": [
            event(14, 4, 10),
            event(15, 4, 12),
            event(16, 4, 22),
            event(17, 3, 11, eligible=False),
        ],
    }
    assert match_contacts(reference, predicted) == {10: 14, 11: 15}


def test_identity_alignment_learns_only_from_train() -> None:
    def tables(one: str, two: str) -> dict[str, list[dict[str, Any]]]:
        return {
            "clips": [
                {"id": 1, "clip_id": "train-clip", "split": "train"},
                {"id": 2, "clip_id": "test-clip", "split": "test"},
            ],
            "player_identity_maps": [
                {
                    "clip_id": clip,
                    "local_player_id": player,
                    "global_player_id": name,
                    "start_frame": 0,
                    "end_frame": 500 if clip == 2 else 10,
                }
                for clip, players in ((1, (one, two)), (2, (two, one)))
                for player, name in enumerate(players)
            ],
            "team_pair_assignments": [],
        }

    gt, predicted = tables("first", "second"), tables("anonymous-1", "anonymous-2")
    predicted["player_identity_maps"][2]["global_player_id"] = "anonymous-1"
    mapping, metrics = identity_accuracy(gt, predicted)
    assert mapping == {"anonymous-1": "first", "anonymous-2": "second"}
    assert metrics["test"]["player_track_frames"]["correct"] == 500
    assert metrics["test"]["player_track_frames"]["wrong"] == 500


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


def test_cell_join_preserves_a_bound_with_zero_independent_observations() -> None:
    metric_id = "point.win_rate"
    gt: dict[str, dict[str, Any]] = {metric: {} for metric in METRIC_DEFINITIONS}
    auto: dict[str, dict[str, Any]] = {metric: {} for metric in METRIC_DEFINITIONS}
    key: dict[str, Any] = {
        "subject_type": "team",
        "subject_id": "A",
        "filters": {},
        "bin_version": None,
    }
    gt[metric_id]["A"] = {
        **key,
        "value": {"value": 0.5, "status": "complete", "estimate_kind": "exact"},
    }
    auto[metric_id]["A"] = {
        **key,
        "value": {
            "value": None,
            "status": "unavailable",
            "estimate_kind": "bounds",
            "lower_bound": 0.0,
            "upper_bound": 1.0,
            "denominator": 0,
        },
    }
    auto[metric_id]["B"] = {
        **key,
        "subject_id": "B",
        "value": {
            "value": None,
            "status": "unavailable",
            "estimate_kind": "unavailable",
        },
    }
    sections = compare_cells({"gt": gt, "hybrid": gt, "auto": auto})
    report = sections["metrics"]
    assert len(report) == 31
    assert set(sections["diagnostic_metrics"]) == {
        "conditional.landing_geometry_out_rate"
    }
    [a] = report[metric_id]["cells"]
    assert a["cells"]["auto"] == auto[metric_id]["A"]["value"]
    assert sections["common_cell_counts"]["auto"]["total"] == 1
    [extra] = sections["non_common_cells"]
    assert extra["metric_id"] == metric_id
    assert extra["subject_id"] == "B"
    assert extra["present_in"] == ["auto"]
    assert extra["absent_by_scope"] == {
        "gt": "subject_not_generated",
        "hybrid": "subject_not_generated",
    }


def test_adjacent_step_records_why_a_bin_was_added_or_removed() -> None:
    metric_id = "conditional.landing_out_rate"

    def index(*bins: str) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {
            metric: {} for metric in METRIC_DEFINITIONS
        }
        for label in bins:
            result[metric_id][label] = {
                "subject_type": "team",
                "subject_id": "A",
                "filters": {"bins": {"contact_height": label}},
                "bin_version": "1",
                "value": {
                    "value": None,
                    "status": "unavailable",
                    "estimate_kind": "unavailable",
                },
            }
        return result

    before, after = index("mid", "low"), index("mid", "high")
    counts, extras = changes(before, after)
    assert counts[metric_id]["added"] == counts[metric_id]["removed"] == 1
    assert counts[metric_id]["changed"] == 0
    assert {
        row["change"]: (row["filters"]["bins"], row["absent_by_scope"])
        for row in extras
    } == {
        "added": ({"contact_height": "high"}, {"before": "bin_not_generated"}),
        "removed": ({"contact_height": "low"}, {"after": "bin_not_generated"}),
    }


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


def test_observed_clip_with_multiple_points_has_no_unique_point_or_score() -> None:
    reference = MatchFixture()
    clip = reference.clip()
    score = {"games": [0, 0], "points": [0, 0]}
    reference.point(clip, score_before_json=score, score_after_json=score)
    policy = DEFAULT_OUTCOME_GT_POLICY
    reference.add("point_outcome_gt_releases", gt_sha256=policy.gt_sha256)
    observed = MatchFixture()
    observed_clip = observed.clip()
    observed.point(observed_clip, winner="A")
    observed.point(observed_clip, winner="B")
    observed.tables["point_outcome_predictions"] = []
    result = point_score_accuracy(reference.tables, observed.tables, policy)["train"]
    assert result["points_per_clip"] == {2: 1}
    assert result["winner_team"]["missing"] == 1
    assert result["score_after"]["contains_reference"] == 0
    assert result["score_after"]["holds_by_reason"] == {
        "single_predicted_point_unavailable": 1
    }
