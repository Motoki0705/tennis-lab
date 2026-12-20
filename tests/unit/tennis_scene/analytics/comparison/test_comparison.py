"""Contracts shared by the fixed-input comparison and component substitutions."""

from __future__ import annotations

import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import pytest

from src.tennis_scene.analytics.comparison.__main__ import main
from src.tennis_scene.analytics.comparison.components import (
    identity_accuracy,
    point_score_accuracy,
)
from src.tennis_scene.analytics.comparison.hitter import (
    common_test_hitters,
    compare_hitters,
)
from src.tennis_scene.analytics.comparison.inputs import (
    match_contacts,
    validate_match_format,
)
from src.tennis_scene.analytics.comparison.report import changes, compare_cells
from src.tennis_scene.analytics.comparison.substitutions import (
    AUTOMATIC,
    REFERENCE,
    substitution_paths,
)
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
)
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.auto_point import OUTCOME_COLUMNS
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.visual_labels import VisualLabel
from src.utils.configuration import PathContractError
from tests.support.tennis_scene.analytics_statistics import (
    FIXTURE_GT_POLICY,
    MatchFixture,
)


def _comparison_argv(root: Path, settings: Path) -> list[str]:
    argv = ["comparison", "--match-directory", str(root), "--match-settings", str(settings)]
    for option in ("manifest", "match-settings", "terminal-gt"):
        argv.extend((f"--{option}-sha256", "a" * 64))
    for number, option in enumerate(
        ("gt-context", "hybrid-context", "auto-context", "observed-context", "owner-team"), 1
    ):
        argv.extend((f"--{option}", str(number)))
    return argv


def test_fixed_comparison_cli_validates_input_kinds_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", _comparison_argv(tmp_path, tmp_path))
    with pytest.raises(PathContractError, match="comparison.match_settings must be an existing file"):
        main()


def test_match_format_requires_s3_evidence_for_every_clip() -> None:
    fixture = MatchFixture()
    first, second = fixture.clip(), fixture.clip()
    fixture.add("team_pair_assignments", clip_id=first["id"], evidence_json={"players_per_side": 2})
    with pytest.raises(ValueError, match=f"hybrid: {second['clip_id']} has no S3 match format"):
        validate_match_format(fixture.tables, "doubles", scope="hybrid")
    row = fixture.add("team_pair_assignments", clip_id=second["id"], evidence_json={"players_per_side": 2})
    validate_match_format(fixture.tables, "doubles", scope="gt")
    with pytest.raises(ValueError, match="auto: .*S3 players_per_side=2 does not match singles"):
        validate_match_format(fixture.tables, "singles", scope="auto")
    row["evidence_json"]["players_per_side"] = 1
    with pytest.raises(ValueError, match=f"observed: {second['clip_id']} S3 players_per_side=1"):
        validate_match_format(fixture.tables, "doubles", scope="observed")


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
    assert set(report) == set(METRIC_DEFINITIONS) - set(sections["diagnostic_metrics"])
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


@pytest.mark.parametrize(("mode", "before"), [("gt", "visual"), ("auto", "rule")])
def test_visual_hitter_exchange_moves_only_matched_test_shots(
    mode: str, before: Literal["visual", "rule"]
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    clip.update(split="test", scene_npz_sha256="scene")
    fixture.mappings(clip)
    stream = "annotation" if mode == "gt" else "rule"
    clip["metadata_json"]["scene_assembly"] = {"sha256": "assembly"}
    fixture.tables["event_streams"] = [{
        "id": 1, "clip_id": clip["id"], "source_kind": stream,
        "input_sha256": "events", "status": "complete",
        "coverage": [[0, 120]],
    }]
    identities = fixture.tables["player_identity_maps"]
    for index, row in enumerate(identities):
        row.update(mapping_version=MAPPING_VERSION, evidence_json={"local_player_index": index})
    for row in fixture.tables["team_pair_assignments"]:
        row.update(
            assignment_version=ASSIGNMENT_VERSION,
            evidence_json={
                "global_player_ids": [
                    identities[key - 1]["global_player_id"]
                    for key in (row["first_identity_map_id"], row["second_identity_map_id"])
                ],
                "identity_scope": "fixture",
                "compatible_hitter_sources": [
                    {"scene_npz_sha256": "scene", "event_component_sha256": "events"},
                    {"scene_assembly_sha256": "assembly"},
                ],
                "scoring_team_missing_reason": None,
            },
        )
    point = fixture.point(clip)
    serve = fixture.event(point, 10, "serve_overhead", -1, event_source=stream)
    returned = fixture.event(point, 25, "groundstroke_forehand", 1, event_source=stream)
    rally = fixture.event(point, 40, "groundstroke_forehand", -1, event_source=stream)
    unmatched = fixture.event(point, 50, "groundstroke_forehand", 1, event_source=stream)
    fixture.attempt(point, serve, 1, "in")
    fixture.attribute_to(serve, "A")
    for shot in (returned, rally, unmatched):
        fixture.attribute_to(shot, "B")
    labeled_shots = [
        (VisualLabel(
            clip["clip_id"], shot["source_event_id"], shot["frame"], shot["subtype"],
            "test", *({"A": (11, 0), "B": (21, 2)}[team]), "confirmed", "visual",
        ), shot)
        for shot, team in ((serve, "A"), (returned, "B"), (rally, "A"), (unmatched, "B"))
    ]
    matches = {row["id"]: row["id"] for row in (serve, returned, rally)}
    gt_labels, rule_labels, eligible = common_test_hitters(labeled_shots, matches)
    assert eligible == 4
    assert len(gt_labels) == len(rule_labels) == 3
    policy = InputPolicy.for_mode(mode, event_source=stream)
    data = statistics_input(fixture.tables, input_policy=policy)
    comparison = compare_hitters(
        fixture.tables, data, gt_labels if mode == "gt" else rule_labels, policy, before=before
    )
    counts = {
        (row["subject_type"], row["subject_id"]): tuple(
            row["cells"][phase]["value"] for phase in ("before", "after")
        )
        for row in comparison["metrics"]["shot.count"]["cells"]
    }
    a, b = ((2, 1), (1, 2)) if before == "visual" else ((1, 2), (2, 1))
    assert counts["player", "A1"] == counts["pair", "A1+A2"] == a
    assert counts["player", "B1"] == counts["pair", "B1+B2"] == b
    assert fixture.tables["shot_attributions"][2]["global_player_id"] == "B1"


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
    after[metric_id]["mid"]["value"]["confirmation_evidence"] = {"by_route": {}}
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


@pytest.mark.parametrize(
    ("candidate_bounds", "opening", "matched"),
    [
        ([(70, 90)], 12, False),
        ([(70, 90), (4, 12)], 12, True),
        ([(0, 12), (70, 90)], None, True),
    ],
    ids=["single_outside_opening", "multiple_opening", "multiple_terminal_fallback"],
)
def test_observed_points_use_the_c3_reference_anchor(
    candidate_bounds: list[tuple[int, int]], opening: int | None, matched: bool
) -> None:
    reference = MatchFixture()
    clip = reference.clip()
    before = {"games": [0, 0], "points": [0, 0]}
    after = {"games": [0, 0], "points": [1, 0]}
    point = reference.point(clip, score_before_json=before, score_after_json=after)
    policy = FIXTURE_GT_POLICY
    reference.gt_release()
    label = reference.gt_label(point, "out_long", terminal_frame=80)
    if opening is not None:
        serve = reference.event(point, opening, "serve_overhead")
        reference.gt_attempt(label, serve, 1, "in")

    observed = MatchFixture()
    observed_clip = observed.clip()
    observed.tables["point_outcome_predictions"] = []
    for start, end in candidate_bounds:
        # The single spurious candidate also carries the exact facts. They
        # must only count when the candidate covers the reference anchor.
        correct = len(candidate_bounds) == 1 or start == (4 if opening is not None else 70)
        outcome = asdict(PointOutcome(terminal_cause="out_long" if correct else "net_error"))
        prediction = observed.add(
            "point_outcome_predictions",
            input_mode="auto_events",
            **{field: outcome.pop(field) for field in OUTCOME_COLUMNS},
            evidence_json=outcome,
        )
        observed.point(
            observed_clip,
            winner="A" if correct else "B",
            outcome_prediction_id=prediction["id"],
            start_frame=start,
            end_frame=end,
            evidence_json={
                SCORE_EVIDENCE: {
                    "transitions": [
                        {
                            "before": {"count": before, "first_server": "A", "team_a_court_side": 1, "hard_tiebreak_phase": 0},
                            "after": {"count": after, "first_server": "A", "team_a_court_side": 1, "hard_tiebreak_phase": 0},
                            "server": "A",
                            "winner": "A",
                        }
                    ] if correct else [],
                    "hold_reason": None,
                },
            },
        )
    result = point_score_accuracy(
        reference.tables, observed.tables, policy, boundaries="observed"
    )["train"]
    assert result["points_per_clip"] == {len(candidate_bounds): 1}
    assert result["winner_team"]["correct"] == int(matched)
    assert result["winner_team"]["missing"] == int(not matched)
    assert result["terminal_cause"]["correct"] == int(matched)
    assert result["score_after"]["contains_reference"] == int(matched)
    assert result["score_after"]["holds_by_reason"] == (
        {} if matched else {"observed_point_does_not_contain_reference_frame": 1}
    )
