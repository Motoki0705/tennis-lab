from __future__ import annotations

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
)
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.sequence_outcomes import (
    SEQUENCE_BINDING,
    SequenceOutcomeBinding,
)
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.human_annotation.project import count_to_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount, advance_point, require_side, server_at
from tests.support.tennis_scene.analytics_statistics import MatchFixture

pytestmark = pytest.mark.integration


def test_reviewed_winners_reach_s3_pairs_players_and_conditioned_rates() -> None:
    fixture = MatchFixture()
    release = fixture.gt_release()
    release.update(gt_version=2, projects_json_sha256="d" * 64)
    fixture.tables["match_sequence_points"] = []
    score = ScoreCount()
    rules = ScoringRules.soft_tennis(3)
    source = {"scene_npz_sha256": "a" * 64, "event_component_sha256": "b" * 64}
    for index, (winner, player) in enumerate(
        (
            ("A", "A1"),
            ("A", "A1"),
            ("B", "A2"),
            ("A", "A2"),
            ("A", "A2"),
            ("B", "B1"),
            ("A", "B2"),
            ("A", None),
        )
    ):
        winning_side = require_side(winner, "fixture winner")
        server = server_at(rules, score, "A")
        after = advance_point(rules, score, winning_side)
        clip = fixture.clip()
        fixture.mappings(clip, a_side=-1 if index < 5 else 1)
        for mapping in fixture.tables["player_identity_maps"][-4:]:
            mapping.update(
                mapping_version=MAPPING_VERSION,
                evidence_json={"local_player_index": mapping["local_player_id"]},
            )
        for pair in fixture.tables["team_pair_assignments"][-2:]:
            pair.update(
                scoring_team=None,
                resolution_status="unresolved",
                assignment_version=ASSIGNMENT_VERSION,
                evidence_json={
                    "identity_scope": "fixture",
                    "compatible_hitter_sources": [source],
                    "scoring_team_missing_reason": "no_confirmed_scoring_anchor",
                },
            )
        point = fixture.point(
            clip,
            start_frame=5,
            score_status="unknown",
            winner_team=None,
            server_team=None,
        )
        serve = fixture.event(point, 5, "serve_overhead", -1)
        hitter = next(
            (
                m
                for m in fixture.tables["player_identity_maps"][-4:]
                if m["global_player_id"] == player
            ),
            None,
        )
        player_key = hitter["local_player_id"] if hitter is not None else None
        fixture.add(
            "shot_hitter_estimates",
            ball_event_id=serve["id"],
            rule_version=DEFAULT_THRESHOLDS.rule_version,
            resolution_status="resolved" if hitter is not None else "unresolved",
            candidates_json=[] if hitter is not None else [
                {"score": 0.92, "local_player_index": 22, "local_player_id": 22},
            ],
            local_player_id=player_key,
            local_player_index=player_key,
            evidence_json=source,
        )
        projection = fixture.add(
            "match_sequence_points",
            point_id=point["id"],
            clip_id=clip["id"],
            anchor_event_id=serve["id"],
            facts={
                key: {"confirmed": value}
                for key, value in {
                    "server_side": -1,
                    "server_pair": None,
                    "server_player": None,
                }.items()
            },
        )
        label = fixture.gt_label(point, "unknown", source="human_reviewed")
        label["evidence_json"][SEQUENCE_BINDING] = SequenceOutcomeBinding(
            projection["id"],
            point["id"],
            {
                "winner_team": winner,
                "server_team": server,
                "score_before": count_to_dict(score),
                "score_after": count_to_dict(after),
            },
        ).record()
        score = after

    fixture.tables["shot_attributions"] = derive_shot_attributions(fixture.tables)
    policy = InputPolicy.for_mode(
        REVIEWED_SEQUENCE,
        oracle=False,
        sequence_identity="match_default",
        outcome_gt=OutcomeGtPolicy(release["gt_sha256"], ("human_reviewed",), "high"),
    )
    data, cells = aggregate_statistics(
        fixture.tables, input_policy=policy, generation="fixture"
    )
    records = {
        (c.record.metric_id, c.record.subject_id): c.record
        for c in cells
        if not c.record.filters.get("bins")
        or c.record.filters["bins"] == {"shot_role": "serve"}
    }
    expected = {
        "point.win_rate": {"pair-A": (6, 8), "pair-B": (2, 8)},
        "serve.point_win_rate": {
            "pair-A": (4, 5),
            "pair-B": (1, 3),
            "A1": (2, 2),
            "A2": (2, 3),
            "B1": (1, 1),
            "B2": (0, 1),
        },
        "conditional.point_win_rate": {"A1": (2, 2), "B2": (0, 1), "pair-B": (1, 2)},
    }
    for metric, subjects in expected.items():
        for subject, counts in subjects.items():
            record = records[metric, subject]
            assert (record.numerator, record.denominator) == counts, (metric, subject)
            assert (
                record.filters["confirmation_evidence"]["winner_source"]
                == "projects_json"
            )
    hold = data.local_points[8]
    assert (hold.server, hold.server_player, hold.server_player_hold) == (
        "B",
        None,
        "hitter_unresolved",
    )
    assert records["serve.point_win_rate", "B2"].unknown_count == 1
    proof = records["serve.point_win_rate", "A2"].source_ids
    assert proof["denominator_support_ball_event_ids"] == [3, 4, 5]

    best, estimated = aggregate_statistics(
        fixture.tables, input_policy=replace(policy, best_estimate=True), generation="best",
    )
    assert best.local_points[8].server_player == "B2"
    assert best.contacts[0].team == "A" and best.contacts[0].attribution_inputs("team") == ()
    assert best.contacts[7].team == "B"
    for cell in estimated:
        record = cell.record
        if record.metric_id not in ("serve.point_win_rate", "shot.count"):
            continue
        inputs = record.filters["confirmation_evidence"]["estimated_inputs"]
        assert all(item["reason"] != "no_confirmed_scoring_anchor" for item in inputs)
        if record.metric_id == "serve.point_win_rate" and record.subject_type == "player":
            assert [(item["row_id"], item["value"]) for item in inputs if item["reason"] == "hitter_unresolved"] == [
                (8, 22),
            ]
            if record.subject_id == "B2":
                assert record.denominator == 2
            else:
                assert record.excluded_by_reason["other_player"] >= 1


def test_reviewed_position_cells_exclude_inactive_observations_only_in_best() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    clip["metadata_json"]["inactive_ball_intervals"] = [[10, 11], [40, 41]]
    point = fixture.point(clip, start_frame=10, end_frame=40)
    serve = fixture.event(point, 10, "serve_overhead", -1, event_source="annotation")
    bounce = fixture.event(point, 40, "bounce", kind="bounce", event_source="annotation")
    release = fixture.gt_release()
    release.update(gt_version=2, projects_json_sha256="d" * 64)
    fixture.tables["match_sequence_points"] = []
    sequence = fixture.add(
        "match_sequence_points", point_id=point["id"], clip_id=clip["id"], anchor_event_id=serve["id"],
        facts={key: {"confirmed": value} for key, value in {
            "server_side": -1, "server_pair": None, "server_player": None,
        }.items()},
    )
    label = fixture.gt_label(point, "unknown", contact=serve, terminal_event=bounce, source="human_reviewed")
    label["evidence_json"][SEQUENCE_BINDING] = SequenceOutcomeBinding(
        sequence["id"], point["id"], {
            "winner_team": "A", "server_team": "A", "score_before": count_to_dict(ScoreCount()),
            "score_after": count_to_dict(ScoreCount(points=(1, 0))),
        },
    ).record()
    fixture.tables["player_position_samples"] = []
    for phase, event in (("serve_contact", serve), ("point_end", bounce)):
        for player in ("A1", "A2", "B1", "B2"):
            held = player == "A1"
            fixture.add(
                "player_position_samples", clip_id=clip["id"], point_id=point["id"], event_id=event["id"],
                player_id=player, phase=phase, side=player[0], winner_side="A",
                outcome="won" if player[0] == "A" else "lost", y=-4.0, missing_reason=None,
                zone=None if held else "behind_baseline",
                zone_missing_reason="timing_window_crosses_zone" if held else None,
                quality_json={"position_valid": True}, evidence_json={"source_event_id": event["source_event_id"]},
            )
    for best in (False, True):
        policy = InputPolicy.for_mode(
            REVIEWED_SEQUENCE, oracle=False, sequence_identity="match_default", best_estimate=best,
            outcome_gt=OutcomeGtPolicy(release["gt_sha256"], ("human_reviewed",), "high"),
        )
        _, cells = aggregate_statistics(fixture.tables, input_policy=policy, generation="fixture")
        records = {
            cell.record.filters["phase"]: cell.record for cell in cells
            if cell.record.metric_id == "position.zone_share" and cell.record.subject_id == "A"
            and cell.record.filters["outcome"] == "won" and cell.record.filters["zone"] == "behind_baseline"
        }
        serve_cell, end_cell = records["serve_contact"], records["point_end"]
        if best:
            assert serve_cell.candidate_count == serve_cell.denominator == end_cell.denominator == 0
            assert end_cell.candidate_count == end_cell.unknown_count == 2
            for record, interval in ((serve_cell, [10, 11]), (end_cell, [40, 41])):
                [proof] = record.filters["confirmation_evidence"]["estimated_inputs"]
                assert proof["rule"] == "outside_play_no_contact" and proof["value"] == interval
        else:
            for record in (serve_cell, end_cell):
                assert (record.candidate_count, record.denominator, record.numerator) == (2, 1, 1)
                assert record.filters["confirmation_evidence"]["estimated_inputs"] == []
