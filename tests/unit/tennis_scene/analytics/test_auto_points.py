"""Stored state-machine points: bounds, attempt numbering bases and team mapping."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pytest

from src.tennis_scene.analytics.db.auto_points import point_frames
from src.tennis_scene.analytics.input_policy import InputPolicy, validate_inputs
from src.tennis_scene.analytics.point_outcome.auto_point import (
    OUTCOME_COLUMNS,
    AutoPointInference,
    PointSegment,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    SCORE_EVIDENCE,
    reconstruct_auto_ledger,
    score_columns,
    score_configuration,
    score_evidence,
)
from src.tennis_scene.analytics.point_outcome.evidence import CONTACT_TIME_GUARD_FRAMES
from src.tennis_scene.analytics.point_outcome.inputs import AUTO_SOURCE, digest_json
from src.tennis_scene.analytics.point_outcome.rule_evidence import (
    _team_at,
    serve_number_reasons,
)
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.ball_events.rules import BallEvent


def _attempt(number: int | None, result: Any) -> ServeAttempt:
    return ServeAttempt(number, 0, result, None, "rule:1:shot", None)


@pytest.mark.parametrize(
    ("attempts", "reasons"),
    [
        (
            [(1, "fault"), (2, "let"), (2, "in")],
            [
                "rule_first_serve_after_clip_start",
                "rule_fault_transition",
                "rule_let_replay",
            ],
        ),
        (
            [(None, "fault"), (None, "in")],
            ["rule_serve_within_clip_lead_in", "serve_number_unknown"],
        ),
    ],
)
def test_attempt_numbering_basis_names_the_rule_that_set_the_number(
    attempts: list[tuple[int | None, str]], reasons: list[str]
) -> None:
    rows = [_attempt(number, result) for number, result in attempts]
    assert serve_number_reasons(rows, "clip_start") == reasons


@pytest.mark.parametrize(("terminal", "end"), [(80, 80), (None, 119)])
def test_point_ends_at_its_terminal_contact_or_the_segment_end(
    terminal: int | None, end: int
) -> None:
    inference = AutoPointInference(
        "point",
        PointSegment(5, 120, "oracle_clip"),
        PointOutcome(terminal_frame=terminal),
        (),
        frozenset(),
        "a" * 64,
        {},
    )
    assert point_frames(inference) == (5, end)


_PAIRS: list[dict[str, Any]] = [
    {"id": 1, "court_side": 1, "start_frame": 0, "end_frame": 60, "scoring_team": "A"},
    {"id": 2, "court_side": 1, "start_frame": 60, "end_frame": 90, "scoring_team": None},
    {"id": 3, "court_side": -1, "start_frame": 0, "end_frame": 90, "scoring_team": "B"},
    {"id": 4, "court_side": -1, "start_frame": 40, "end_frame": 90, "scoring_team": "A"},
]


@pytest.mark.parametrize(
    ("side", "frame", "expected"),
    [
        (1, 59, ("A", 1, None)),
        # Pair spans are half-open, so frame 60 belongs to the next pair.
        (1, 60, (None, 2, "scoring_team_unresolved")),
        (1, 90, (None, None, "court_pair_unresolved")),
        (-1, 10, ("B", 3, None)),
        (-1, 50, (None, None, "court_pair_unresolved")),
        (None, 10, (None, None, "court_side_undecided")),
        (1, None, (None, None, "court_side_undecided")),
    ],
)
def test_court_side_maps_to_one_scoring_team_at_the_cited_frame(
    side: int | None, frame: int | None, expected: tuple[Any, ...]
) -> None:
    assert _team_at(_PAIRS, side, frame) == expected


@pytest.fixture
def unreturned_rule_rows() -> dict[str, list[dict[str, Any]]]:
    stream_id, prediction_id, point_id, clip_id = 1, 2, 3, 4
    shot, serve_bounce = "rule:30:shot", "rule:56:bounce"
    reply, first_bounce, second_bounce = "rule:65:shot", "rule:76:bounce", "rule:90:bounce"
    serve = ServeAttempt(1, 0, "in", None, shot, serve_bounce)
    outcome = asdict(PointOutcome(
        terminal_cause="unreturned", cause_detail="rally_unreturned", server_side=1,
        winner_side=-1, terminal_frame=90, terminal_time_s=90 / 30,
        deciding_contact_event_id=reply, terminal_event_id=second_bounce,
        evidence_event_ids=(shot, serve_bounce, reply, first_bounce, second_bounce), serve_attempts=(serve,),
    ))
    columns = {key: outcome.pop(key) for key in OUTCOME_COLUMNS}
    contacts = [
        BallEvent(kind, frame, frame / 30, 0.75, {"support": frame}, ())
        for frame, kind in ((30, "shot"), (56, "bounce"), (65, "shot"), (76, "bounce"), (90, "bounce"))
    ]
    coverage = [[0, 120]]
    segment = PointSegment(0, 120, "oracle_clip").to_record()
    provenance = {
        "estimator_version": "v3",
        "boundaries": "oracle_clip",
        "segment": segment,
        "stream_producer": AUTO_SOURCE,
        "stream_producer_version": "1",
        "stream_input_sha256": "a" * 64,
        "coverage": coverage,
        "contacts_sha256": digest_json([asdict(event) for event in contacts]),
    }
    events = [
        {
            "id": index, "clip_id": clip_id, "point_id": point_id,
            "source_event_id": f"rule:{event.frame}:{event.kind}",
            "event_source": "rule", "event_stream_id": stream_id, "frame": event.frame,
            "kind": event.kind, "confidence": event.score, "status": "probable",
            "frame_uncertainty": CONTACT_TIME_GUARD_FRAMES if event.kind == "bounce" else 0,
            "subtype": None, "court_side": 0,
            "statistical_eligible": True, "in_point": True, "adopted_in_v4": None,
            "excluded_reason": None, "time_s": event.time_s,
            "provenance_json": {"event_evidence": {"flags": [], "features": event.features}},
        }
        for index, event in enumerate(contacts, 1)
    ]
    rules = {"type": "soft_tennis", "match_games": 9}
    summary: dict[str, Any] = {
        "input_mode": "auto",
        "point_inference": {"boundaries": "oracle_clip"},
        "initial_score": {"games": [0, 0], "points": [0, 0]},
        "team_a_court_side": 1,
        SCORE_EVIDENCE: score_configuration(rules, "A"),
    }
    tables: dict[str, list[dict[str, Any]]] = {
        "match_contexts": [{"sport_type": "soft_tennis", "rules_json": rules, "first_server": "A"}],
        "ingest_runs": [{
            "summary_json": summary, "derived_inputs_sha256": digest_json(summary),
            "projects_json_sha256": None, "manual_supplement_sha256": None,
        }],
        "clips": [{
            "id": clip_id, "clip_id": "video_000/clip_000",
            "global_start_sec": 0.0, "global_end_sec": 4.0,
            "fps": 30, "num_frames": 120, "annotation_sha256": None,
            "metadata_json": {"input_mode": "auto", "point_inference": {
                "source": "point_rule", "boundaries": "oracle_clip", "points": 1,
            }},
        }],
        "event_streams": [{
            "id": stream_id, "clip_id": clip_id, "source_kind": "rule", "producer": AUTO_SOURCE,
            "producer_version": "1", "input_sha256": "a" * 64,
            "coverage": coverage, "status": "complete",
        }],
        "ball_events": events,
        "point_outcome_predictions": [{
            "id": prediction_id, "event_stream_id": stream_id, "clip_id": clip_id,
            "point_key": "point", "match_point_key": "match-point",
            "input_mode": "auto_events", "estimator_version": "v3",
            "input_sha256": digest_json(provenance), "provenance_json": provenance,
            "evidence_json": outcome, **columns,
        }],
        "points": [{
            "id": point_id, "clip_id": clip_id, "outcome_prediction_id": prediction_id,
            "point_key": "point", "match_point_key": "match-point",
            "start_frame": 0, "end_frame": 90, "terminal_cause": "unreturned",
            "terminal_cause_source": "point_rule", "error_assessment_source": None,
            "server_team": "A", "winner_team": "B", "score_source": None,
            "evidence_json": {
                "source": "point_rule", "segment": segment,
                "server_side": 1, "winner_side": -1, "server_frame": 30, "winner_frame": 90,
                "winner_pair_assignment_id": 12, "server_pair_assignment_id": 11,
                "winner_team_missing_reason": None, "server_team_missing_reason": None,
                "cause_detail": "rally_unreturned", "confidence": outcome["confidence"],
                "hold_reason": None, "cause_hold_reason": None,
                "evidence_ball_event_ids": [1, 2, 3, 4, 5], "terminal_source_event_id": second_bounce,
                "terminal_ball_event_id": 5, "deciding_contact_source_event_id": reply,
                "deciding_contact_ball_event_id": 3,
            },
        }],
        "serve_attempts": [{
            "point_id": point_id, "clip_id": clip_id, "attempt_index": 0,
            "ball_event_id": 1, "source_kind": "point_rule", "serve_number": 1,
            "replay_index": 0, "result": "in", "fault_cause": None,
            "evidence_json": {
                "source": "point_rule", "prediction_id": prediction_id,
                "source_event_id": shot, "outcome_source_event_id": serve_bounce,
                "evidence_ball_event_ids": [1, 2], "number_reason": "rule_first_serve_after_oracle_clip",
                "result_reason": None, "rule_hold_reason": None, "corroborating_bounce_frame": None,
            },
        }],
        "team_pair_assignments": [
            {
                "id": row_id, "clip_id": clip_id, "court_side": side, "scoring_team": team,
                "start_frame": 5, "end_frame": 100, "evidence_json": {"source": "auto_link"},
            }
            for row_id, side, team in ((11, 1, "A"), (12, -1, "B"))
        ],
        "shot_hitter_estimates": [],
        "player_identity_maps": [],
    }
    ledger = reconstruct_auto_ledger(
        summary, tables["clips"], tables["points"], tables["team_pair_assignments"],
    )
    [point] = tables["points"]
    state = ledger.points[point_id]
    point.update(score_columns(state))
    point["evidence_json"][SCORE_EVIDENCE] = score_evidence(state)
    return tables


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("contact_features", "rule stream contact digest"),
        ("support_ineligible", "eligible rule stream"),
        ("attempt_hold", "serve attempts differ from the cited prediction"),
        ("missing_winner_team", "scoring team disagrees with the court pair"),
        ("missing_server_team", "scoring team disagrees with the court pair"),
    ],
)
def test_rule_inputs_reject_evidence_edits_that_change_statistics(
    unreturned_rule_rows: dict[str, list[dict[str, Any]]], change: str, error: str,
) -> None:
    policy = InputPolicy.for_mode("auto", event_source="rule")
    validate_inputs(unreturned_rule_rows, policy)
    bounce = unreturned_rule_rows["ball_events"][3]
    if change == "contact_features":
        bounce["provenance_json"]["event_evidence"]["features"] = {"support": -60}
    elif change == "support_ineligible":
        # This landing supports the result; the second bounce is the terminal contact.
        bounce["statistical_eligible"] = False
    elif change == "attempt_hold":
        unreturned_rule_rows["serve_attempts"][0]["evidence_json"]["point_context_reason"] = (
            "serve_restart_interrupted"
        )
    else:
        unreturned_rule_rows["points"][0][change.removeprefix("missing_")] = None
    with pytest.raises(ValueError, match=error):
        validate_inputs(unreturned_rule_rows, policy)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
    ],
)
def test_policy_rejects_incompatible_rules_in_saved_auto_summary(
    unreturned_rule_rows: dict[str, list[dict[str, Any]]],
    extra: dict[str, Any],
    message: str,
) -> None:
    [run] = unreturned_rule_rows["ingest_runs"]
    summary = run["summary_json"]
    rules = summary[SCORE_EVIDENCE]["rules"]
    summary[SCORE_EVIDENCE]["rules"] = {**rules, **extra}
    run["derived_inputs_sha256"] = digest_json(summary)
    with pytest.raises(ValueError, match=message):
        validate_inputs(unreturned_rule_rows, InputPolicy.for_mode("auto", event_source="rule"))


def test_policy_rejects_auto_without_a_score_ledger(
    unreturned_rule_rows: dict[str, list[dict[str, Any]]],
) -> None:
    policy = InputPolicy.for_mode("auto", event_source="rule")
    validate_inputs(unreturned_rule_rows, policy)
    [run] = unreturned_rule_rows["ingest_runs"]
    del run["summary_json"][SCORE_EVIDENCE]
    run["derived_inputs_sha256"] = digest_json(run["summary_json"])
    [point] = unreturned_rule_rows["points"]
    del point["evidence_json"][SCORE_EVIDENCE]
    point.update(
        score_status="unknown", score_source=None, score_before_json=None, score_after_json=None,
    )
    with pytest.raises(ValueError, match="Automatic scores require a versioned reconstruction"):
        validate_inputs(unreturned_rule_rows, policy)


@pytest.fixture
def empty_observed_rule_rows(
    unreturned_rule_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    tables = unreturned_rule_rows
    for table in ("points", "ball_events", "point_outcome_predictions", "serve_attempts"):
        tables[table].clear()
    [clip] = tables["clips"]
    [run] = tables["ingest_runs"]
    summary = run["summary_json"]
    summary["oracle_clip_boundaries"] = False
    summary["point_inference"]["boundaries"] = "observed"
    run["derived_inputs_sha256"] = digest_json(summary)
    clip["metadata_json"]["point_inference"].update(
        boundaries="observed", points=0, missing_reason="no_point_segment_detected",
    )
    ledger = reconstruct_auto_ledger(summary, tables["clips"], tables["points"])
    clip["metadata_json"][SCORE_EVIDENCE] = score_evidence(ledger.empty_clips[clip["id"]])
    return tables


@pytest.mark.parametrize("version", ["v2", "v1"])
def test_policy_checks_contact_replay_version_without_points(
    empty_observed_rule_rows: dict[str, list[dict[str, Any]]], version: str,
) -> None:
    [stream] = empty_observed_rule_rows["event_streams"]
    producer = f"analytics.observed_contact_replay.{version}"
    provenance = {"adapter_version": producer, "selection_sha256": digest_json([])}
    stream.update(
        producer=producer, producer_version=digest_json(provenance), provenance_json=provenance,
    )
    policy = InputPolicy.for_mode("auto", event_source="rule", oracle=False)
    if version == "v2":
        validate_inputs(empty_observed_rule_rows, policy)
    else:
        with pytest.raises(ValueError, match="video_000/clip_000: Unsupported rule stream producer"):
            validate_inputs(empty_observed_rule_rows, policy)


@pytest.mark.parametrize(
    ("version", "message"),
    [
        pytest.param("v1", "Unsupported Auto score estimator", id="old"),
        pytest.param(None, "Automatic scores require a versioned reconstruction", id="missing"),
    ],
)
def test_policy_requires_a_current_auto_score_ledger_without_points(
    empty_observed_rule_rows: dict[str, list[dict[str, Any]]], version: str | None, message: str,
) -> None:
    [run] = empty_observed_rule_rows["ingest_runs"]
    summary = run["summary_json"]
    if version is None:
        [clip] = empty_observed_rule_rows["clips"]
        del summary[SCORE_EVIDENCE]
        del clip["metadata_json"][SCORE_EVIDENCE]
    else:
        summary[SCORE_EVIDENCE]["estimator_version"] = f"analytics.auto_score.{version}"
    run["derived_inputs_sha256"] = digest_json(summary)
    policy = InputPolicy.for_mode("auto", event_source="rule", oracle=False)
    with pytest.raises(ValueError, match=message):
        validate_inputs(empty_observed_rule_rows, policy)
