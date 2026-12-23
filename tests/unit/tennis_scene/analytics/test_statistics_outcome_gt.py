"""Outcome GT policies, the serve attempt overlay and GT routes in statistics cells."""

from __future__ import annotations

from typing import Any

import pytest

from src.tennis_scene.analytics.comparison.report import compare_cells, index_cells
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import MetricRecord
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_SOURCE_KINDS,
)
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_line_calls import compare_geometry_line_calls
from src.tennis_scene.analytics.statistics_outcome_gt import (
    BELOW_MIN_CONFIDENCE,
    CAUSE_SOURCES_CONFLICT,
    GT_LABEL_MISSING,
    SERVE_GT_CONFLICT,
    SOURCE_NOT_SELECTED,
    OutcomeGtPolicy,
    PointOutcomeGt,
    overlay_serve_attempts,
    select_outcome_gt,
)
from tests.support.tennis_scene.analytics_statistics import (
    FIXTURE_GT_POLICY,
    FIXTURE_GT_SHA256,
    MatchFixture,
)

LOW = OutcomeGtPolicy(FIXTURE_GT_SHA256, GT_SOURCE_KINDS, "low")
NO_DRAFTS = OutcomeGtPolicy(
    FIXTURE_GT_SHA256, ("human_reviewed", "human_corrected"), "low"
)
POLICIES = {"none": None, "default": FIXTURE_GT_POLICY, "low": LOW}
POLICIES["no_drafts"] = NO_DRAFTS


def _cell(
    cells: list[Cell], metric_id: str, subject_id: str, **filters: Any
) -> MetricRecord:
    record: MetricRecord = next(
        cell.record
        for cell in cells
        if (cell.record.metric_id, cell.record.subject_type, cell.record.subject_id)
        == (metric_id, "team", subject_id)
        and {
            key: value
            for key, value in cell.record.filters.items()
            if key
            not in (
                "generation",
                "serve_number_evidence",
                "confirmation_evidence",
                "mode",
                "input_policy",
            )
        }
        == filters
    )
    return record


def _routes(record: MetricRecord) -> dict[str, Any]:
    routes: dict[str, Any] = record.filters["confirmation_evidence"]["by_route"]
    return routes


def _derived(attempt: Row) -> Row:
    attempt.update(
        source_kind="derived_annotation_score",
        evidence_json={"number_reason": "initial_or_transition_unconfirmed"},
    )
    return attempt


@pytest.mark.parametrize(
    ("sha256", "sources", "confidence"),
    [
        ("0" * 63, GT_SOURCE_KINDS, "high"),
        (FIXTURE_GT_SHA256, (), "high"),
        (FIXTURE_GT_SHA256, ("ai_draft", "ai_draft"), "high"),
        (FIXTURE_GT_SHA256, ("ai_draft", "manual_confirmed"), "high"),
        (FIXTURE_GT_SHA256, GT_SOURCE_KINDS, "unknown"),
    ],
    ids=["bad_sha", "no_sources", "duplicate", "manual_is_not_gt", "confidence"],
)
def test_policy_rejects_values_outside_the_gt_vocabulary(
    sha256: str, sources: tuple[str, ...], confidence: str
) -> None:
    with pytest.raises(ValueError):
        OutcomeGtPolicy.from_args(sha256, sources, confidence)


def test_policy_order_json_and_label_holds() -> None:
    policy = OutcomeGtPolicy.from_args(
        FIXTURE_GT_SHA256, ["human_corrected", "ai_draft"], "high"
    )
    assert policy.sources == ("ai_draft", "human_corrected")
    assert OutcomeGtPolicy.from_json(policy.to_json()) == policy
    assert OutcomeGtPolicy.from_json(None) is None
    with pytest.raises(ValueError, match="Invalid stored"):
        OutcomeGtPolicy.from_json({**policy.to_json(), "extra": 1})
    labels = [
        {"label_source_kind": source, "confidence": confidence}
        for source, confidence in (
            ("ai_draft", "high"),
            ("ai_draft", "low"),
            ("human_reviewed", "high"),
            ("human_reviewed", "low"),
        )
    ]
    assert [policy.hold(label) for label in labels] == [
        None,
        BELOW_MIN_CONFIDENCE,
        SOURCE_NOT_SELECTED,
        SOURCE_NOT_SELECTED,
    ]
    assert [LOW.hold(label) for label in labels] == [None] * 4
    medium = OutcomeGtPolicy.from_args(
        FIXTURE_GT_SHA256, GT_SOURCE_KINDS, "medium", reference_below_high=True
    )
    levels = [dict(label_source_kind="ai_draft", confidence=level) for level in ("high", "medium", "low")]
    assert [policy.hold(label) for label in levels] == [None, BELOW_MIN_CONFIDENCE, BELOW_MIN_CONFIDENCE]
    assert [medium.hold(label) for label in levels] == [None, None, BELOW_MIN_CONFIDENCE]
    assert [LOW.hold(label) for label in levels] == [None, None, None]
    assert "reference_below_high" not in policy.to_json()
    assert OutcomeGtPolicy.from_json(medium.to_json()) == medium
    with pytest.raises(ValueError, match="must be a boolean"):
        OutcomeGtPolicy.from_json({**medium.to_json(), "reference_below_high": "true"})


def test_selection_needs_a_policy_and_the_release_of_its_sha256() -> None:
    assert select_outcome_gt({}, None) == {}
    fixture = MatchFixture()
    fixture.gt_release(sha256="f" * 64)
    with pytest.raises(ValueError, match="no stored outcome GT"):
        select_outcome_gt(fixture.tables, FIXTURE_GT_POLICY)


def _s3_attempt(
    attempt_id: int,
    event_id: int,
    number: int | None,
    result: str,
    *,
    source: str = "derived_annotation_score",
    fault: str | None = None,
) -> Row:
    return {
        "id": attempt_id,
        "ball_event_id": event_id,
        "serve_number": number,
        "replay_index": 0 if number is not None else None,
        "result": result,
        "fault_cause": fault,
        "source_kind": source,
        "evidence_json": {"number_reason": "observed_fault_transition"},
    }


def _gt_point(
    label_id: int, attempts: list[tuple[int, int | None, str, str | None]], **label: Any
) -> PointOutcomeGt:
    hold = label.pop("hold", None)
    row = {
        "id": label_id,
        "label_source_kind": "ai_draft",
        "confidence": "high",
        **label,
    }
    return PointOutcomeGt(
        row,
        tuple(
            {
                "id": label_id * 10 + index,
                "ball_event_id": event_id,
                "serve_number": number,
                "replay_index": 0 if number is not None else None,
                "result": result,
                "fault_cause": fault,
                "result_basis": "selected_visual_observation",
                "result_evidence_json": {},
            }
            for index, (event_id, number, result, fault) in enumerate(attempts)
        ),
        hold,
    )


def test_overlay_replaces_s3_results_and_keeps_s3_numbers_the_gt_left_open() -> None:
    gt = {
        1: _gt_point(1, [(101, 1, "fault", "out_long"), (102, 2, "in", None)]),
        2: _gt_point(2, [(201, None, "in", None), (202, None, "unknown", None)]),
    }
    rows, diagnostics = overlay_serve_attempts(
        [
            _s3_attempt(1, 101, None, "fault"),
            _s3_attempt(2, 102, 2, "unknown"),
            _s3_attempt(3, 201, 2, "unknown"),
            _s3_attempt(4, 202, 1, "in"),
        ],
        gt,
    )
    assert diagnostics == []
    first, second, unnumbered, unknown = rows
    # The GT numbers the fault S3 left unnumbered and names its line cause.
    assert (first["serve_number"], first["result"], first["fault_cause"]) == (
        1,
        "fault",
        "out_long",
    )
    assert (second["serve_number"], second["result"]) == (2, "in")
    assert (unnumbered["serve_number"], unnumbered["result"]) == (2, "in")
    assert unnumbered["evidence_json"]["outcome_gt"]["numbered"] is False
    assert unnumbered["evidence_json"]["s3_observation"]["result"] == "unknown"
    assert {row["source_kind"] for row in rows[:3]} == {"outcome_gt"}
    # A GT result of unknown carries nothing over, so S3's own row is unchanged.
    assert unknown == _s3_attempt(4, 202, 1, "in")


@pytest.mark.parametrize(("sequence", "label"), [
    ("net", "net_fault"), ("long", "out_long"), ("wide", "out_wide"), ("long_wide", "out_both"),
])
def test_sequence_fault_uses_gt_vocabulary_only_for_comparison(sequence: str, label: str) -> None:
    attempt = _s3_attempt(1, 101, 1, "fault", source="match_sequence", fault=sequence)
    rows, diagnostics = overlay_serve_attempts([attempt], {1: _gt_point(1, [(101, 1, "fault", label)])})
    assert not diagnostics
    assert rows[0]["source_kind"] == "outcome_gt" and rows[0]["fault_cause"] == label
    assert rows[0]["evidence_json"]["s3_observation"]["fault_cause"] == sequence
    _, conflict = overlay_serve_attempts([attempt], {1: _gt_point(1, [(101, 1, "fault", "other")])})
    assert conflict[0]["reason"] == SERVE_GT_CONFLICT and conflict[0]["fields"] == ["fault_cause"]


def test_overlay_flags_conflicts_and_never_overrides_manual_review() -> None:
    gt = {
        1: _gt_point(1, [(101, 2, "in", None), (102, 1, "in", None)]),
        2: _gt_point(2, [(201, 1, "in", None)], hold=BELOW_MIN_CONFIDENCE),
        3: _gt_point(3, [(301, 1, "in", None)]),
    }
    derived = _s3_attempt(1, 101, 1, "in")
    manual = _s3_attempt(2, 102, 1, "fault", source="manual_confirmed")
    held = _s3_attempt(3, 201, 1, "unknown")
    rows, diagnostics = overlay_serve_attempts([derived, manual, held], gt)
    assert rows[0]["source_kind"] == "derived_annotation_score"
    assert rows[0]["evidence_json"]["outcome_gt_conflict"]["fields"] == ["serve_number"]
    assert rows[1:] == [manual, held]
    assert [(row["reason"], row.get("fields")) for row in diagnostics] == [
        (SERVE_GT_CONFLICT, ["serve_number"]),
        ("outcome_gt_conflicts_with_manual_attempt", ["result"]),
        ("outcome_gt_serve_attempt_unmatched", None),
    ]
    assert diagnostics[-1]["ball_event_id"] == 301


def _scenario(policy: OutcomeGtPolicy | None) -> tuple[MatchFixture, dict[str, Row]]:
    """Three points that store no terminal cause, each with one GT label.

    * ``long``: A serves, B's return lands long. AI draft, high.
    * ``net``: A serves, B returns, A volleys into the net. AI draft, low.
    * ``ace``: B serves an ace. Human corrected, high.
    """
    fixture = MatchFixture(outcome_gt=policy)
    fixture.gt_release()
    rows: dict[str, Row] = {}
    for name, server, winner in (("long", "A", "A"), ("net", "A", "B")):
        point = fixture.point(fixture.clip(), server=server, winner=winner)
        serve = fixture.event(point, 8, "serve_overhead", -1)
        fixture.attribute_to(serve, "A")
        _derived(fixture.attempt(point, serve, 1, "unknown"))
        returned = fixture.event(point, 25, "groundstroke_forehand", 1)
        fixture.attribute_to(returned, "B")
        fixture.geometry(returned)
        rows.update({name: point, f"{name}_serve": serve, f"{name}_return": returned})
    volley = fixture.event(rows["net"], 45, "volley_forehand", -1)
    fixture.attribute_to(volley, "A")
    fixture.geometry(volley)
    long_label = fixture.gt_label(
        rows["long"], "out_long", rows["long_return"], terminal_frame=40
    )
    fixture.gt_attempt(long_label, rows["long_serve"], 1, "in")
    net_label = fixture.gt_label(rows["net"], "net_error", volley, confidence="low")
    fixture.gt_attempt(net_label, rows["net_serve"], 1, "in")

    ace = fixture.point(fixture.clip(), server="B", winner="B")
    serve = fixture.event(ace, 8, "serve_overhead", 1)
    fixture.attribute_to(serve, "B")
    _derived(fixture.attempt(ace, serve, 1, "unknown"))
    ace_label = fixture.gt_label(
        ace, "unreturned", serve, source="human_corrected", detail="serve_ace"
    )
    fixture.gt_attempt(ace_label, serve, 1, "in")
    rows.update(ace=ace, volley=volley, long_label=long_label, net_label=net_label)
    rows["ace_label"] = ace_label
    return fixture, rows


# Hand counts for each policy: (numerator, denominator, unknown reasons).
_EXPECTED: dict[str, dict[str, tuple[int, int, dict[str, int]]]] = {
    "none": {
        "long": (0, 0, {"terminal_cause_unknown": 1}),
        "net": (0, 0, {"terminal_cause_unknown": 2}),
        "first_in": (0, 0, {"serve_number_independence_unresolved": 2}),
    },
    "default": {
        "long": (1, 1, {}),
        "net": (0, 1, {BELOW_MIN_CONFIDENCE: 1}),
        "first_in": (0, 0, {"serve_number_independence_unresolved": 1}),
    },
    "low": {
        "long": (1, 1, {}),
        "net": (1, 2, {}),
        "first_in": (0, 0, {}),
    },
    "no_drafts": {
        "long": (0, 0, {SOURCE_NOT_SELECTED: 1}),
        "net": (0, 1, {SOURCE_NOT_SELECTED: 1}),
        "first_in": (0, 0, {"serve_number_independence_unresolved": 2}),
    },
}


@pytest.mark.parametrize("name", list(POLICIES))
def test_each_run_applies_its_own_policy_and_marks_draft_units(name: str) -> None:
    policy = POLICIES[name]
    fixture, rows = _scenario(policy)
    data, cells = fixture.aggregate()
    assert all(
        cell.record.filters["input_policy"]["outcome_gt"]
        == (policy.to_json() if policy else None)
        for cell in cells
    )
    records = {
        "long": _cell(
            cells, "point.terminal_cause_count", "B", terminal_cause="out_long"
        ),
        "net": _cell(
            cells, "point.terminal_cause_count", "A", terminal_cause="net_error"
        ),
        "first_in": _cell(cells, "serve.first_in_rate", "A"),
    }
    for key, (numerator, denominator, unknown) in _EXPECTED[name].items():
        record = records[key]
        assert (record.numerator, record.denominator) == (numerator, denominator), key
        cell = next(cell for cell in cells if cell.record is record)
        assert cell.unknown_by_reason == unknown, key
    gt_cells: dict[str, Any] = {
        key: _routes(record).get(route)
        for key, record, route in (
            ("long", records["long"], "outcome_gt_terminal_cause"),
            ("net", records["net"], "outcome_gt_terminal_cause"),
            ("first_in", records["first_in"], "outcome_gt_visual_serve_result"),
        )
    }
    if name in ("none", "no_drafts"):
        assert gt_cells["long"] is None and gt_cells["first_in"] is None
    else:
        assert gt_cells["first_in"]["excluded_by_reason"] == {
            "outcome_dependent_confirmation": 1 if name == "default" else 2
        }
        assert gt_cells["long"]["outcome_gt_sources"] == {
            "ai_draft": {"candidates": 1, "adopted": 1}
        }
        assert gt_cells["long"]["draft_unit_ids"] == [rows["long"]["id"]]
        assert records["long"].source_ids[
            "denominator_support_outcome_gt_label_ids"
        ] == [rows["long_label"]["id"]]
    if name == "none":
        assert gt_cells["net"] is None
        return
    net = gt_cells["net"]
    drafts = [rows["net"]["id"]] if name == "low" else []
    assert net["draft_unit_ids"] == drafts
    sources = {"human_corrected": {"candidates": 1, "adopted": 1}}
    if name == "low":
        sources["ai_draft"] = {"candidates": 1, "adopted": 1}
    assert net["outcome_gt_sources"] == sources
    ace = _cell(cells, "serve.ace_rate", "B")
    assert (ace.numerator, ace.denominator) == (1, 1)
    assert _routes(ace)["outcome_gt_terminal_cause"]["draft_unit_ids"] == []
    assert data.outcome_gt_diagnostics == ()


def test_reference_policy_marks_scalar_values_that_use_lower_confidence_gt() -> None:
    policy = OutcomeGtPolicy(FIXTURE_GT_SHA256, GT_SOURCE_KINDS, "low", reference_below_high=True)
    fixture, rows = _scenario(policy)
    s3_attempt = next(
        row for row in fixture.tables["serve_attempts"]
        if row["ball_event_id"] == rows["net_serve"]["id"]
    )
    s3_attempt["serve_number"] = None
    gt_attempt = next(
        row for row in fixture.tables["point_outcome_gt_serve_attempts"]
        if row["label_id"] == rows["net_label"]["id"]
    )
    gt_attempt["serve_number"] = 2
    _, cells = fixture.aggregate()

    reference = _cell(cells, "point.terminal_cause_count", "A", terminal_cause="net_error")
    assert (reference.value, reference.estimate_kind) == (1.0, "reference")
    assert {label["confidence"] for label in reference.filters["confirmation_evidence"]["outcome_gt_labels"]} == {"high", "low"}
    high = _cell(cells, "point.terminal_cause_count", "B", terminal_cause="out_long")
    assert (high.value, high.estimate_kind) == (1.0, "exact")
    second = _cell(cells, "serve.second_point_win_rate", "A")
    assert (second.value, second.estimate_kind) == (0.0, "reference")
    assert second.source_ids["denominator_support_outcome_gt_label_ids"] == [rows["net_label"]["id"]]
    assert second.source_ids["denominator_support_serve_attempt_ids"] == [s3_attempt["id"]]
    scored = _cell(cells, "point.win_rate", "A")
    assert (scored.value, scored.estimate_kind) == (1 / 3, "exact")
    bounded = _cell(cells, "serve.first_in_rate", "A")
    assert (bounded.estimate_kind, bounded.lower_bound, bounded.upper_bound) == ("bounds", 0.0, 1.0)


def test_comparison_preserves_c1_adopted_draft_units_per_case() -> None:
    fixture, rows = _scenario(FIXTURE_GT_POLICY)
    _, selected = fixture.aggregate()
    fixture.outcome_gt = NO_DRAFTS
    _, excluded = fixture.aggregate()
    slices = {"gt": selected, "substitution": excluded}
    result = compare_cells({
        case: index_cells(cells, fixture.tables)
        for case, cells in slices.items()
    })
    [point] = [
        row
        for row in result["metrics"]["point.terminal_cause_count"]["cells"]
        if row["subject_id"] == "B" and row["filters"] == {"terminal_cause": "out_long"}
    ]
    route = "outcome_gt_terminal_cause"
    selected_routes = point["cells"]["gt"]["confirmation_evidence"]["by_route"]
    excluded_routes = point["cells"]["substitution"]["confirmation_evidence"]["by_route"]
    assert selected_routes[route]["outcome_gt_sources"] == {
        "ai_draft": {"candidates": 1, "adopted": 1}
    }
    assert selected_routes[route]["draft_unit_ids"] == [rows["long"]["id"]]
    assert route not in excluded_routes


@pytest.mark.parametrize(
    ("basis", "result", "fault", "route"),
    [
        ("returned_after_bounce", "in", None, "outcome_gt_serve_by_return"),
        ("visual_ace", "in", None, "outcome_gt_serve_by_ace"),
        (
            "selected_visual_observation",
            "fault",
            "net_fault",
            "outcome_gt_serve_net_fault",
        ),
        (
            "selected_visual_observation",
            "fault",
            "out_long",
            "outcome_gt_visual_serve_result",
        ),
    ],
    ids=["returned_in", "ace", "visual_net_fault", "visual_line_fault"],
)
def test_gt_serve_confirmation_excludes_result_selected_evidence(
    basis: str, result: str, fault: str | None, route: str
) -> None:
    fixture = MatchFixture(outcome_gt=FIXTURE_GT_POLICY)
    fixture.gt_release()
    point = fixture.point(fixture.clip())
    serve = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attribute_to(serve, "A")
    _derived(fixture.attempt(point, serve, 1, "unknown"))
    label = fixture.gt_label(point, "net_error")
    fixture.gt_attempt(label, serve, 1, result, fault=fault, result_basis=basis)
    fixture.geometry(
        serve,
        bins_json={"landing_lane": "center"},
        landing_source_kind="observed",
        landing_result="in",
        landing_missing_reason=None,
    )
    _, cells = fixture.aggregate()
    first_in = _cell(cells, "serve.first_in_rate", "A")
    assert (first_in.value, first_in.denominator) == (None, 0)
    assert _routes(first_in)[route]["excluded_by_reason"] == {
        "outcome_dependent_confirmation": 1
    }
    assert first_in.source_ids["excluded_support_outcome_gt_label_ids"] == [label["id"]]
    if fault != "net_fault":
        landing = _cell(
            cells, "conditional.landing_out_rate", "A", bins={"landing_lane": "center"}
        )
        assert (landing.value, landing.denominator) == (None, 0)
        assert _routes(landing)[route]["excluded_by_reason"] == {
            "outcome_dependent_confirmation": 1
        }


def test_unclassified_gt_serve_preserves_s3_and_reports_its_unknown_reason() -> None:
    gt = _gt_point(1, [(101, 1, "in", None)])
    gt.attempts[0].update(
        result_basis="unknown",
        result_evidence_json={"reason": "terminal_gt_serve_observations_missing"},
    )
    s3 = _s3_attempt(1, 101, 1, "unknown")
    attempts, diagnostics = overlay_serve_attempts([s3], {1: gt})
    assert attempts == [s3]
    assert diagnostics == [
        {
            "reason": "terminal_gt_serve_observations_missing",
            "label_id": 1,
            "serve_attempt_id": 10,
            "ball_event_id": 101,
        }
    ]


def test_gt_terminal_shot_is_outcome_dependent_even_with_observed_landing() -> None:
    fixture, rows = _scenario(FIXTURE_GT_POLICY)
    serve = rows["long_serve"]
    landing = {
        "bins_json": {"landing_lane": "center", "contact_height": "1.0-1.5m"},
        "landing_source_kind": "observed",
        "landing_missing_reason": None,
        "line_margin_m": 0.8,
    }
    fixture.geometry(serve, **landing, landing_result="in")
    fixture.tables["shot_geometry_features"][0].update(
        **landing, landing_result="out_long", quality_json={"landing_region": "opponent_half"},
    )
    _, cells = fixture.aggregate()
    error = _cell(cells, "shot.terminal_error_rate", "B")
    assert (error.value, error.denominator) == (None, 0)
    excluded = error.filters["confirmation_evidence"]["excluded_units"]
    assert excluded[str(rows["long_return"]["id"])] == {
        "route": "outcome_gt_terminal_cause",
        "reason": "outcome_dependent_confirmation",
        "outcome_gt_label_source_kinds": ["ai_draft"],
    }
    assert error.source_ids["excluded_support_outcome_gt_label_ids"] == [
        rows["long_label"]["id"]
    ]
    landing_rate = _cell(
        cells, "conditional.landing_out_rate", "A", bins={"landing_lane": "center"}
    )
    assert (landing_rate.numerator, landing_rate.denominator) == (0, 0)
    assert landing_rate.excluded_by_reason["outcome_dependent_confirmation"] == 1
    returned = _cell(
        cells, "conditional.landing_out_rate", "B", bins={"landing_lane": "center"}
    )
    assert returned.denominator == 0
    assert returned.excluded_by_reason["outcome_dependent_confirmation"] == 1
    # The geometry candidate counts both landings under its own fixed route.
    for subject, expected in (("A", (0, 1)), ("B", (1, 1))):
        candidate = _cell(
            cells,
            "conditional.landing_geometry_out_rate",
            subject,
            bins={"landing_lane": "center"},
        )
        assert (candidate.numerator, candidate.denominator) == expected
        routes = set(_routes(candidate)) - {"outside_population", "unconfirmed"}
        assert routes == {"geometry_line_call_candidate"}

    # S4 applies its own line rule to the same shot. Its two-sided route takes precedence.
    geometry = fixture.tables["shot_geometry_features"][0]
    geometry["landing_result"] = "in"
    data, cells = fixture.aggregate(geometry_line_call_reference=True)
    team_b = [
        _cell(cells, "shot.terminal_error_rate", "B"),
        _cell(cells, "conditional.shot_error_rate", "B", bins={"contact_height": "1.0-1.5m"}, shot_role="return"),
        _cell(cells, "conditional.landing_out_rate", "B", bins={"landing_lane": "center"}),
    ]
    for cell_record in team_b:
        assert (cell_record.value, cell_record.denominator, cell_record.estimate_kind) == (0.0, 1, "reference")
        assert cell_record.source_ids["denominator_support_shot_geometry_ids"] == [geometry["id"]]
        evidence = cell_record.filters["confirmation_evidence"]
        assert evidence["geometry_line_calls"][str(rows["long_return"]["id"])]["result"] == "in"
        assert evidence["by_route"]["geometry_line_call_candidate"]["outcome_dependent"] is False
    clips = {clip["id"]: clip for clip in fixture.tables["clips"]}
    report = compare_geometry_line_calls(data.contacts, clips, ("geometry", "ai_draft"))
    assert report["by_source"]["outcome_gt"] == dict(agreement=0, disagreement=1, in_out_disagreement=1, label_conflict=0)
    mismatch = report["disagreements"][0]
    assert (mismatch["reference_result"], mismatch["geometry_result"], mismatch["outcome_gt_label_id"]) == (
        "out_long", "in", rows["long_label"]["id"],
    )


def test_geometric_first_serve_requires_independent_numbering_and_keeps_reviews() -> None:
    fixture = MatchFixture()
    cases = (
        ("A", "A", "unknown", "derived_annotation_score", "confirmed_start_and_transitions", "in"),
        ("A", "B", "in", "derived_annotation_score", "confirmed_start_and_transitions", "out_wide"),
        ("A", "B", "in", "manual_confirmed", "manual_confirmed", "out_wide"),
        ("B", "A", "fault", "derived_annotation_score", "observed_fault_transition", "out_wide"),
        ("B", "B", "in", "derived_annotation_score", "confirmed_start_and_transitions", "uncertain"),
    )
    for server, winner, prior, source, basis, call in cases:
        point = fixture.point(fixture.clip(), server=server, winner=winner)
        shot = fixture.event(point, 8, "serve_overhead", -1)
        fixture.attribute_to(shot, server)
        attempt = fixture.attempt(point, shot, 1, prior, fault="out_wide" if prior == "fault" else None)
        attempt.update(source_kind=source, evidence_json={"number_reason": basis, "result_reason": "certain_in_point_return"})
        fixture.geometry(shot, landing_source_kind="observed", landing_result=call,
                         landing_missing_reason=None, quality_json={"landing_region": "service_box"})
    _, baseline = fixture.aggregate()
    data, cells = fixture.aggregate(geometry_line_call_reference=True)
    assert _cell(baseline, "serve.first_in_rate", "A").estimate_kind == "bounds"
    first = _cell(cells, "serve.first_in_rate", "A")
    assert (first.value, first.denominator, first.estimate_kind) == (2 / 3, 3, "reference")
    assert first.source_ids["denominator_support_shot_geometry_ids"] == [1, 2]
    won = _cell(cells, "serve.first_point_win_rate", "A")
    assert (won.value, won.denominator, won.estimate_kind) == (0.5, 2, "reference")
    assert won.source_ids["denominator_support_shot_geometry_ids"] == [1]
    assert won.source_ids["excluded_support_shot_geometry_ids"] == [2]
    error = _cell(cells, "conditional.shot_error_rate", "A", bins={"contact_height": "1.0-1.5m"}, shot_role="serve")
    assert (error.value, error.denominator, error.estimate_kind) == (1 / 3, 3, "reference")
    held = _cell(cells, "serve.first_in_rate", "B")
    assert (held.estimate_kind, held.denominator, held.lower_bound, held.upper_bound) == ("bounds", 0, 0.0, 1.0)
    assert held.excluded_by_reason["serve_number_depends_on_own_result"] == 1
    assert "geometry_line_calls" not in held.filters["confirmation_evidence"]
    clips = {clip["id"]: clip for clip in fixture.tables["clips"]}
    report = compare_geometry_line_calls(data.contacts, clips, ("geometry", "manual_confirmed"))
    assert report["by_source"]["manual_confirmed"] == dict(agreement=0, disagreement=1, in_out_disagreement=1, label_conflict=0)
    assert report["disagreements"][0]["shot_geometry_ids"] == [3]

    fixture.tables["shot_geometry_features"][2]["landing_result"] = "uncertain"
    fixture.tables["serve_attempts"][2].update(
        source_kind="derived_annotation_score", evidence_json={"number_reason": "confirmed_start_and_transitions"},
    )
    _, mixed_cells = fixture.aggregate(geometry_line_call_reference=True)
    mixed = _cell(mixed_cells, "serve.first_in_rate", "A")
    assert (mixed.estimate_kind, mixed.lower_bound, mixed.upper_bound) == ("bounds", 1 / 3, 2 / 3)
    assert mixed.source_ids["denominator_support_shot_geometry_ids"] == [1, 2]


@pytest.mark.parametrize(
    ("kind", "result", "region", "reason"),
    [
        ("observed", "uncertain", "opponent_half", "geometry_line_call_uncertain"),
        ("estimated", "out_long", "opponent_half", "estimated_landing"),
        ("observed", "out_long", "service_box", "geometry_line_call_region_unverified"),
    ],
)
def test_geometry_reference_preserves_unresolved_landing_cases(kind: str, result: str, region: str, reason: str) -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), server="A", winner="B")
    shot = fixture.event(point, 8, "groundstroke_forehand", 1)
    fixture.attribute_to(shot, "B")
    fixture.geometry(shot, bins_json={"landing_lane": "center"}, landing_source_kind=kind,
                     landing_result=result, landing_missing_reason=None,
                     quality_json={"landing_region": region, "line_call_nominal": "out_long"})
    _, cells = fixture.aggregate(geometry_line_call_reference=True, practical=True)
    record = _cell(cells, "conditional.landing_out_rate", "B", bins={"landing_lane": "center"})
    cell = next(cell for cell in cells if cell.record is record)
    assert (record.estimate_kind, record.denominator) == ("unavailable", 0)
    assert reason in (record.excluded_by_reason if kind == "estimated" else cell.unknown_by_reason)
    geometry = _cell(cells, "conditional.landing_geometry_out_rate", "B", bins={"landing_lane": "center"})
    assert geometry.denominator == (1 if region == "service_box" else 0)
    for rate in (record, geometry):
        practical = rate.practical_estimate
        assert practical is not None
        expected = (1, 1) if region == "opponent_half" else (0, None)
        assert (practical.denominator, practical.value) == expected


@pytest.mark.parametrize("missing", ["net_stopped", "tracking_gap"])
def test_missing_landing_bounds_serve_and_shot_rates(missing: str) -> None:
    fixture = MatchFixture()
    for observed in (True, False):
        point = fixture.point(fixture.clip(), server="A", winner="A")
        serve = fixture.event(point, 8, "serve_overhead", -1)
        fixture.attribute_to(serve, "A")
        attempt = fixture.attempt(point, serve, 1, "unknown")
        attempt.update(source_kind="derived_annotation_score", evidence_json={"number_reason": "confirmed_start_and_transitions"})
        fixture.geometry(serve, landing_source_kind="observed" if observed else None,
                         landing_result="in" if observed else None, landing_missing_reason=None if observed else missing,
                         quality_json={"landing_region": "service_box"})

        point = fixture.point(fixture.clip(), server="B", winner="B")
        serve = fixture.event(point, 8, "serve_overhead", 1)
        fixture.attribute_to(serve, "B")
        fixture.attempt(point, serve, 1, "in")
        shot = fixture.event(point, 25, "groundstroke_forehand", -1)
        fixture.attribute_to(shot, "A")
        fixture.geometry(shot, landing_source_kind="observed" if observed else None,
                         landing_result="in" if observed else None, landing_missing_reason=None if observed else missing,
                         quality_json={"landing_region": "opponent_half"})

    _, cells = fixture.aggregate(geometry_line_call_reference=True)
    height = {"contact_height": "1.0-1.5m"}
    for metric, filters, expected in (
        ("serve.first_in_rate", {}, (0.5, 1.0)),
        ("serve.first_point_win_rate", {}, (0.5, 1.0)),
        ("shot.terminal_error_rate", {}, (0.0, 0.5)),
        ("conditional.shot_error_rate", {"bins": height, "shot_role": "serve"}, (0.0, 0.5)),
        ("conditional.shot_error_rate", {"bins": height, "shot_role": "return"}, (0.0, 0.5)),
    ):
        cell = _cell(cells, metric, "A", **filters)
        assert (cell.estimate_kind, cell.value, cell.denominator) == ("bounds", None, 1)
        assert (cell.lower_bound, cell.upper_bound) == expected
        assert cell.excluded_by_reason["geometry_landing_outcome_dependent_missing"] == 1
        assert len(cell.source_ids["denominator_support_shot_geometry_ids"]) == 1


def test_geometry_first_serve_holds_when_second_opportunity_is_confirmed() -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), server="A", winner="A")
    first = fixture.event(point, 8, "serve_overhead", -1)
    second = fixture.event(point, 32, "serve_overhead", -1)
    for serve in (first, second):
        fixture.attribute_to(serve, "A")
    attempt = fixture.attempt(point, first, 1, "unknown")
    attempt.update(source_kind="derived_annotation_score", evidence_json={"number_reason": "confirmed_start_and_transitions"})
    confirmed = fixture.attempt(point, second, 2, "in")
    fixture.geometry(first, landing_source_kind="observed", landing_result="in",
                     landing_missing_reason=None, quality_json={"landing_region": "service_box"})

    data, cells = fixture.aggregate(geometry_line_call_reference=True, practical=True)
    first_win = _cell(cells, "serve.first_point_win_rate", "A")
    second_win = _cell(cells, "serve.second_point_win_rate", "A")
    assert first_win.source_ids["denominator_point_ids"] == []
    assert second_win.source_ids["denominator_point_ids"] == [point["id"]]
    assert first_win.source_ids["support_serve_attempt_ids"] == [attempt["id"], confirmed["id"]]
    per_cell = next(cell for cell in cells if cell.record is first_win)
    assert per_cell.unknown_by_reason == {"geometry_first_serve_conflicts_with_confirmed_second": 1}
    clips = {clip["id"]: clip for clip in fixture.tables["clips"]}
    report = compare_geometry_line_calls(data.contacts, clips, ("geometry", "manual_confirmed"))
    [conflict] = report["disagreements"]
    assert report["by_source"]["manual_confirmed"]["in_out_disagreement"] == 1
    assert (conflict["geometry_result"], conflict["reference_result"], conflict["second_serve_attempt_id"]) == (
        "in", "fault", confirmed["id"],
    )
    first_in = _cell(cells, "serve.first_in_rate", "A")
    practical = first_in.practical_estimate
    assert practical is not None and first_in.denominator == practical.denominator == 0

    geometry = fixture.tables["shot_geometry_features"][0]
    geometry.update(landing_result="uncertain", bins_json={"landing_lane": "center"})
    geometry["quality_json"]["line_call_nominal"] = "in"
    _, best = aggregate_statistics(
        fixture.tables, generation="best",
        input_policy=InputPolicy.for_mode("gt", best_estimate=True, geometry_line_call_reference=True),
    )
    for metric, filters in (("serve.first_in_rate", {}), ("serve.first_point_win_rate", {}),
                            ("conditional.landing_out_rate", {"bins": {"landing_lane": "center"}})):
        held = _cell(best, metric, "A", **filters)
        assert next(item for item in best if item.record is held).unknown_by_reason.get(
            "geometry_first_serve_conflicts_with_confirmed_second"
        ) == 1
        assert any(item["field"] == "geometry_line_call" and item["value"] == "in"
                   for item in held.filters["confirmation_evidence"]["estimated_inputs"])
    del geometry["quality_json"]["line_call_nominal"]
    geometry["landing_source_kind"] = "estimated"
    for result, expected in (("in", None), ("out_long", 0.0)):
        geometry["landing_result"] = result
        _, cells = fixture.aggregate(practical=True)
        first_in = _cell(cells, "serve.first_in_rate", "A")
        practical = first_in.practical_estimate
        assert practical is not None
        assert (first_in.denominator, practical.value) == (0, expected)


def test_low_confidence_legal_serve_is_traced_in_rally_and_unreturned_counts() -> None:
    fixture = MatchFixture(outcome_gt=FIXTURE_GT_POLICY)
    fixture.gt_release()
    point = fixture.point(fixture.clip(), server="A", winner="A", cause="unreturned", cause_source="manual_confirmed")
    shot = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attribute_to(shot, "A")
    _derived(fixture.attempt(point, shot, 1, "unknown"))
    label = fixture.gt_label(point, "unreturned", shot, confidence="low", detail="serve_ace")
    fixture.gt_attempt(label, shot, 1, "in")
    _, high = fixture.aggregate()
    fixture.outcome_gt = OutcomeGtPolicy(FIXTURE_GT_SHA256, GT_SOURCE_KINDS, "low", reference_below_high=True)
    _, maximum = fixture.aggregate()
    for name in ("rally.contact_count", "rally.completed_shot_count"):
        assert next(cell.record for cell in high if cell.record.metric_id == name).estimate_kind == "unavailable"
        cell = next(cell.record for cell in maximum if cell.record.metric_id == name)
        assert (cell.value, cell.estimate_kind) == (1.0, "reference")
        assert cell.source_ids["denominator_support_outcome_gt_label_ids"] == [label["id"]]
    credited = _cell(maximum, "shot.unreturned_point_count", "A")
    assert (credited.value, credited.estimate_kind) == (1.0, "reference")
    assert credited.source_ids["numerator_support_outcome_gt_label_ids"] == [label["id"]]


def test_geometry_comparison_counts_overlapping_labels_once_and_reports_conflict() -> None:
    fixture = MatchFixture(outcome_gt=FIXTURE_GT_POLICY)
    fixture.gt_release()
    labels = []
    for _ in range(2):
        point = fixture.point(fixture.clip(start=10.0), server="A", winner="A", key="shared")
        shot = fixture.event(point, 25, "groundstroke_forehand", 1)
        fixture.attribute_to(shot, "B")
        fixture.geometry(shot, landing_source_kind="observed", landing_result="out_long",
                         landing_missing_reason=None, quality_json={"landing_region": "opponent_half"})
        labels.append(fixture.gt_label(point, "out_long", shot, terminal_frame=30))
    clips = {clip["id"]: clip for clip in fixture.tables["clips"]}
    data, _ = fixture.aggregate(geometry_line_call_reference=True)
    assert len(data.contacts) == 1 and len(data.contacts[0].views) == 2
    report = compare_geometry_line_calls(data.contacts, clips, ("geometry", "ai_draft"))
    assert report["by_source"]["outcome_gt"] == dict(agreement=1, disagreement=0, in_out_disagreement=0, label_conflict=0)

    labels[1]["terminal_cause"] = "out_wide"
    data, _ = fixture.aggregate(geometry_line_call_reference=True)
    report = compare_geometry_line_calls(data.contacts, clips, ("geometry", "ai_draft"))
    assert report["by_source"]["outcome_gt"] == dict(agreement=0, disagreement=0, in_out_disagreement=0, label_conflict=1)
    [conflict] = report["label_conflicts"]
    assert {ref["outcome_gt_label_id"] for ref in conflict["references"]} == {label["id"] for label in labels}
    assert not report["disagreements"]


@pytest.mark.parametrize("outside", [False, True], ids=["own_event", "other_point"])
def test_gt_terminal_event_window_bounds_the_rally_like_the_derived_path(
    outside: bool,
) -> None:
    """The net event's frame window, not its centre frame, ends the evidence.

    The GT file gives the terminal event's centre frame. Cutting the rally
    there would leave the event's own window outside and every rally unknown.
    """
    fixture = MatchFixture(outcome_gt=FIXTURE_GT_POLICY)
    fixture.gt_release()
    clip = fixture.clip()
    point = fixture.point(clip, server="A", winner="B")
    serve = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attribute_to(serve, "A")
    _derived(fixture.attempt(point, serve, 1, "unknown"))
    returned = fixture.event(point, 25, "groundstroke_forehand", 1)
    fixture.attribute_to(returned, "B")
    volley = fixture.event(point, 45, "volley_forehand", -1)
    fixture.attribute_to(volley, "A")
    owner = fixture.point(clip, key="other") if outside else point
    net = fixture.event(owner, 50, "net_fault", kind="net", frame_uncertainty=2)
    label = fixture.gt_label(point, "net_error", volley, terminal_event=net)
    fixture.gt_attempt(label, serve, 1, "in")
    data, cells = fixture.aggregate()
    facts = data.local_points[point["id"]]
    rally_cell = next(
        cell
        for cell in cells
        if (cell.record.metric_id, cell.record.subject_id)
        == ("rally.contact_count", str(point["id"]))
    )
    rally = rally_cell.record
    if outside:
        assert facts.terminal_reason == "terminal_gt_event_outside_point"
        assert (facts.terminal_shot_id, facts.rally_contact_ids) == (None, None)
        assert rally_cell.unknown_by_reason == {
            "rally_boundaries_or_contacts_unknown": 1
        }
        return
    assert (facts.terminal_reason, facts.terminal_shot_id) == (None, volley["id"])
    assert facts.rally_contact_ids == (serve["id"], returned["id"], volley["id"])
    assert facts.rally_completed_ids == (serve["id"], returned["id"])
    terminal = next(shot for shot in facts.shots if shot.id == volley["id"])
    assert terminal.evidence_event_ids == (net["id"],)
    # The rally ends where the GT says, so its fixed route names the AI draft.
    assert (rally.numerator, rally.denominator) == (3, 1)
    route = _routes(rally)["resolved_contact_sequence"]
    assert route["outcome_gt_sources"] == {"ai_draft": {"candidates": 1, "adopted": 1}}
    assert route["draft_unit_ids"] == [point["id"]]


@pytest.mark.parametrize("policy", ["none", "default"])
def test_a_gt_attempt_that_releases_an_s3_hold_marks_the_contact_on_fixed_routes(
    policy: str,
) -> None:
    """GT resolves a held serve and the opponent's return role."""
    fixture = MatchFixture(outcome_gt=POLICIES[policy])
    fixture.gt_release()
    serves = {}
    returned = None
    return_label = None
    for server, side, reason in (
        ("A", -1, "serve_restart_interrupted"),
        ("B", 1, None),
    ):
        point = fixture.point(fixture.clip(), server=server, winner=server)
        serve = fixture.event(point, 8, "serve_overhead", side)
        fixture.attribute_to(serve, server)
        fixture.geometry(
            serve,
            bins_json={"landing_lane": "center"},
            landing_source_kind="observed",
            landing_result="in",
            landing_missing_reason=None,
            line_margin_m=0.8,
        )
        fixture.attempt(point, serve, 1, "unknown").update(
            source_kind="derived_annotation_score",
            evidence_json={"point_context_reason": reason} if reason else {},
        )
        if server == "A":
            fixture.event(point, 16, None, 1, kind="bounce")
            returned = fixture.event(point, 25, "groundstroke_forehand", 1)
            fixture.attribute_to(returned, "B")
            label = fixture.gt_label(point, "net_error", returned)
            return_label = label
        else:
            label = fixture.gt_label(point, "unreturned", serve, detail="serve_ace")
        fixture.gt_attempt(label, serve, 1, "in")
        serves[server] = serve
    assert returned is not None and return_label is not None
    data, cells = fixture.aggregate()
    contact = next(shot for shot in data.contacts if shot.id == returned["id"])
    assert contact.role == ("return" if policy == "default" else None)
    for server, released in (("A", policy == "default"), ("B", False)):
        count = _cell(cells, "shot.count", server)
        candidate = _cell(
            cells,
            "conditional.landing_geometry_out_rate",
            server,
            bins={"landing_lane": "center"},
        )
        for record, route in (
            (count, "confirmed_contact"),
            (candidate, "geometry_line_call_candidate"),
        ):
            group = _routes(record).get(route, {})
            if server == "A" and policy == "none":
                assert record.denominator == 0
                assert group == {}
                continue
            if server == "B" and policy == "default" and route == "confirmed_contact":
                assert record.denominator == 2
                assert group["draft_unit_ids"] == [returned["id"]]
                assert record.source_ids[
                    "denominator_support_outcome_gt_label_ids"
                ] == [return_label["id"]]
                continue
            assert record.denominator == 1
            if released:
                assert group["outcome_gt_sources"] == {
                    "ai_draft": {"candidates": 1, "adopted": 1}
                }
                assert group["draft_unit_ids"] == [serves[server]["id"]]
            else:
                assert "outcome_gt_sources" not in group


@pytest.mark.parametrize(
    ("landing", "reason"),
    [
        ({"landing_result": "uncertain"}, "geometry_line_call_uncertain"),
        ({"landing_result": None}, "geometry_line_call_unavailable"),
    ],
    ids=["uncertain", "no_call"],
)
def test_geometry_candidate_rate_keeps_undecided_calls_unknown(
    landing: dict[str, Any], reason: str
) -> None:
    fixture, rows = _scenario(None)
    fixture.tables["shot_geometry_features"][0].update(
        bins_json={"landing_lane": "left"},
        landing_source_kind="observed",
        landing_missing_reason=None,
        line_margin_m=0.1,
        **landing,
    )
    _, cells = fixture.aggregate()
    candidate = _cell(
        cells,
        "conditional.landing_geometry_out_rate",
        "B",
        bins={"landing_lane": "left"},
    )
    cell = next(cell for cell in cells if cell.record is candidate)
    # The other B contacts have no landing bin: a tracking gap and no geometry.
    assert (candidate.denominator, cell.unknown_by_reason) == (
        0,
        {reason: 1, "tracking_gap": 1, "geometry_missing": 1},
    )


@pytest.mark.parametrize(
    ("source", "cause", "reason", "diagnostic"),
    [
        (
            "manual_confirmed",
            "net_error",
            None,
            "terminal_gt_conflicts_with_manual_cause",
        ),
        (
            "derived_annotation_score",
            "net_error",
            CAUSE_SOURCES_CONFLICT,
            CAUSE_SOURCES_CONFLICT,
        ),
        ("derived_annotation_score", "out_long", None, None),
    ],
    ids=["manual_kept", "derived_conflict", "derived_agrees"],
)
def test_gt_cause_never_overrides_manual_review(
    source: str, cause: str, reason: str | None, diagnostic: str | None
) -> None:
    fixture, rows = _scenario(FIXTURE_GT_POLICY)
    rows["long"].update(terminal_cause=cause, terminal_cause_source=source)
    data, _ = fixture.aggregate()
    view = next(
        view
        for point in data.points
        for view in point.local
        if view.row is rows["long"]
    )
    expected_cause = None if reason else cause
    expected_source = (
        None if reason else "outcome_gt" if source != "manual_confirmed" else source
    )
    assert (view.cause, view.cause_source, view.cause_unknown_reason) == (
        expected_cause,
        expected_source,
        reason,
    )
    assert [row["reason"] for row in view.diagnostics] == (
        [diagnostic] if diagnostic else []
    )


def test_policy_runs_name_points_the_gt_does_not_label() -> None:
    fixture, rows = _scenario(FIXTURE_GT_POLICY)
    unlabelled = fixture.point(fixture.clip(), server="A", winner="A")
    shot = fixture.event(unlabelled, 25, "groundstroke_forehand", 1)
    fixture.attribute_to(shot, "B")
    _, cells = fixture.aggregate()
    record = _cell(cells, "point.terminal_cause_count", "B", terminal_cause="out_long")
    cell = next(cell for cell in cells if cell.record is record)
    assert cell.unknown_by_reason == {GT_LABEL_MISSING: 1}
