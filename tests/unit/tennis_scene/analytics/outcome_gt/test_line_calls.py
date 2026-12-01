"""Hand-counted geometry line-call evaluation against GT and returned-in references."""

from __future__ import annotations

from typing import Any

import pytest

from src.tennis_scene.analytics.outcome_gt.line_calls import (
    evaluate_line_calls,
    geometry_call,
    margin_band,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_SOURCE_KINDS,
    TERMINAL_GT_SHA256,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_outcome_gt import (
    BELOW_MIN_CONFIDENCE,
    DEFAULT_OUTCOME_GT_POLICY,
    OutcomeGtPolicy,
)
from tests.support.tennis_scene.analytics_statistics import MatchFixture

LOW = OutcomeGtPolicy(TERMINAL_GT_SHA256, GT_SOURCE_KINDS, "low")


def _observed(result: str, margin: float | None) -> dict[str, Any]:
    return {
        "bins_json": {"landing_lane": "center"},
        "landing_source_kind": "observed",
        "landing_result": result,
        "landing_missing_reason": None,
        "line_margin_m": margin,
    }


def _s3_attempt(
    fixture: MatchFixture, point: Row, serve: Row, *, returned: bool
) -> None:
    """S3's attempt: in when the receiver returned the serve, else unresolved."""
    fixture.attempt(point, serve, 1, "in" if returned else "unknown").update(
        source_kind="derived_v4_score",
        evidence_json={
            "number_reason": "initial_or_transition_unconfirmed",
            "result_reason": "certain_in_point_return" if returned else None,
        },
    )


class _Geometry:
    """A contact stand-in: both helpers read only ``contact.geometry``."""

    def __init__(self, geometry: Row | None) -> None:
        self.geometry = geometry


@pytest.mark.parametrize(
    ("geometry", "call"),
    [
        (None, "geometry_missing"),
        (
            {"landing_source_kind": None, "landing_missing_reason": "tracking_gap"},
            "missing:tracking_gap",
        ),
        (
            {"landing_source_kind": "estimated", "landing_result": "in"},
            "estimated_landing",
        ),
        ({"landing_source_kind": "observed", "landing_result": "out_wide"}, "out_wide"),
    ],
    ids=["no_geometry", "no_landing", "estimated", "observed"],
)
def test_geometry_call_names_why_no_call_exists(
    geometry: Row | None, call: str
) -> None:
    assert geometry_call(_Geometry(geometry)) == call  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("margin", "band"),
    [
        (None, None),
        (0.0499, "<0.05m"),
        (0.05, "0.05-0.15m"),
        (-0.2, "0.15-0.30m"),
        (0.3, "0.30-0.50m"),
        (0.5, ">=0.50m"),
    ],
)
def test_margin_bands_use_the_absolute_margin_and_closed_lower_edges(
    margin: float | None, band: str | None
) -> None:
    contact = _Geometry({"line_margin_m": margin})
    assert margin_band(contact) == band  # type: ignore[arg-type]


def _evaluation_fixture() -> tuple[MatchFixture, dict[str, Row]]:
    """Four points with observed landings, each with one GT label.

    * ``long``: B's return lands long and the GT says out_long (high).
    * ``wide``: geometry calls B's return in, the GT says out_wide (low).
    * ``rally``: B's return bounces and A nets the next shot (high). The serve
      call is uncertain.
    * ``ace``: B's serve is unreturned (high, human corrected).
    """
    fixture = MatchFixture()
    fixture.gt_release()
    rows: dict[str, Row] = {}
    for name, winner, serve_call, return_call, confidence, cause in (
        ("long", "A", ("in", 0.8), ("out_long", 0.3), "high", "out_long"),
        ("wide", "A", ("in", 0.7), ("in", 0.6), "low", "out_wide"),
        ("rally", "B", ("uncertain", 0.1), ("in", 1.0), "high", "net_error"),
    ):
        point = fixture.point(fixture.clip(), server="A", winner=winner)
        serve = fixture.event(point, 8, "serve_overhead", -1)
        fixture.attribute_to(serve, "A")
        fixture.geometry(serve, **_observed(*serve_call))
        _s3_attempt(fixture, point, serve, returned=True)
        fixture.event(point, 15, None, 1, kind="bounce")
        returned = fixture.event(point, 25, "groundstroke_forehand", 1)
        fixture.attribute_to(returned, "B")
        fixture.geometry(returned, **_observed(*return_call))
        deciding = returned
        if name == "rally":
            fixture.event(point, 35, None, -1, kind="bounce")
            deciding = fixture.event(point, 45, "groundstroke_forehand", -1)
            fixture.attribute_to(deciding, "A")
        label = fixture.gt_label(point, cause, deciding, confidence=confidence)
        fixture.gt_attempt(label, serve, 1, "in")
        rows.update({name: point, f"{name}_serve": serve, f"{name}_return": returned})
    point = fixture.point(fixture.clip(), server="B", winner="B")
    serve = fixture.event(point, 8, "serve_overhead", 1)
    fixture.attribute_to(serve, "B")
    fixture.geometry(serve, **_observed("in", 0.1))
    _s3_attempt(fixture, point, serve, returned=False)
    label = fixture.gt_label(
        point, "unreturned", serve, source="human_corrected", detail="serve_ace"
    )
    fixture.gt_attempt(label, serve, 1, "in")
    rows.update(ace=point, ace_serve=serve)
    return fixture, rows


def test_each_reference_source_reports_its_own_confusion_and_bands() -> None:
    fixture, _ = _evaluation_fixture()
    report = evaluate_line_calls(fixture.tables, DEFAULT_OUTCOME_GT_POLICY)
    sources = report["sources"]
    assert sources["gt_terminal_out"]["confusion"] == {"out_long": {"out_long": 1}}
    assert sources["gt_terminal_out"]["margin_bands"] == {
        "0.30-0.50m": {"calls": 1, "error_rate": 0.0}
    }
    assert sources["gt_terminal_out"]["out_f1"] == 1.0
    assert sources["gt_terminal_in"]["confusion"] == {"in": {"in": 1}}
    assert sources["gt_terminal_in"]["by_detail"] == {"serve_ace": {"in": 1}}
    # The low wide label is held, so only three GT serves remain.
    serve = sources["gt_serve"]
    assert serve["confusion"] == {"in": {"in": 2, "uncertain": 1}}
    assert (serve["references"], serve["decisive_calls"]) == (3, 2)
    assert serve["coverage"] == pytest.approx(2 / 3)
    assert report["gt_labels_skipped_by_reason"] == {BELOW_MIN_CONFIDENCE: 1}
    # Returned-in references come from contacts alone, so the held point counts.
    returned = sources["returned_in"]
    assert returned["confusion"] == {"in": {"in": 3, "uncertain": 1}}
    assert (returned["out_precision"], returned["out_recall"], returned["out_f1"]) == (
        None,
        None,
        None,
    )
    assert report["returned_in_by_role"]["serve"]["references"] == 3
    assert report["returned_in_by_role"]["return"]["references"] == 1
    pooled = report["pooled_out_calls"]
    assert {key: pooled["gt_terminal"][key] for key in ("tp", "fp", "fn", "tn")} == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
        "tn": 1,
    }
    assert pooled["gt_terminal"]["out_f1"] == 1.0
    assert pooled["gt_serve"]["out_precision"] is None
    assert pooled["gt_serve"]["in_reference_without_call"] == 1


def test_low_policy_adds_the_miss_and_its_margin_band_error() -> None:
    fixture, _ = _evaluation_fixture()
    report = evaluate_line_calls(fixture.tables, LOW)
    out = report["sources"]["gt_terminal_out"]
    assert out["confusion"] == {"out_long": {"out_long": 1}, "out_wide": {"in": 1}}
    assert out["margin_bands"][">=0.50m"] == {
        "calls": 1,
        "errors": 1,
        "error_rate": 1.0,
    }
    pooled = report["pooled_out_calls"]["gt_terminal"]
    assert (pooled["tp"], pooled["fn"], pooled["out_recall"]) == (1, 1, 0.5)
    assert pooled["out_f1"] == pytest.approx(2 / 3)
    assert (out["out_precision"], out["out_recall"], out["out_f1"]) == (
        1.0,
        0.5,
        pytest.approx(2 / 3),
    )
    assert report["gt_labels_skipped_by_reason"] == {}


def test_out_f1_is_zero_when_an_out_reference_is_called_in() -> None:
    fixture, rows = _evaluation_fixture()
    landing = next(
        geometry
        for geometry in fixture.tables["shot_geometry_features"]
        if geometry["ball_event_id"] == rows["long_return"]["id"]
    )
    landing["landing_result"] = "in"
    report = evaluate_line_calls(fixture.tables, DEFAULT_OUTCOME_GT_POLICY)
    for out in (
        report["sources"]["gt_terminal_out"],
        report["pooled_out_calls"]["gt_terminal"],
    ):
        assert (out["out_precision"], out["out_recall"], out["out_f1"]) == (
            None,
            0.0,
            0.0,
        )


def test_returned_in_reference_membership_depends_on_v4_order() -> None:
    fixture = MatchFixture()
    fixture.gt_release()
    contacts = {}
    for order in ("after_bounce", "before_bounce", "order_unknown"):
        point = fixture.point(fixture.clip())
        shot = fixture.event(point, 10, "groundstroke_forehand", -1)
        fixture.attribute_to(shot, "A")
        if order != "before_bounce":
            fixture.event(
                point,
                19,
                None,
                1,
                kind="bounce",
                frame_uncertainty=2 if order == "order_unknown" else 0,
            )
        reply = fixture.event(point, 20, "volley_forehand", 1)
        fixture.attribute_to(reply, "B")
        fixture.geometry(shot, **_observed("in", 0.7))
        contacts[order] = shot["id"]

    def run() -> Row:
        return evaluate_line_calls(fixture.tables, DEFAULT_OUTCOME_GT_POLICY)

    first = run()
    expected = {"after_bounce": 1, "before_bounce": 1, "order_unknown": 1}
    assert first["returned_contact_order"] == expected
    assert first["sources"]["returned_in"]["confusion"] == {"in": {"in": 1}}

    s4 = fixture.tables["shot_geometry_features"]
    s4[1]["landing_result"] = "out_long"
    assert run()["sources"]["returned_in"] == first["sources"]["returned_in"]

    # Withhold S4's output for the known bounce. Coverage, not membership, changes.
    fixture.tables["shot_geometry_features"] = [
        row for row in s4 if row["ball_event_id"] != contacts["after_bounce"]
    ]
    second = run()
    assert second["returned_contact_order"] == expected
    returned = second["sources"]["returned_in"]
    assert (returned["references"], returned["coverage"]) == (1, 0.0)
    assert returned["confusion"] == {"in": {"geometry_missing": 1}}


def test_selection_bias_separates_returned_landings_from_other_observed_ones() -> None:
    fixture, _ = _evaluation_fixture()
    bias = evaluate_line_calls(fixture.tables, DEFAULT_OUTCOME_GT_POLICY)[
        "selection_bias"
    ]
    assert (bias["returned_in"]["landings"], bias["returned_in"]["out_call_rate"]) == (
        1,
        0.0,
    )
    other = bias["other_observed"]
    assert (other["landings"], other["calls"], other["out_call_rate"]) == (
        2,
        {"in": 1, "out_long": 1},
        0.5,
    )
    assert other["margin_bands"] == {"0.30-0.50m": 1, ">=0.50m": 1}
