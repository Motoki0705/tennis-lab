from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from src.tennis_scene.analytics.db.statistics import saved_fact_policy
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.facts.policy import FactPolicy, derive_policy
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_web.backend.app import create_app
from src.tennis_web.backend.snapshots import (
    SavedGeneration,
    _estimated_input_count,
    metric_cells,
    metric_value,
    practical_metric_value,
)
from src.utils.paths import PROJECT_ROOT

pytestmark = pytest.mark.unit


def test_statistics_generation_loads_the_exact_saved_fact_policy() -> None:
    policy_bytes = derive_policy(json_export_bytes({
        "scope": {"match_context_id": 1}, "inputs": {"ingest": {"input_mode": "gt"}},
        "scored_splits": ["train"], "held_prediction_groups": [],
    }))
    policy = FactPolicy.load(policy_bytes)
    assert saved_fact_policy(policy.sha256, [policy_bytes.decode()]) == policy
    assert saved_fact_policy(None, []) is None
    with pytest.raises(ValueError, match="SHA-256 differs"):
        saved_fact_policy(policy.sha256, [(policy_bytes + b"\n").decode()])
    with pytest.raises(ValueError, match="one pinned"):
        saved_fact_policy(policy.sha256, [])


def _snapshot(**overrides: object) -> Row:
    return {
        "status": "partial",
        "estimate_kind": "exact",
        "denominator": 2,
        "unknown_count": 1,
        "value": 0.5,
        "lower_bound": None,
        "upper_bound": None,
        "numerator": 1,
        "excluded_by_reason": {},
        **overrides,
    }


@pytest.mark.parametrize(
    ("coverage", "estimate", "unknown", "kind"),
    [
        ("complete", "exact", 0, "confirmed"),
        ("complete", "reference", 0, "reference"),
        ("partial", "exact", 1, "reference"),
        ("partial", "reference", 1, "reference"),
    ],
)
def test_metric_value_uses_saved_point_estimate(
    coverage: str,
    estimate: str,
    unknown: int,
    kind: str,
) -> None:
    data = metric_value(
        _snapshot(status=coverage, estimate_kind=estimate, unknown_count=unknown), {}
    ).model_dump()
    expected = {"kind": kind, "value": 0.5, "numerator": 1, "denominator": 2}
    if kind == "reference":
        expected["unresolved"] = unknown
    assert data == expected


@pytest.mark.parametrize(
    ("coverage", "denominator", "unknown", "low", "high"),
    [
        ("unavailable", 0, 2, 0.0, 1.0),
        ("complete", 3, 0, 0.2, 0.6),
        ("partial", 2, 1, 0.25, 0.75),
    ],
)
def test_metric_bounds_remain_visible_without_a_point_estimate(
    coverage: str,
    denominator: int,
    unknown: int,
    low: float,
    high: float,
) -> None:
    snapshot = _snapshot(
        status=coverage,
        estimate_kind="bounds",
        value=None,
        lower_bound=low,
        upper_bound=high,
        denominator=denominator,
        unknown_count=unknown,
    )
    assert metric_value(snapshot, {}).model_dump() == {
        "kind": "interval",
        "low": low,
        "high": high,
        "reference": None,
        "denominator": denominator,
        "unresolved": unknown,
    }


def test_metric_unavailable_reports_the_stored_reason() -> None:
    snapshot = _snapshot(
        status="unavailable",
        estimate_kind="unavailable",
        value=None,
        numerator=0,
        denominator=0,
    )
    assert metric_value(snapshot, {"server_unknown": 1}).model_dump() == {
        "kind": "unavailable",
        "reason": "server_unknown",
    }


def test_legacy_interval_requires_regeneration_for_a_display_estimate() -> None:
    strict = metric_value(
        _snapshot(estimate_kind="bounds", value=None, lower_bound=0.2, upper_bound=0.6), {}
    )
    assert strict.kind == "interval"
    assert practical_metric_value(strict, None).model_dump() == {
        "kind": "unavailable",
        "reason": "practical_estimate_requires_regeneration",
    }


def test_metric_unresolved_includes_outcome_dependent_holds() -> None:
    holds = {"outcome_dependent_confirmation": 69, "other_shot_role": 4}
    bounded = metric_value(
        _snapshot(
            status="unavailable",
            estimate_kind="bounds",
            denominator=0,
            numerator=0,
            value=None,
            lower_bound=0.0,
            upper_bound=1.0,
            unknown_count=2,
            excluded_by_reason=holds,
        ),
        {},
    ).model_dump()
    assert bounded == {
        "kind": "interval",
        "low": 0.0,
        "high": 1.0,
        "reference": None,
        "denominator": 0,
        "unresolved": 71,
    }
    count = metric_value(
        _snapshot(
            status="complete",
            estimate_kind="exact",
            unknown_count=0,
            excluded_by_reason=holds,
        ),
        {},
    ).model_dump()
    assert count == {
        "kind": "reference",
        "value": 0.5,
        "numerator": 1,
        "denominator": 2,
        "unresolved": 69,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "future_coverage"},
        {"estimate_kind": "future_estimate"},
        {
            "status": "partial",
            "estimate_kind": "bounds",
            "value": None,
            "lower_bound": 0.0,
        },
        {"status": "unavailable", "estimate_kind": "exact"},
    ],
)
def test_metric_value_rejects_unmapped_states(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Unsupported metric"):
        metric_value(_snapshot(**overrides), {})


def test_snapshot_provenance_cannot_create_duplicate_web_cells() -> None:
    row = _snapshot(
        id=1,
        metric_id="point.win_rate",
        definition_version=METRIC_DEFINITIONS["point.win_rate"].definition_version,
        subject_type="team",
        subject_id="A",
        filters={},
        bin_version=None,
        numerator=0,
        denominator=0,
        resolved_count=0,
        unknown_count=0,
        candidate_count=0,
        value=None,
        status="unavailable",
        estimate_kind="unavailable",
        source_ids={},
    )
    duplicate = {**row, "id": 2, "filters": {"confirmation_evidence": {"by_route": {}}}}
    generation = SavedGeneration(
        "a" * 64,
        datetime(2026, 12, 5, tzinfo=UTC),
        InputPolicy.for_mode("gt"),
        None,
        [row, duplicate],
    )
    with pytest.raises(ValueError, match="Duplicate Web metric cell"):
        metric_cells(generation)


@pytest.mark.parametrize(
    ("numerator", "denominator", "bounds"),
    [(1, 2, (0.2, 0.8)), (0, 0, (0.0, 1.0)), (1, 2, None)],
)
def test_saved_point_rate_interval_is_optional_web_evidence(
    numerator: int, denominator: int, bounds: tuple[float, float] | None,
) -> None:
    basis = METRIC_DEFINITIONS["point.win_rate"]
    practical: Row = {
        "version": "practical.v1",
        "value": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        "candidate_count": denominator + 3,
        "unknown_count": 3,
        "estimated_count": 0,
        "by_source": {},
        "measurement_sum": None,
        **(
            {"lower_bound": bounds[0], "upper_bound": bounds[1], "unresolved_point_count": 3}
            if bounds is not None else {}
        ),
    }
    snapshot = _snapshot(
        id=1,
        metric_id=basis.metric_id,
        definition_version=basis.definition_version,
        subject_type="team",
        subject_id="A",
        filters={"confirmation_evidence": {"practical_estimate": practical}},
        bin_version=None,
        numerator=0,
        denominator=0,
        resolved_count=0,
        candidate_count=3,
        unknown_count=3,
        value=None,
        status="unavailable",
        estimate_kind="unavailable",
        source_ids={},
    )
    generation = SavedGeneration(
        "a" * 64, datetime(2026, 12, 5, tzinfo=UTC), InputPolicy.for_mode("gt"),
        None, [snapshot],
    )
    [cell] = metric_cells(generation)
    assert cell.evidence is not None and cell.evidence.practical is not None
    evidence = cell.evidence.practical.model_dump(by_alias=True)
    assert evidence["value"] == practical["value"]
    assert evidence["unknownCount"] == 3
    keys = ("lowerBound", "upperBound", "unresolvedPointCount")
    if bounds is None:
        assert all(key not in evidence for key in keys)
    else:
        assert tuple(evidence[key] for key in keys) == (*bounds, 3)
        practical["upper_bound"] = 0.9
        with pytest.raises(ValueError, match="disagrees with its point counts"):
            metric_cells(generation)


@pytest.mark.parametrize(
    ("best", "confirmation"),
    [
        (True, {}),
        (True, {"estimation_mode": "best_estimate", "estimated_input_count": 1, "estimated_inputs": []}),
        (False, {"estimation_mode": "strict", "estimated_input_count": 1, "estimated_inputs": [{}]}),
    ],
)
def test_inconsistent_estimated_input_provenance_is_rejected(best: bool, confirmation: Row) -> None:
    with pytest.raises(ValueError, match="estimated inputs"):
        _estimated_input_count(confirmation, InputPolicy.for_mode("gt", best_estimate=best))


def test_openapi_matches_live_routes() -> None:
    artifact = PROJECT_ROOT / "src/tennis_web/backend/openapi.json"
    schema = create_app().openapi()
    assert json.loads(artifact.read_text(encoding="utf-8")) == schema
    assert schema["info"]["version"] == "tennis-web.v0"
    assert {path: sorted(methods) for path, methods in schema["paths"].items()} == {
        "/healthz": ["get"],
        "/v0/sessions": ["post"],
        "/v0/session": ["delete"],
        "/v0/account": ["get"],
        "/v0/account/requests": ["post"],
        "/v0/matches": ["get"],
        "/v0/matches/{id}": ["get"],
        "/v0/matches/{id}/summary": ["get"],
        "/v0/matches/{id}/shots": ["get"],
        "/v0/matches/{id}/serves": ["get"],
        "/v0/matches/{id}/positions": ["get"],
        "/v0/matches/{id}/points/{point_id}": ["get"],
        "/v0/matches/{id}/points/{point_id}/media": ["get"],
        "/media/v0/matches/{id}/points/{point_id}/video": ["get", "head"],
    }
    assert "generation" in schema["components"]["schemas"]["PositionPage"]["required"]
    for path, methods in schema["paths"].items():
        if path.startswith("/v0/"):
            assert all(
                method["security"] == [{"HTTPBearer": []}]
                for method in methods.values()
            )
        if path.startswith("/v0/matches/"):
            assert "409" in methods["get"]["responses"]
