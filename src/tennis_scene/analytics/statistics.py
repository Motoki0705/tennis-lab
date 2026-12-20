"""Build every dictionary metric from canonical points and physical contacts."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from itertools import chain
from math import fsum, isfinite
from typing import Any, get_args

from src.tennis_scene.analytics.facts.contracts import Decision, FactKind, FactLedger
from src.tennis_scene.analytics.facts.metric_evidence import (
    PRACTICAL_VERSION,
    PracticalEstimate,
    PracticalSource,
    practical_value,
)
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.statistics_reading import (
    StatisticsReading,
    practical_sources,
)
from src.tennis_scene.analytics.geometry import (
    BIN_VERSION,
    DEPTH_BINS,
    LANES,
    contact_zone_version,
    geometry_bin_version,
)
from src.tennis_scene.analytics.input_policy import InputPolicy, match_scoring_rules
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    MATCH_SEQUENCE_SOURCE,
    METRIC_DEFINITIONS,
    POINT_RULE_SOURCE,
    REVIEWED_SEQUENCE,
    SCORE_METRICS,
    EstimateKind,
    MetricDefinition,
    MetricRecord,
    ScoreRateOutcome,
    SourceId,
    SubjectType,
    metric_status,
    rate_bounds,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    AUTO_SCORE_VERSION,
    SCORE_EVIDENCE,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    POSITION_TABLE,
    ZONE_VERSION,
    PositionOutcome,
    PositionPhase,
    PositionZone,
)
from src.tennis_scene.analytics.serve_analysis import Serve, observe_serves
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_ANALYSIS_VERSION,
    SERVE_COURSE_SHARE,
    SERVE_MEAN_SPEED,
    SERVE_METRIC_AXES,
    SERVE_TYPE_SHARE,
    serve_metric_bins,
)
from src.tennis_scene.analytics.shot_analysis import (
    ANALYSIS_STROKES,
    SHOT_ANALYSIS_METRICS,
    SHOT_MEASUREMENT_UNITS,
    SHOT_MISS_RESULTS,
    shot_conditions,
)
from src.tennis_scene.analytics.shot_outcomes import (
    GEOMETRY_OUTCOME_CONFLICT,
    practical_contact_sources,
    practical_landing,
    practical_shot_outcome,
    practical_zone,
    shot_analysis_outcome,
)
from src.tennis_scene.analytics.statistics_attribution import (
    Row,
    Tables,
    group_rows,
    only_known,
)
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    GEOMETRY_LANDING_MISSING,
    GT_SERVE_ROUTE_REASONS,
    NUMBER_DEPENDS_ON_RESULT,
    OUTCOME_DEPENDENT_CONFIRMATION,
    OUTCOME_DEPENDENT_EXCLUSIONS,
    PREDICTED_CONTACT_POLICIES,
    SCORE_CANDIDATE_OUTCOMES,
    SEQUENCE_SERVICE_RATE_ROUTES,
    ConfirmationPolicy,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    estimate_records,
)
from src.tennis_scene.analytics.statistics_inputs import (
    CanonicalPoint,
    Contact,
    StatisticsInput,
    estimated_position,
    practical_input,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_line_calls import (
    GEOMETRY_FIRST_SERVE_CONFLICT,
    OVERLAPPING_LINE_CONFLICT,
    GeometryLineCall,
)
from src.tennis_scene.analytics.statistics_outcome_gt import (
    GtRef,
    attempt_gt_ref,
)
from src.tennis_scene.analytics.statistics_outcomes import (
    OUT_CAUSES,
    SHOT_ERRORS,
    SHOT_FAILURES,
)
from src.tennis_scene.analytics.statistics_score_candidates import (
    RateUnit,
    score_candidate_population,
)
from src.tennis_scene.analytics.statistics_scoring import (
    GAME_SERVER_PLAYER_UNRESOLVED,
    SERVER_PLAYER_UNKNOWN,
    Game,
    ScoreOpportunity,
    opening_server,
    score_populations,
    single_server_player,
)
from src.tennis_scene.analytics.statistics_sequence import (
    SequenceRatePopulation,
    pair_point,
)
from src.tennis_scene.analytics.statistics_serves import (
    OUTCOME_GT_NUMBERING,
    SECOND_SERVE_AFTER_FAULT,
    gt_released_context_hold,
    legal_serve_gt_ref,
    serve_number_evidence,
    serve_outcome_route,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)
from src.utils.tennis_scoring import Side, other_side, require_side

SHOT_SUBTYPES = tuple(
    EVENT_SUBTYPES_V4[index] for index in EVENT_SUBTYPES_BY_KIND_V4[0]
)
SHOT_ROLES = ("serve", "return", "rally")
CAUSES = (*SHOT_ERRORS, "double_fault", "unreturned", "other")
_GT_ROUTES = frozenset({
    ConfirmationRoute.GT_TERMINAL, ConfirmationRoute.REVIEWED_OUT_SUBTYPE, *GT_SERVE_ROUTE_REASONS,
})
_LANDING_CALL_METRICS = (
    "conditional.landing_out_rate",
    "conditional.landing_geometry_out_rate",
)
_ROLE_OPTIONAL_METRICS = {
    "conditional.point_win_rate",
    "conditional.landing_point_win_rate",
    *_LANDING_CALL_METRICS,
}
_NUMBERED_POINT_METRICS = {
    "serve.first_in_rate",
    "serve.first_point_win_rate",
    "serve.second_point_win_rate",
}
_PLAYER_LOSS_METRICS = {
    "point.terminal_cause_count", "point.forced_error_count", "point.unforced_error_count",
}


@dataclass(frozen=True)
class Sample:
    id: int | None
    numerator_ids: tuple[int, ...] | None = None
    reason: str | None = None
    excluded: bool = False
    shots: tuple[int, ...] = ()
    points: tuple[int, ...] = ()
    attempts: tuple[int, ...] = ()
    pairs: tuple[int, ...] = ()
    number_basis: str | None = None
    route: ConfirmationRoute | None = None
    outcome_gt: tuple[GtRef, ...] = ()
    candidate_outcomes: tuple[ScoreRateOutcome, ...] = ()
    geometry_line_call: GeometryLineCall | None = None
    legal_serve_gt_label_ids: tuple[int, ...] = ()
    sequence_points: tuple[int, ...] = ()
    geometry_ids: tuple[int, ...] = ()
    measurement: float | None = None
    estimated_measurement: bool = False
    practical_sources: tuple[PracticalSource, ...] = ()
    estimates: tuple[EstimatedInput, ...] = ()

    def with_estimates(self, *inputs: EstimatedInput) -> Sample:
        return replace(self, estimates=(*self.estimates, *inputs)) if inputs else self


_REVIEWED_WINNER_METRICS = SCORE_METRICS | {
    POSITION_METRIC,
    "point.win_rate", "serve.point_win_rate", "return.point_win_rate",
    "serve.first_point_win_rate", "serve.second_point_win_rate",
    "conditional.point_win_rate", "conditional.landing_point_win_rate",
    "point.terminal_cause_count", "point.forced_error_count", "point.unforced_error_count",
}
_PRACTICAL_WINNER_METRICS = _REVIEWED_WINNER_METRICS - {POSITION_METRIC}
_SCORE_SUPPORT_KINDS = frozenset((
    FactKind.SCORE_BEFORE, FactKind.SCORE_AFTER, FactKind.POINT_WINNER,
    FactKind.POINT_SERVER_TEAM, FactKind.POINT_SERVER_PAIR, FactKind.POINT_SERVER_PLAYER,
))


def _with_outcome_gt(
    sample: Sample, refs: Iterable[GtRef | None], *, used: bool | None = None
) -> Sample:
    """Record the GT labels of a sample whose result came through a GT route.

    ``used`` marks a fixed-route sample whose underlying fact came from the GT.
    """
    if not (sample.route in _GT_ROUTES if used is None else used):
        return sample
    found = tuple(
        sorted({ref for ref in refs if ref is not None}, key=lambda ref: ref.label_id)
    )
    if not found:
        raise ValueError(f"GT route {sample.route} has no GT label reference")
    return replace(sample, outcome_gt=found)


def _outcome_gt_sources(samples: Iterable[Sample]) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    drafts = set()
    for sample in samples:
        for kind in sorted({ref.source_kind for ref in sample.outcome_gt}):
            counts[kind]["candidates"] += 1
            if sample.numerator_ids is not None:
                counts[kind]["adopted"] += 1
                if kind == "ai_draft" and sample.id is not None:
                    drafts.add(sample.id)
    return {
        "outcome_gt_sources": {
            kind: {"candidates": count["candidates"], "adopted": count["adopted"]}
            for kind, count in sorted(counts.items())
        },
        "draft_unit_ids": sorted(drafts),
    }


def _with_legal_serve_gt(sample: Sample, refs: Iterable[GtRef], starts: Iterable[GtRef | None]) -> Sample:
    known = set(refs)
    added = {ref for ref in starts if ref is not None and ref not in known}
    traced = _with_outcome_gt(sample, known | added, used=bool(known or added))
    return replace(traced, legal_serve_gt_label_ids=tuple(sorted(ref.label_id for ref in added)))


def _result(event_id: int, value: bool, **evidence: Any) -> Sample:
    return Sample(event_id, (event_id,) if value else (), **evidence)


def _unknown(event_id: int | None, reason: str) -> Sample:
    return Sample(event_id, reason=reason)


def _excluded(event_id: int | None, reason: str) -> Sample:
    return Sample(event_id, reason=reason, excluded=True)


def _geometry_unresolved(event_id: int, reason: str) -> Sample:
    if reason == GEOMETRY_LANDING_MISSING:
        return Sample(event_id, reason=reason, excluded=True, route=ConfirmationRoute.GEOMETRY_LANDING_MISSING)
    return _unknown(event_id, reason)


def _candidate_sample(
    unit: RateUnit, *, game: bool, route: ConfirmationRoute | None = None,
) -> Sample:
    if unit.hold_reason is not None:
        return _unknown(unit.point_id, unit.hold_reason).with_estimates(*unit.estimates)
    assert unit.point_id is not None
    if unit.outcomes == {"outside"}:
        return _excluded(
            unit.point_id,
            "outside_service_population" if route is not None
            else "outside_played_games" if game else "not_a_played_opportunity",
        ).with_estimates(*unit.estimates)
    route = route or (
        ConfirmationRoute.AUTO_GAME_LEDGER if game else ConfirmationRoute.AUTO_SCORE_OPPORTUNITY
    )
    return Sample(
        unit.point_id, route=route, points=unit.point_ids,
        estimates=unit.estimates,
        candidate_outcomes=tuple(sorted(unit.outcomes)),
    )


def _number_basis(bases: Iterable[str]) -> str:
    values = set(bases)
    if not values:
        return "numbering_basis_unavailable"
    return next(iter(values)) if len(values) == 1 else "multiple_numbering_bases"


def _population_counts(
    population: tuple[Sample, ...], basis: Callable[[Sample], str | None]
) -> dict[str, Any]:
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in population:
        if (key := basis(sample)) is not None:
            groups[key].append(sample)
    return {
        key: {
            "candidates": len(samples),
            "adopted": sum(sample.numerator_ids is not None for sample in samples),
            "excluded_by_reason": dict(
                Counter(
                    sample.reason
                    for sample in samples
                    if sample.excluded and sample.reason
                )
            ),
            "unknown_by_reason": dict(
                Counter(
                    sample.reason
                    for sample in samples
                    if not sample.excluded and sample.reason
                )
            ),
        }
        for key, samples in sorted(groups.items())
    }


def _apply_confirmation(sample: Sample, policy: ConfirmationPolicy) -> Sample:
    if sample.candidate_outcomes:
        if sample.route not in policy.outcome_dependent:
            raise ValueError("Score candidate rates require an outcome-dependent confirmation route")
        return replace(sample, excluded=True, reason=OUTCOME_DEPENDENT_CONFIRMATION)
    if sample.numerator_ids is None:
        return sample
    route = sample.route or policy.fixed_route
    if route in policy.independent:
        return replace(sample, route=route)
    if route in policy.outcome_dependent:
        return replace(
            sample,
            route=route,
            numerator_ids=None,
            excluded=True,
            reason=OUTCOME_DEPENDENT_CONFIRMATION,
        )
    raise ValueError(f"Missing confirmation route in {policy.population}: {route}")


def _sample_route(sample: Sample) -> str:
    if sample.route is not None:
        route: str = sample.route.value
        return route
    return "outside_population" if sample.excluded else "unconfirmed"


@dataclass(frozen=True)
class Subject:
    kind: SubjectType
    id: str


@dataclass(frozen=True)
class Cell:
    record: MetricRecord
    unknown_by_reason: dict[str, int]


def _practical_estimate(
    definition: MetricDefinition, samples: Iterable[Sample],
) -> PracticalEstimate:
    resolved = []
    candidates = unknown = estimated = 0
    point_rate = definition.unit == "point" and definition.value_kind == "rate"
    unknown_point_ids: set[int] = set()
    unknown_without_id = 0
    counts: Counter[PracticalSource] = Counter()
    for sample in samples:
        candidates += 1
        if sample.numerator_ids is None:
            if not sample.excluded or sample.reason in OUTCOME_DEPENDENT_EXCLUSIONS:
                unknown += 1
                if point_rate:
                    if sample.id is None:
                        unknown_without_id += 1
                    else:
                        unknown_point_ids.add(sample.id)
            continue
        resolved.append(sample)
        sources = set(sample.practical_sources)
        counts.update(sources)
        estimated += bool(sources)
    n = len({item for sample in resolved for item in sample.numerator_ids or ()})
    d = len(resolved)
    total = None
    if d and definition.value_kind == "mean":
        measurements = [sample.measurement for sample in resolved if sample.measurement is not None]
        if len(measurements) != d:
            raise ValueError(f"Missing measurement in practical {definition.metric_id} samples")
        total = fsum(measurements)
    low = high = None
    unresolved_point_count = None
    if point_rate:
        unresolved = len(unknown_point_ids.difference(sample.id for sample in resolved)) + unknown_without_id
        if d + unresolved:
            low, high = rate_bounds(n, d, unresolved)
            unresolved_point_count = unresolved
    return PracticalEstimate(
        PRACTICAL_VERSION, practical_value(definition.value_kind, n, d, total),
        n, d, candidates, unknown, estimated, dict(sorted(counts.items())), total,
        lower_bound=low, upper_bound=high, unresolved_point_count=unresolved_point_count,
    )


def _cell(
    definition: MetricDefinition,
    subject: Subject,
    samples: Iterable[Sample],
    filters: dict[str, Any],
    *,
    reference: bool = False,
    reference_below_high: bool = False,
    predicted_contact_coverage: dict[str, Any] | None = None,
    practical_samples: Iterable[Sample] | None = None,
    spatial_bin_version: str = BIN_VERSION,
    population_estimates: Iterable[EstimatedInput] = (),
) -> Cell:
    policy = (
        PREDICTED_CONTACT_POLICIES[definition.metric_id]
        if predicted_contact_coverage is not None
        else CONFIRMATION_POLICIES[definition.metric_id]
    )
    raw = tuple(samples)
    population = tuple(_apply_confirmation(sample, policy) for sample in raw)
    practical = _practical_estimate(
        definition, population if practical_samples is None else practical_samples
    )
    resolved = [sample for sample in population if sample.numerator_ids is not None]
    numerator = sorted(
        {item for sample in resolved for item in sample.numerator_ids or ()}
    )
    denominator = sorted(sample.id for sample in resolved if sample.id is not None)
    unknown = Counter(
        sample.reason for sample in population if sample.reason and not sample.excluded
    )
    excluded = Counter(
        sample.reason for sample in population if sample.reason and sample.excluded
    )
    keys = definition.evidence_keys
    source_ids: dict[str, list[SourceId]] = {
        keys["numerator"]: list(numerator),
        keys["denominator"]: list(denominator),
    }
    if sequence_ids := sorted({item for sample in population for item in sample.sequence_points}):
        source_ids["support_match_sequence_point_ids"] = list(sequence_ids)
    dependent = [
        sample
        for sample in population
        if sample.excluded
        and sample.reason in OUTCOME_DEPENDENT_EXCLUSIONS
    ]
    for purpose, rows in (
        ("numerator", [sample for sample in resolved if sample.numerator_ids]),
        ("denominator", resolved),
        ("excluded", dependent),
    ):
        for suffix, ids in (
            ("ball_event_ids", {item for sample in rows for item in sample.shots}),
            ("point_ids", {item for sample in rows for item in sample.points}),
            (
                "serve_attempt_ids",
                {item for sample in rows for item in sample.attempts},
            ),
            (
                "team_pair_assignment_ids",
                {item for sample in rows for item in sample.pairs},
            ),
            (
                "outcome_gt_label_ids",
                {ref.label_id for sample in rows for ref in sample.outcome_gt},
            ),
            (
                "shot_geometry_ids",
                {
                    row_id
                    for sample in rows
                    for row_id in (
                        *sample.geometry_ids,
                        *(sample.geometry_line_call.shot_geometry_ids if sample.geometry_line_call else ()),
                    )
                },
            ),
        ):
            if ids:
                source_ids[f"{purpose}_support_{suffix}"] = sorted(ids)

    routes = _population_counts(population, _sample_route)
    best_estimate = filters.get("input_policy", {}).get("best_estimate", False)
    estimates = estimate_records(chain(
        population_estimates, (item for sample in population for item in sample.estimates)
    ))
    if estimates and not best_estimate:
        raise ValueError("Estimated inputs require the best-estimate reading")
    confirmation: dict[str, Any] = {
        "population": policy.population,
        "unit": definition.unit,
        "by_route": routes,
        "estimation_mode": "best_estimate" if best_estimate else "strict",
        "estimated_input_count": len(estimates),
        "estimated_inputs": estimates,
    }
    if resolved and (
        definition.metric_id in SERVE_METRIC_AXES
        or (filters.get("mode") == REVIEWED_SEQUENCE and definition.metric_id in _REVIEWED_WINNER_METRICS)
    ):
        confirmation["winner_source"] = (
            MATCH_SEQUENCE_SOURCE if (best_estimate and filters.get("mode") == ANNOTATED_SEQUENCE) or any(
                item.reason == "human_score_not_confirmed" for sample in resolved for item in sample.estimates
            ) else "projects_json"
        )
    if labels := {ref for sample in population for ref in sample.outcome_gt}:
        confirmation["outcome_gt_labels"] = [
            asdict(ref) for ref in sorted(labels, key=lambda ref: ref.label_id)
        ]
    if starts := {label_id for sample in resolved for label_id in sample.legal_serve_gt_label_ids}:
        confirmation["legal_serve_gt_label_ids"] = sorted(starts)
    geometry_samples = [sample for sample in population if sample.geometry_line_call is not None]
    if geometry_samples:
        confirmation["geometry_line_calls"] = {
            str(sample.id): {
                "result": call.result,
                "estimate_kind": "reference",
                "shot_geometry_ids": list(call.shot_geometry_ids),
            }
            for sample in geometry_samples if (call := sample.geometry_line_call) is not None
        }
        excluded_geometry = {
            row_id for sample in geometry_samples
            if sample.excluded and (call := sample.geometry_line_call) is not None
            for row_id in call.shot_geometry_ids
        }
        if excluded_geometry:
            source_ids["excluded_support_shot_geometry_ids"] = sorted(excluded_geometry)
        # A geometric fault can put a point outside the first-in win population.
        excluded_labels = {ref.label_id for sample in geometry_samples if sample.excluded for ref in sample.outcome_gt}
        if excluded_labels:
            excluded_labels.update(int(row_id) for row_id in source_ids.get("excluded_support_outcome_gt_label_ids", ()))
            source_ids["excluded_support_outcome_gt_label_ids"] = sorted(excluded_labels)
    if predicted_contact_coverage is not None:
        confirmation.update(
            unit="clip_local_predicted_contact",
            stream_coverage=predicted_contact_coverage,
        )
    for route in (*policy.independent, *policy.outcome_dependent):
        if route.value in routes:
            routes[route.value]["outcome_dependent"] = route in policy.outcome_dependent
    for key, group in routes.items():
        members = [
            sample
            for sample in population
            if _sample_route(sample) == key and sample.outcome_gt
        ]
        if members:
            group.update(_outcome_gt_sources(members))
    if dependent:
        excluded_units = {
            sample.id: {
                "route": _sample_route(sample),
                "reason": sample.reason,
                **(
                    {SCORE_CANDIDATE_OUTCOMES: list(sample.candidate_outcomes)}
                    if sample.candidate_outcomes else {}
                ),
                **(
                    {"numbering_basis": sample.number_basis}
                    if sample.number_basis
                    else {}
                ),
                **(
                    {
                        "outcome_gt_label_source_kinds": sorted(
                            {ref.source_kind for ref in sample.outcome_gt}
                        )
                    }
                    if sample.outcome_gt
                    else {}
                ),
            }
            for sample in dependent
            if sample.id is not None
        }
        confirmation["excluded_units"] = {
            str(key): excluded_units[key] for key in sorted(excluded_units)
        }
        source_ids[f"excluded_{keys['denominator'].removeprefix('denominator_')}"] = (
            sorted(excluded_units)
        )
        if not resolved:
            confirmation["availability_reason"] = OUTCOME_DEPENDENT_CONFIRMATION
    if definition.metric_id in _NUMBERED_POINT_METRICS or (
        definition.metric_id == "conditional.shot_error_rate"
        and filters.get("shot_role") == "serve"
    ):
        confirmation["by_numbering_basis"] = _population_counts(
            population, lambda sample: sample.number_basis
        )
        numbered_attempts = {
            key
            for sample in population
            if sample.number_basis and sample.numerator_ids is None
            for key in sample.attempts
        }
        if numbered_attempts:
            source_ids["support_serve_attempt_ids"] = sorted(numbered_attempts)

    n, d = len(numerator), len(denominator)
    unknown_count = sum(unknown.values())
    value = low = high = None
    kind: EstimateKind = "unavailable"
    if dependent and definition.value_kind == "rate":
        low, high = rate_bounds(n, d, len(dependent))
        kind = "bounds"
    elif d:
        if definition.value_kind == "mean":
            measurements = [
                sample.measurement for sample in resolved if sample.measurement is not None
            ]
            if len(measurements) != d:
                raise ValueError(f"Missing measurement in resolved {definition.metric_id} samples")
            total = fsum(measurements)
            confirmation["measurement_sum"] = total
            value = total / d
            reference = reference or any(sample.estimated_measurement for sample in resolved)
        else:
            value = n / d if definition.value_kind == "rate" else float(n)
        reference = reference or (
            reference_below_high
            and any(ref.confidence != "high" for sample in resolved for ref in sample.outcome_gt)
        )
        kind = "reference" if reference or geometry_samples or estimates else "exact"
    bin_version = None
    if definition.metric_id == POSITION_METRIC:
        bin_version = ZONE_VERSION
    elif definition.bin_axes:
        bin_version = (
            SERVE_ANALYSIS_VERSION if definition.metric_id in SERVE_METRIC_AXES
            else contact_zone_version(spatial_bin_version) if definition.metric_id in SHOT_ANALYSIS_METRICS
            else spatial_bin_version
        )
    return Cell(
        MetricRecord(
            definition.metric_id,
            definition.definition_version,
            subject.kind,
            subject.id,
            {
                **filters,
                "confirmation_evidence": {**confirmation, "practical_estimate": practical.to_record()},
            },
            bin_version,
            n,
            d,
            value,
            len(population),
            d,
            unknown_count,
            dict(sorted(excluded.items())),
            metric_status(d, unknown_count),
            source_ids,
            kind,
            low,
            high,
        ),
        dict(sorted(unknown.items())),
    )


def _point_base(point: CanonicalPoint) -> Sample | None:
    if point.reason == "score_not_point":
        return _excluded(point.id, point.reason)
    return _unknown(point.id, point.reason) if point.reason else None


def _point_team(point: CanonicalPoint, subject: Subject) -> Side | None:
    if subject.kind == "team":
        return require_side(subject.id, "statistics team")
    return point.pairs.get(subject.id)


def _point_role(metric_id: str) -> str | None:
    if metric_id.startswith("serve.") or metric_id == "score.break_point_saved_rate":
        return "serve"
    if (
        metric_id.startswith("return.")
        or metric_id == "score.break_point_conversion_rate"
    ):
        return "return"
    return None


def _point_role_team(point: CanonicalPoint, role: str) -> Side | None:
    if point.server is None:
        return None
    return point.server if role == "serve" else other_side(point.server)


def _point_opportunity(
    point: CanonicalPoint,
    side: Side | None,
    metric_id: str,
    score: ScoreOpportunity | None,
    *, player: str | None = None,
) -> Sample:
    assert point.id is not None
    if score is None:
        return _unknown(point.id, "game_boundaries_or_score_unavailable")
    if "break_point" in metric_id:
        if not score.regular_game:
            return _excluded(point.id, "final_game_or_tiebreak")
        if point.server is None:
            return _unknown(point.id, "server_unknown")
        eligible = score.break_point is not None
    else:
        opportunities = (
            score.game_point
            if metric_id == "score.game_point_conversion_rate"
            else score.match_point
        )
        eligible = side in opportunities
    if not eligible:
        return _excluded(point.id, "not_a_played_opportunity")
    if player is not None:
        identified, hold = point.server_identity
        if identified is None:
            return _unknown(point.id, hold or SERVER_PLAYER_UNKNOWN)
        if identified != player:
            return _excluded(point.id, "other_player")
    if point.winner is None:
        return _unknown(point.id, "winner_unknown")
    return _result(
        point.id,
        point.winner == side,
        points=score.point_ids,
    )


def _trace_geometry_numbering(sample: Sample, numbered: Iterable[tuple[Row, str]]) -> Sample:
    refs = tuple(
        ref for attempt, basis in numbered
        if (basis == OUTCOME_GT_NUMBERING or gt_released_context_hold(attempt) is not None)
        and (ref := attempt_gt_ref(attempt)) is not None
    )
    return _with_outcome_gt(sample, refs, used=bool(refs))


def _first_serve_reference(
    metric_id: str, point: CanonicalPoint, side: Side, attempts: tuple[Row, ...],
) -> Sample | None:
    calls = [
        (attempt["id"], shot)
        for shot in point.shots if shot.role == "serve"
        and (shot.reference_line_call is not None or shot.reference_line_hold is not None)
        and shot.eligibility_reason is None and len(shot.attempts) == 1
        for attempt in shot.attempts
    ]
    if not calls:
        return None
    numbered = [
        (attempt, basis)
        for attempt in attempts if attempt["serve_number"] == 1 and attempt["result"] != "let"
        for basis, hold in (serve_number_evidence(attempt),) if hold is None
    ]
    if len(numbered) != 1:
        return None
    attempt, basis = numbered[0]
    linked = [shot for attempt_id, shot in calls if attempt_id == attempt["id"]]
    if len(linked) != 1:
        return None
    shot = linked[0]
    existing = serve_outcome_route(attempt) if attempt["result"] in ("in", "fault") else None
    assert point.id is not None
    call = shot.reference_line_call if shot.reference_line_hold is None else None
    if call is None:
        if existing is not None or shot.reference_line_hold is None:
            return None
        sample = _geometry_unresolved(point.id, shot.reference_line_hold).with_estimates(
            *shot.geometry_inputs.get("line", ()),
        )
        return _trace_geometry_numbering(replace(
            sample, number_basis=basis,
            attempts=(attempt["id"], *(row["id"] for row in shot.reference_second_serves)),
        ), numbered)
    route = CONFIRMATION_POLICIES[metric_id].choose((existing, ConfirmationRoute.GEOMETRY_LINE_CALL))
    if route != ConfirmationRoute.GEOMETRY_LINE_CALL:
        return None
    if metric_id == "serve.first_in_rate":
        sample = _result(point.id, call.result == "in")
    elif call.result != "in":
        sample = _excluded(point.id, "other_serve_number")
    elif point.winner is None:
        return _unknown(point.id, "winner_unknown")
    else:
        sample = _result(point.id, point.winner == side)
    return _trace_geometry_numbering(replace(
        sample, route=route, number_basis=basis, attempts=(attempt["id"],), geometry_line_call=call,
    ).with_estimates(*shot.geometry_inputs.get("line", ())), numbered)


def _numbered_point(
    metric_id: str, point: CanonicalPoint, side: Side, *, reference_below_high: bool,
    practical: bool = False,
) -> Sample:
    event_id = point.id
    assert event_id is not None
    second = metric_id == "serve.second_point_win_rate"
    route = None
    attempts = point.attempts
    if not practical and not second and (reference := _first_serve_reference(
        metric_id, point, side, attempts,
    )) is not None:
        return reference
    evidence: list[tuple[Row, str, str | None, bool | None]] = []
    for attempt in attempts:
        number, result = attempt["serve_number"], attempt["result"]
        if number == 1 and result != "let":
            eligible = (result == "fault") if second else (result == "in")
            value = eligible if result in ("in", "fault") else None
        elif second and number == 2:
            value = True
        else:
            continue
        basis, hold = serve_number_evidence(attempt)
        if practical and hold == NUMBER_DEPENDS_ON_RESULT:
            hold = None
        evidence.append((attempt, basis, hold, value))
    accepted = [
        (attempt, basis, value)
        for attempt, basis, hold, value in evidence
        if hold is None and value is not None
    ]
    # A result-dependent first fault cannot clear a disputed second serve.
    if second and (number_hold := only_known(attempt.get("number_hold") for attempt in attempts)):
        basis = _number_basis(serve_number_evidence(attempt)[0] for attempt in attempts)
        support = tuple(attempt["id"] for attempt in attempts)
        sample = _unknown(event_id, number_hold)
    elif accepted:
        if second and any(attempt["serve_number"] == 2 for attempt, _, _ in accepted):
            # A numbered second serve is the direct evidence for the opportunity.
            # Preserve a conflict if an independent first serve was called in.
            accepted = [
                (attempt, basis, value)
                for attempt, basis, value in accepted
                if attempt["serve_number"] == 2 or value is False
            ]
        basis = _number_basis(basis for _, basis, _ in accepted)
        support = tuple(attempt["id"] for attempt, _, _ in accepted)
        value = only_known(value for _, _, value in accepted)
        route = (
            ConfirmationRoute.SECOND_OPPORTUNITY
            if second
            and any(
                attempt["serve_number"] == 2
                and (numbering == SECOND_SERVE_AFTER_FAULT or
                     attempt["source_kind"] not in (POINT_RULE_SOURCE, MATCH_SEQUENCE_SOURCE))
                for attempt, numbering, _ in accepted
            )
            else CONFIRMATION_POLICIES[metric_id].choose(
                serve_outcome_route(attempt) for attempt, _, _ in accepted
            )
        )
        if value is None:
            sample = _unknown(event_id, "conflicting_numbered_serve_evidence")
        elif metric_id == "serve.first_in_rate":
            sample = _result(event_id, value)
        elif not value:
            sample = _excluded(event_id, "other_serve_number")
        elif point.winner is None:
            sample = _unknown(event_id, "winner_unknown")
        else:
            sample = _result(event_id, point.winner == side)
            if point.inferred:
                route = ConfirmationRoute.RULE_WINNER
    elif evidence:
        basis = _number_basis(basis for _, basis, _, _ in evidence)
        support = tuple(attempt["id"] for attempt, _, _, _ in evidence)
        holds = {hold or "serve_result_unknown" for _, _, hold, _ in evidence}
        if holds == {NUMBER_DEPENDS_ON_RESULT}:
            sample = _excluded(event_id, NUMBER_DEPENDS_ON_RESULT)
            route = ConfirmationRoute.OWN_FAULT_NUMBERING
        else:
            sample = _unknown(
                event_id, only_known(holds) or "serve_number_or_result_unknown"
            )
    else:
        basis = _number_basis(serve_number_evidence(attempt)[0] for attempt in attempts)
        support = tuple(attempt["id"] for attempt in attempts)
        sample = _unknown(
            event_id,
            "first_serve_result_unknown"
            if not second
            else "serve_number_or_result_unknown",
        )
    sample = replace(sample, number_basis=basis, attempts=support, route=route)
    if any(view.reviewed_play is not None for view in point.local):
        sample = sample.with_estimates(*(
            item for shot in point.shots for view in shot.views
            if view.attempt is not None and view.attempt["id"] in support
            for item in (*view.number_estimates, *view.immediate_estimates)
        ))
    refs = tuple(
        ref for attempt in attempts
        if (not reference_below_high or attempt["id"] in support)
        and (ref := attempt_gt_ref(attempt)) is not None
    )
    # An admitted GT attempt can supply the number on the fixed opportunity route.
    trace_opportunity = reference_below_high and route == ConfirmationRoute.SECOND_OPPORTUNITY and bool(refs)
    return _with_outcome_gt(sample, refs, used=True if trace_opportunity else None)


def _gt_hold(point: CanonicalPoint) -> str | None:
    """The reason a run's GT policy held this point's label, if it did."""
    hold: str | None = only_known(view.outcome_gt_hold for view in point.local)
    return hold


def _loss_player(point: CanonicalPoint, winner: Side) -> str | None:
    cause = only_known(view.cause for view in point.local)
    if cause == "double_fault" and point.server == other_side(winner):
        server: str | None
        server, _ = point.server_identity
        return server
    terminal_ids = {view.terminal_shot_id for view in point.local}
    terminal = [
        shot for shot in point.shots
        if any(view.id in terminal_ids for view in shot.views)
    ]
    if len(terminal) != 1 or terminal[0].identity_conflict:
        return None
    [shot] = terminal
    if cause in SHOT_ERRORS and shot.team == other_side(winner):
        player: str | None = shot.player
        return player
    if cause == "unreturned" and shot.role == "serve" and point.server == winner:
        receiver: str | None = only_known(view.receiver_player for view in point.local)
        return receiver
    return None


def _last_contact(point: CanonicalPoint) -> Contact | None:
    return next((
        shot for shot in reversed(point.shots)
        if shot.exclusion is None and shot.eligibility_reason is None
    ), None)


def _unreturned_doubles_rally(point: CanonicalPoint) -> Sample | None:
    """A winning return or rally shot does not identify either opponent as the loser."""
    if len(point.local) != 1:
        return None
    [local] = point.local
    review = local.reviewed_play
    if review is None or not review.doubles or local.cause != "unreturned" or review.serve_ace:
        return None
    last = _last_contact(point)
    if (
        last is None or last.role not in ("return", "rally") or last.team != point.winner
        or last.id != point.unreturned_shot_id or review.deciding_id not in (None, last.id)
    ):
        return None
    sample = _excluded(local.id, "unreturned_doubles_rally").with_estimates(
        *last.estimates, *last.role_estimates, *last.attribution_inputs("team"),
        *local.play_inputs.get("unreturned", ()), *local.play_inputs.get("terminal_cause", ()),
        EstimatedInput("points", local.id, "individual_loss_applicable", "loss_player_unresolved",
                       "exclude_unreturned_doubles_rally", False),
    )
    return _with_outcome_gt(sample, point.outcome_gt, used=point.terminal_from_gt)


def _estimated_loss_player(
    point: CanonicalPoint, winner: Side,
) -> tuple[str | None, tuple[EstimatedInput, ...]]:
    """Never charge the winner or search back past the actual final hitter."""
    last = _last_contact(point)
    if last is None or last.team != other_side(winner) or last.player is None:
        return None, ()
    failure_inputs: tuple[EstimatedInput, ...] = ()
    if point.selected is not None:
        rule = "last_contact_hitter"
    else:
        cause = only_known(view.cause for view in point.local)
        if not any(
            view.reviewed_play is not None and view.reviewed_play.deciding_id in (None, last.id)
            for view in point.local
        ):
            return None, ()
        if cause == "other":
            # Other endings include partner infractions. Require a failed shot.
            if last.immediate != "other":
                return None, ()
            failure_inputs = last.immediate_estimates
        elif cause not in SHOT_ERRORS:
            return None, ()
        rule = "last_losing_side_contact_hitter"
    return last.player, (
        *last.estimates, *last.attribution_inputs("team"), *last.attribution_inputs("player"), *failure_inputs,
        *(item for view in point.local for item in view.play_inputs.get("terminal_cause", ())),
        EstimatedInput("ball_events", last.id, "loss_player", "loss_player_unresolved", rule, last.player),
    )


def _point_identity(sample: Sample, subject: Subject, point: CanonicalPoint, metric_id: str) -> Sample:
    if point.reason or sample.reason == "error_assessment_undetermined":
        return sample
    if subject.kind == "pair":
        sample = sample.with_estimates(*point.identity_inputs("pair_estimates"))
        if metric_id != "point.played_count":
            sample = sample.with_estimates(*point.identity_inputs("team_estimates"))
    elif subject.kind == "player":
        role = _point_role(metric_id)
        if role and sample.reason != "server_unknown" and (
            not metric_id.startswith("score.") or sample.reason in (None, "other_player")
        ):
            field = "server_estimates" if role == "serve" else "receiver_estimates"
            sample = sample.with_estimates(*point.identity_inputs(field))
        if metric_id in _PLAYER_LOSS_METRICS and point.winner is not None:
            cause = only_known(view.cause for view in point.local)
            if cause == "double_fault":
                return sample.with_estimates(*point.identity_inputs("server_estimates"))
            terminal = {local.terminal_shot_id for local in point.local}
            for shot in point.shots:
                if not any(view.id in terminal for view in shot.views):
                    continue
                if cause == "unreturned" and shot.role == "serve":
                    return sample.with_estimates(*point.identity_inputs("receiver_estimates"))
                if cause in SHOT_ERRORS:
                    return sample.with_estimates(*shot.attribution_inputs("team"), *shot.attribution_inputs("player"))
    return sample


def _point_result(
    metric_id: str,
    subject: Subject,
    point: CanonicalPoint,
    filters: dict[str, Any],
    opportunities: dict[int, ScoreOpportunity],
    *,
    reference_below_high: bool,
    practical: bool = False,
    best_estimate: bool = False,
) -> Sample:
    if (
        best_estimate and metric_id in ("point.forced_error_count", "point.unforced_error_count")
        and only_known(view.assessment for view in point.local) is None
    ):
        return _excluded(point.id, "error_assessment_undetermined")
    if (hold := _point_base(point)) is not None:
        return hold
    event_id = point.id
    assert event_id is not None
    if subject.kind == "player" and metric_id == "score.break_point_saved_rate":
        return _point_opportunity(
            point, point.server, metric_id, opportunities.get(event_id), player=subject.id,
        )
    role = _point_role(metric_id)
    side = _point_team(point, subject)
    if subject.kind == "pair" and subject.id not in point.pairs:
        return _unknown(event_id, "pair_participation_unknown")
    pairs = point.pair_evidence(subject.id) if subject.kind == "pair" else ()
    inferred = point.inferred
    if metric_id == "point.played_count":
        return _result(
            event_id,
            True,
            pairs=pairs,
            route=ConfirmationRoute.RULE_SEGMENT if inferred else None,
        )

    if role is not None:
        role_team = _point_role_team(point, role)
        if role_team is None:
            return _unknown(event_id, "server_unknown")
        if subject.kind == "player":
            player, player_hold = point.server_identity if role == "serve" else (
                only_known(view.receiver_player for view in point.local), "designated_receiver_unknown",
            )
            if player is None:
                return _unknown(event_id, player_hold or SERVER_PLAYER_UNKNOWN)
            if player != subject.id:
                return _excluded(event_id, "other_player")
            side = role_team
        elif side is not None and side != role_team:
            return _excluded(event_id, "other_point_role")
    loss_inputs: tuple[EstimatedInput, ...] = ()
    if subject.kind == "player" and metric_id in _PLAYER_LOSS_METRICS:
        if point.winner is None:
            return _unknown(event_id, "winner_unknown")
        player = _loss_player(point, point.winner)
        if player is None and best_estimate:
            if (outside := _unreturned_doubles_rally(point)) is not None:
                return outside
            player, loss_inputs = _estimated_loss_player(point, point.winner)
        if player is None:
            return _unknown(event_id, "loss_player_unresolved")
        if player != subject.id:
            return _excluded(event_id, "other_player").with_estimates(*loss_inputs)
        side = other_side(point.winner)
    if side is None:
        return _unknown(event_id, "scoring_team_unknown")
    if metric_id.startswith("score."):
        return replace(
            _point_opportunity(point, side, metric_id, opportunities.get(event_id)),
            pairs=pairs,
        )

    attempts = tuple(attempt["id"] for attempt in point.attempts)
    if metric_id in _NUMBERED_POINT_METRICS:
        sample = _numbered_point(
            metric_id, point, side, reference_below_high=reference_below_high, practical=practical,
        )
        return replace(sample, pairs=pairs)
    if metric_id in (
        "serve.double_fault_count",
        "serve.double_fault_rate",
        "serve.ace_count",
        "serve.ace_rate",
    ):
        double_fault = "double_fault" in metric_id
        result = only_known(
            view.double_fault if double_fault else view.ace for view in point.local
        )
        if result is None:
            return _unknown(
                event_id,
                _gt_hold(point)
                or (
                    "double_fault_status_unknown"
                    if double_fault
                    else "ace_status_unknown"
                ),
            )
        underlying = [
            view.double_fault_route if double_fault else view.ace_route
            for view in point.local
        ]
        route = CONFIRMATION_POLICIES[metric_id].choose(underlying)
        return _with_outcome_gt(
            _result(
                event_id,
                result,
                attempts=attempts,
                shots=point.return_evidence_ids,
                estimates=tuple(
                    item for view in point.local if not double_fault and view.ace == result
                    and (route is None or view.ace_route == route)
                    for item in view.ace_estimates
                ),
                pairs=pairs,
                route=route,
            ),
            (*point.outcome_gt, *point.serve_outcome_gt),
            used=any(item in _GT_ROUTES for item in underlying),
        )
    if point.winner is None:
        if point.sequence is not None and metric_id in (
            "point.win_rate", "serve.point_win_rate", "return.point_win_rate",
        ):
            field = "winner_team" if subject.kind == "team" else "winner_pair"
            if point.sequence["facts"][field]["candidates"]:
                return Sample(
                    event_id, pairs=pairs, route=ConfirmationRoute.RULE_WINNER,
                    excluded=True, reason=OUTCOME_DEPENDENT_CONFIRMATION,
                )
        return _unknown(event_id, "winner_unknown")
    if metric_id in ("point.win_rate", "serve.point_win_rate", "return.point_win_rate"):
        server_views = point.local if subject.kind == "player" and role == "serve" else ()
        return _result(
            event_id,
            point.winner == side,
            attempts=attempts if subject.kind == "player" else (),
            pairs=tuple(sorted({*pairs, *(row_id for view in server_views for row_id in view.server_pair_assignment_ids)})),
            shots=tuple(sorted({view.server_contact_id for view in server_views if view.server_contact_id is not None})),
            route=ConfirmationRoute.RULE_WINNER if inferred else None,
        )
    if point.winner == side:
        return _excluded(event_id, "point_won")
    if metric_id == "point.terminal_cause_count":
        cause = only_known(view.cause for view in point.local)
        unknown_reason = only_known(view.cause_unknown_reason for view in point.local)
        return (
            _unknown(event_id, unknown_reason or "terminal_cause_unknown")
            if cause is None
            else _with_outcome_gt(
                _result(
                    event_id,
                    cause == filters["terminal_cause"],
                    pairs=pairs,
                    route=CONFIRMATION_POLICIES[metric_id].choose(
                        view.cause_route for view in point.local if view.cause == cause
                    ),
                    shots=tuple(
                        sorted(
                            {
                                key
                                for view in point.local
                                for key in view.terminal_event_ids
                                if view.cause == cause
                            }
                        )
                    ),
                    attempts=tuple(
                        sorted(
                            {
                                key
                                for view in point.local
                                for key in view.terminal_attempt_ids
                                if view.cause == cause
                            }
                        )
                    ),
                ),
                point.outcome_gt,
            )
        ).with_estimates(*loss_inputs)
    assessment = only_known(view.assessment for view in point.local)
    if assessment is None:
        return _unknown(event_id, "error_assessment_undetermined").with_estimates(*loss_inputs)
    expected = "forced" if metric_id == "point.forced_error_count" else "unforced"
    return _result(
        event_id, assessment == expected, pairs=pairs, estimates=loss_inputs,
        shots=tuple(sorted({key for view in point.local for key in view.terminal_event_ids}))
        if subject.kind == "player" else (),
        attempts=tuple(sorted({key for view in point.local for key in view.terminal_attempt_ids}))
        if subject.kind == "player" else (),
    )


def _serve_analysis_sample(
    metric_id: str, subject: Subject, serve: Serve, bins: dict[str, str],
    *, practical: bool = False,
) -> Sample:
    attempt_id = serve.attempt_id
    if serve.result.value == "let":
        return _excluded(attempt_id, "service_let")
    score = serve.score
    inputs = [score.estimates["server_team"]] if "server_team" in score.estimates else []
    if subject.kind == "team" and score.server is not None and score.server != subject.id:
        return _excluded(attempt_id, "other_service_team").with_estimates(*inputs)
    if serve.shot is not None:
        inputs.extend(
            EstimatedInput("ball_events", view.id, "serve_contact", "serve_contact_uncertain",
                           "count_probable_serve", {"kind": "shot", "subtype": view.event["subtype"]})
            for view in serve.shot.views if view.event.get("estimated_from_status") == "probable"
        )
        if serve.contact_side is not None:
            inputs.extend(serve.shot.geometry_inputs.get("contact_x_side", ()))
    if serve.side.value is not None:
        if "score_before" in score.estimates:
            inputs.append(score.estimates["score_before"])
        if serve.side.value != bins["serve_side"]:
            return _excluded(attempt_id, "outside_serve_condition").with_estimates(*inputs)
    if serve.point_outcome.value is not None:
        if "winner_team" in score.estimates:
            inputs.append(score.estimates["winner_team"])
        if serve.point_outcome.value != bins["point_outcome"]:
            return _excluded(attempt_id, "outside_serve_condition").with_estimates(*inputs)
    if serve.shot is not None:
        inputs.extend(serve.shot.immediate_estimates)
        if metric_id == SERVE_COURSE_SHARE:
            inputs.extend(item for view in serve.shot.views for item in view.bounce_estimates)
    if subject.kind == "player":
        if serve.point is not None:
            inputs.extend(serve.point.identity_inputs("server_estimates"))
        if serve.shot is not None:
            inputs.extend(serve.shot.attribution_inputs("player"))
            if score.server is not None:
                inputs.extend(serve.shot.attribution_inputs("team"))
    return _serve_condition(metric_id, subject, serve, bins, practical=practical).with_estimates(*inputs)


def _exclude_disputed_landing(event_id: int | None, shot: Contact) -> Sample:
    return _excluded(event_id, GEOMETRY_OUTCOME_CONFLICT).with_estimates(
        *shot.immediate_estimates,
        EstimatedInput("ball_events", shot.id, "landing_applicable", GEOMETRY_OUTCOME_CONFLICT,
                       "exclude_disputed_landing", False),
    )


def _serve_condition(
    metric_id: str, subject: Subject, serve: Serve, bins: dict[str, str],
    *, practical: bool,
) -> Sample:
    attempt_id = serve.attempt_id
    player_hold = None
    if subject.kind == "player":
        player = serve.player
        if player.value is not None and player.value != subject.id:
            return _excluded(attempt_id, "other_player")
        player_hold = player.missing_reason
        if player_hold not in (None, "server_player_unknown"):
            return _unknown(attempt_id, player_hold)
    practical_course = practical and metric_id == SERVE_COURSE_SHARE
    course = serve.practical_course if practical_course else serve.course
    if metric_id == SERVE_COURSE_SHARE and serve.shot is not None:
        if serve.shot.disputed_landing:
            return _exclude_disputed_landing(attempt_id, serve.shot)
        landing = serve.shot.geometry_inputs.get("landing", ())
        for item in landing:
            if item.reason == "net_stopped" or (
                item.reason == "no_active_ball" and not any(v.adopted_bounce_xy is not None for v in serve.shot.views)
            ):
                return _excluded(attempt_id, item.reason).with_estimates(*landing)
    result_hold = course.missing_reason if practical_course else serve.result.missing_reason
    if hold := result_hold or serve.side.missing_reason or serve.point_outcome.missing_reason or player_hold:
        return _unknown(attempt_id, hold)
    point, shot = serve.point, serve.shot
    assert attempt_id is not None and point is not None and point.id is not None and shot is not None
    evidence = {
        "points": (point.id,),
        "shots": serve.event_ids,
        "geometry_ids": shot.geometry_ids,
        "sequence_points": point.sequence_point_ids,
    }
    if metric_id == SERVE_MEAN_SPEED:
        if serve.speed_kmh.value is None:
            assert serve.speed_kmh.missing_reason is not None
            return _unknown(attempt_id, serve.speed_kmh.missing_reason)
        sources = (*serve.practical_result_sources, *serve.practical_speed_sources) if practical else ()
        return _result(attempt_id, True, measurement=serve.speed_kmh.value, practical_sources=sources,
                       **evidence).with_estimates(*shot.geometry_inputs.get("outgoing_speed_mps", ()))
    axis = "serve_type" if metric_id == SERVE_TYPE_SHARE else "serve_course"
    fact = serve.serve_type if metric_id == SERVE_TYPE_SHARE else course
    landing_inputs = shot.geometry_inputs.get("landing", ()) if metric_id == SERVE_COURSE_SHARE else ()
    if fact.value is None:
        assert fact.missing_reason is not None
        return _unknown(attempt_id, fact.missing_reason).with_estimates(*landing_inputs)
    return _result(
        attempt_id, fact.value == bins[axis], **evidence,
        practical_sources=(
            (*serve.practical_result_sources, *serve.practical_course_sources) if practical_course
            else serve.practical_result_sources if practical else ()
        ),
    ).with_estimates(*fact.estimates, *landing_inputs)


def _return_sample(subject: Subject, point: CanonicalPoint) -> Sample:
    attempt_id = point.serve_attempt_id
    if point.reason == "score_not_point":
        return _excluded(attempt_id, point.reason)
    if point.reason:
        return _unknown(attempt_id, point.reason)
    receiver = _point_role_team(point, "return")
    if receiver is None:
        return _unknown(attempt_id, "server_unknown")
    if subject.kind == "player":
        player = only_known(view.receiver_player for view in point.local)
        if player is not None and player != subject.id:
            return _excluded(attempt_id, "other_player")
    else:
        side = _point_team(point, subject)
        if side is not None and side != receiver:
            return _excluded(attempt_id, "other_point_role")
    if only_known(view.double_fault for view in point.local) is True:
        return _excluded(attempt_id, "double_fault")
    if attempt_id is None:
        return _unknown(None, "legal_serve_unknown")
    if subject.kind == "player" and player is None:
        return _unknown(attempt_id, "designated_receiver_unknown")
    if subject.kind != "player" and side is None:
        return _unknown(attempt_id, "scoring_team_unknown")
    result = only_known(view.return_in_play for view in point.local)
    if result is None:
        return _unknown(attempt_id, "return_result_unknown")
    assert point.id is not None
    sample = _with_outcome_gt(
        _result(
            attempt_id,
            result,
            points=(point.id,),
            shots=point.return_evidence_ids,
            attempts=point.serve_attempt_ids,
            estimates=tuple(
                item for shot in point.shots if any(view.id in point.return_evidence_ids for view in shot.views)
                for item in (*shot.role_estimates, *shot.immediate_estimates)
            ),
            pairs=point.pair_evidence(subject.id) if subject.kind == "pair" else (),
            route=CONFIRMATION_POLICIES["return.in_play_rate"].choose(
                view.return_route for view in point.local
            ),
        ),
        (*point.outcome_gt, *point.serve_outcome_gt),
    )
    refs = tuple(
        ref
        for shot in point.shots
        if any(view.id in point.return_evidence_ids for view in shot.views)
        for ref in shot.role_gt
    )
    return _with_outcome_gt(sample, (*sample.outcome_gt, *refs), used=True) if refs else sample


def _game_sample(
    metric_id: str, subject: Subject, game: Game, points: dict[int, CanonicalPoint], *, best_estimate: bool = False,
) -> Sample:
    event_id = game.id
    if not game.regular:
        return _excluded(event_id, "final_game_or_tiebreak")
    if game.reason is not None:
        return _unknown(event_id, game.reason)
    if game.server is None or game.winner is None or event_id is None:
        return _unknown(event_id, "game_server_or_winner_unknown")
    estimates: tuple[EstimatedInput, ...] = ()
    if subject.kind == "player":
        identified = single_server_player(points[point_id].server_identity[0] for point_id in game.point_ids)
        if identified is None and best_estimate:
            identified, estimates = opening_server(points[game.point_ids[0]])
        else:
            estimates = tuple(
                item for key in game.point_ids for item in points[key].identity_inputs("server_estimates")
            )
        if identified is None:
            return _unknown(event_id, GAME_SERVER_PLAYER_UNRESOLVED)
        if identified != subject.id:
            return _excluded(event_id, "other_player").with_estimates(*estimates)
        side = game.server
    else:
        if subject.kind == "pair":
            estimates = tuple(
                item for key in game.point_ids for item in points[key].pair_team_inputs
            )
        sides = [_point_team(points[point_id], subject) for point_id in game.point_ids]
        side = only_known(sides)
        if side is None or None in sides:
            return _unknown(event_id, "game_subject_unknown")
        eligible = game.server if metric_id == "game.service_win_rate" else other_side(game.server)
        if eligible != side:
            return _excluded(event_id, "other_game_role").with_estimates(*estimates)
    return _result(
        event_id,
        game.winner == side,
        points=game.point_ids,
        estimates=estimates,
    )


def _rally_sample(metric_id: str, point: CanonicalPoint) -> Sample:
    if (hold := _point_base(point)) is not None:
        return hold
    values = (
        point.rally_contact_ids
        if metric_id == "rally.contact_count"
        else point.rally_completed_ids
    )
    if values is None:
        return _unknown(point.id, "rally_boundaries_or_contacts_unknown")
    refs = [*point.outcome_gt] if point.terminal_from_gt else []
    refs.extend(
        ref
        for shot in point.shots
        if shot.id in (point.rally_contact_ids or ())
        for ref in (*shot.context_gt, *shot.role_gt)
    )
    coverage = min((view.rally_estimates for view in point.local if view.rally_contact_ids is not None),
                   key=len, default=())
    sample = Sample(point.id, values).with_estimates(*coverage, *(
        item for shot in point.shots if shot.id in (point.rally_contact_ids or ())
        for item in (*shot.estimates, *shot.role_estimates)
    ))
    return _with_legal_serve_gt(sample, refs, (view.rally_start_gt for view in point.local))


def _shot_bins(shot: Contact) -> dict[str, str]:
    bins = dict(shot.bins)
    if shot.role is not None:
        bins["shot_role"] = shot.role
    if shot.subtype is not None:
        bins["shot_subtype"] = shot.subtype
    return bins


def _missing_bin(shot: Contact, axis: str) -> str:
    if axis == "zone":
        reason: str | None = shot.zone.missing_reason
        assert reason is not None
        return reason
    if axis in ("shot_role", "shot_subtype"):
        return f"{axis}_unknown"
    reasons: dict[str, str] = shot.bin_reasons
    if axis in reasons:
        return reasons[axis]
    row = shot.landing_geometry if axis.startswith("landing_") else shot.geometry
    if row is None:
        return "geometry_missing"
    quality = row["quality_json"]
    if axis == "contact_height":
        if quality.get("contact_height_bin_ambiguous"):
            return "contact_height_boundary_spanned"
        return "contact_height_bin_unassigned"
    return (
        quality.get("landing_bin_evidence", {}).get(axis, {}).get("held_reason")
        or f"{axis}_unassigned"
    )


def _shot_owner(shot: Contact, subject: Subject) -> tuple[str | None, Side | None]:
    if subject.kind == "team":
        team = shot.team
        return team, team
    field = "pair" if subject.kind == "pair" else "player"
    actor = shot.player if subject.kind == "player" else only_known(
        view.attribution.pair for view in shot.views if view.excluded is None
    )
    # Team credit for a player's or pair's point requires consistent team
    # evidence among the copies in which that subject is attributed.
    actor_team = (
        only_known(
            view.attribution.team
            for view in shot.views
            if view.excluded is None and getattr(view.attribution, field) == actor
        )
        if actor is not None
        else None
    )
    return actor, actor_team


def _shot_population(
    shot: Contact, subject: Subject, metric_id: str, filters: dict[str, Any],
    *, reading: StatisticsReading | None = None,
) -> Sample | None:
    reading = reading if reading is not None and reading.practical else None
    analysis = metric_id in SHOT_ANALYSIS_METRICS
    exclusion = shot.analysis_exclusion if analysis else shot.exclusion
    if exclusion is not None:
        return _excluded(shot.id, exclusion)
    role = shot.role
    required_role = filters.get("shot_role")
    if metric_id == "shot.terminal_error_rate":
        required_role = "non_serve"
    if required_role == "non_serve" and role == "serve":
        return _excluded(shot.id, "serve_attempt")
    if required_role in SHOT_ROLES and role is not None and role != required_role:
        return _excluded(shot.id, "other_shot_role").with_estimates(*shot.estimates, *shot.role_estimates)
    actor, _ = _shot_owner(shot, subject)
    landing = shot.landing_geometry
    if metric_id.startswith("conditional.landing_") and landing is not None:
        if shot.disputed_landing:
            if actor is not None and actor != subject.id:
                return _excluded(shot.id, "other_shot_subject").with_estimates(*shot.attribution_inputs(subject.kind))
            return _exclude_disputed_landing(shot.id, shot).with_estimates(*shot.attribution_inputs(subject.kind))
        source = landing["landing_source_kind"]
        if source is None:
            reason = landing["landing_missing_reason"]
            if reason in (
                "net_stopped",
                "no_active_ball",
                "intercepted_before_bounce",
                "self_court_bounce",
                "bounce_outside_point",
                "let_after_bounce",
                "service_let",
            ):
                exclusion_sample = _excluded(shot.id, reason)
                if actor is not None and actor != subject.id:
                    return exclusion_sample
                return exclusion_sample.with_estimates(*shot.geometry_inputs.get("landing", ()))
            if actor is not None and actor != subject.id:
                return _excluded(shot.id, "other_shot_subject").with_estimates(*shot.attribution_inputs(subject.kind))
            return _unknown(shot.id, reason or "landing_missing")
        if source != "observed" and not (
            source == "estimated" and (reading is not None or "landing" in shot.geometry_inputs)
        ):
            return _excluded(shot.id, "estimated_landing")
    bins = filters.get("bins", {})
    actual = (
        _ledger_landing_bins(shot, reading)
        if reading is not None and metric_id.startswith("conditional.landing_") else _shot_bins(shot)
    )
    if analysis:
        if "stroke" in bins and shot.stroke not in ANALYSIS_STROKES:
            reason = "volley_center" if shot.stroke == "volley_center" else "shot_subtype_unknown"
            return _excluded(shot.id, reason)
        if shot.stroke is not None:
            actual["stroke"] = shot.stroke
        zone = practical_zone(shot, reading)[0] if reading is not None else shot.zone.zone
        if zone is not None:
            actual["zone"] = zone
    if "shot_role" in bins and role is not None and role != bins["shot_role"]:
        return _excluded(shot.id, "other_bin").with_estimates(*shot.estimates, *shot.role_estimates)
    for axis, key in bins.items():
        if axis in actual and actual[axis] != key:
            sample = _excluded(shot.id, "other_bin")
            if actor is None or actor == subject.id:
                sample = sample.with_estimates(*shot.geometry_inputs.get(axis, ()))
            return sample
    if actor is not None and actor != subject.id:
        return _excluded(shot.id, "other_shot_subject").with_estimates(*shot.attribution_inputs(subject.kind))
    if reading is not None and not any(
        "estimated_from_status" in view.event or reading.value(FactKind.CONTACT_KIND, "ball_events", view.id) == "shot"
        for view in shot.views if view.excluded is None
    ):
        return _unknown(shot.id, "contact_not_admitted")
    detected_contact = shot.predicted and metric_id in ("shot.count", "shot.type_share")
    if not detected_contact and (reason := shot.eligibility_reason) is not None:
        return _unknown(shot.id, reason)
    if (
        role is None
        and metric_id not in _ROLE_OPTIONAL_METRICS
        and not detected_contact
        and not (analysis and shot.stroke is not None)
    ):
        return _unknown(shot.id, "shot_role_unknown")
    for axis in bins:
        if axis not in actual:
            return _unknown(shot.id, _missing_bin(shot, axis))
    if actor is None:
        reason = only_known(
            getattr(view.attribution, f"{subject.kind}_missing_reason")
            for view in shot.views
            if view.excluded is None
        )
        return _unknown(shot.id, reason or f"shot_{subject.kind}_unknown")
    return None


def _uses_role(metric_id: str, filters: dict[str, Any]) -> bool:
    return (
        metric_id not in _ROLE_OPTIONAL_METRICS
        or "shot_role" in filters
        or "shot_role" in filters.get("bins", {})
    )


def _shot_population_gt(
    shot: Contact, metric_id: str, filters: dict[str, Any]
) -> tuple[GtRef, ...]:
    return (*shot.context_gt, *(shot.role_gt if _uses_role(metric_id, filters) else ()))


def _shot_inputs(shot: Contact, metric_id: str, filters: Row) -> tuple[EstimatedInput, ...]:
    inputs: tuple[EstimatedInput, ...] = shot.estimates
    if shot.geometry_inputs:
        inputs = (*inputs, *(item for axis in filters.get("bins", {}) for item in shot.geometry_inputs.get(axis, ())))
        if metric_id.startswith("conditional.landing_"):
            inputs = (*inputs, *shot.geometry_inputs.get("landing", ()))
    if _uses_role(metric_id, filters) and not (
        metric_id in SHOT_ANALYSIS_METRICS and shot.stroke is not None and "shot_role" not in filters.get("bins", {})
    ):
        return (*inputs, *shot.role_estimates)
    return inputs


def _shot_sample(
    metric_id: str, subject: Subject, shot: Contact, filters: dict[str, Any],
    *, reading: StatisticsReading | None = None,
) -> Sample:
    if (hold := _shot_population(shot, subject, metric_id, filters, reading=reading)) is not None:
        return hold if hold.excluded else hold.with_estimates(
            *_shot_inputs(shot, metric_id, filters), *shot.attribution_inputs(subject.kind),
        )
    attribution = shot.attribution_inputs(subject.kind)
    practical = reading is not None and reading.practical
    if metric_id == "shot.count":
        sample = _result(shot.id, True)
    elif metric_id == "shot.type_share":
        sample = (
            _unknown(shot.id, "shot_subtype_unknown")
            if shot.subtype is None
            else _result(shot.id, shot.subtype == filters["shot_subtype"])
        )
    elif metric_id in SHOT_MEASUREMENT_UNITS:
        sample = _shot_measurement(shot, metric_id, reading=reading if practical else None)
    elif metric_id in SHOT_MISS_RESULTS and practical:
        outcome = practical_shot_outcome(shot, reading)
        if outcome is None:
            return _unknown(shot.id, "shot_outcome_not_admitted").with_estimates(*attribution)
        requested = SHOT_MISS_RESULTS[metric_id]
        sample = _result(
            shot.id,
            outcome.result in SHOT_FAILURES if requested is None else outcome.result == requested,
            practical_sources=outcome.sources,
        )
    elif metric_id in SHOT_MISS_RESULTS:
        sample = _with_outcome_gt(
            _shot_miss_sample(shot, metric_id, reading), shot.outcome_gt
        )
    else:
        attempts = tuple(row["id"] for row in shot.attempts)
        policy = CONFIRMATION_POLICIES[metric_id]
        refs = (
            shot.landing_outcome_gt
            if metric_id == "conditional.landing_out_rate" and shot.landing_outcome_gt is not None
            else shot.outcome_gt
        )
        sample = _with_outcome_gt(
            _shot_result(metric_id, shot, filters, attempts, policy), refs
        )
        if practical:
            assert reading is not None
            sample = _ledger_shot_result(metric_id, shot, filters, sample, reading)
    sample = sample.with_estimates(*_shot_inputs(shot, metric_id, filters), *attribution)
    if sample.number_basis is not None:
        sample = sample.with_estimates(*(item for view in shot.views for item in view.number_estimates))
    if sample.route == ConfirmationRoute.REVIEWED_OUT_SUBTYPE:
        assert shot.reviewed_out is not None and shot.shot_analysis_line_call is not None
        sample = replace(sample, geometry_ids=shot.shot_analysis_line_call.shot_geometry_ids)
        sample = sample.with_estimates(
            shot.reviewed_out, *shot.immediate_estimates, *shot.geometry_inputs.get("line", ()),
        )
    # A conflict uses both inputs even though neither result enters the denominator.
    conflict = sample.reason == GEOMETRY_OUTCOME_CONFLICT
    if sample.geometry_line_call is not None or conflict or sample.reason in (
        OVERLAPPING_LINE_CONFLICT, GEOMETRY_FIRST_SERVE_CONFLICT,
    ):
        sample = sample.with_estimates(*shot.geometry_inputs.get("line", ()))
    if conflict or (sample.route is not None and sample.route in shot.immediate_routes):
        sample = sample.with_estimates(*shot.immediate_estimates)
    if metric_id in SHOT_ANALYSIS_METRICS and "zone" in filters["bins"] and (
        sample.numerator_ids is not None or sample.reason == OUTCOME_DEPENDENT_CONFIRMATION
    ):
        sample = replace(sample, geometry_ids=shot.geometry_ids)
    if practical and sample.numerator_ids is not None:
        assert reading is not None
        sources = (
            *_ledger_bin_sources(shot, filters, reading),
            *practical_contact_sources(shot, reading),
        )
        return replace(sample, practical_sources=(*sample.practical_sources, *sources))
    if refs := _shot_population_gt(shot, metric_id, filters):
        return _with_outcome_gt(sample, (*sample.outcome_gt, *refs), used=True)
    return sample


_LANDING_AXES = {
    "landing_lane": FactKind.LANDING_LANE,
    "landing_depth": FactKind.LANDING_DEPTH,
    "landing_course": FactKind.LANDING_COURSE,
}


def _ledger_landing_bins(shot: Contact, reading: StatisticsReading) -> dict[str, str]:
    bins = {axis: key for axis, key in _shot_bins(shot).items() if axis not in _LANDING_AXES}
    for axis, kind in _LANDING_AXES.items():
        if axis in shot.bin_reasons:
            continue
        value = only_known(
            reading.value(kind, "shot_geometry_features", row_id) for row_id in shot.geometry_ids
        )
        if value is not None:
            bins[axis] = value
    return bins


def _ledger_bin_sources(
    shot: Contact, filters: dict[str, Any], reading: StatisticsReading,
) -> tuple[PracticalSource, ...]:
    bins = filters.get("bins", {})
    sources = set(practical_zone(shot, reading)[1]) if "zone" in bins else set()
    for axis, kind in _LANDING_AXES.items():
        if axis in bins:
            for row_id in shot.geometry_ids:
                admitted = reading.admission(kind, "shot_geometry_features", row_id)
                if admitted is not None:
                    sources.update(practical_sources(admitted))
    return tuple(sorted(sources))


def _ledger_shot_result(
    metric_id: str, shot: Contact, filters: dict[str, Any], sample: Sample,
    reading: StatisticsReading,
) -> Sample:
    if metric_id in _LANDING_CALL_METRICS:
        if (
            metric_id == "conditional.landing_out_rate"
            and shot.landing_call is not None
            and sample.numerator_ids is not None
            and sample.geometry_line_call is None
        ):
            return sample
        if (call := practical_landing(shot, reading)) is not None:
            requested = filters.get("landing_result")
            return _result(
                shot.id, call.result in OUT_CAUSES if requested is None else call.result == requested,
                practical_sources=call.sources,
            )
        return _unknown(shot.id, "landing_result_not_admitted")
    if metric_id in ("conditional.shot_error_rate", "shot.terminal_error_rate") and shot.role != "serve":
        if sample.route == ConfirmationRoute.ESTIMATED_SHOT_FAILURE:
            return sample
        # A tie-break between two out subtypes is specific to miss analysis.
        # Keep the prior admission requirements for these binary error rates.
        if (outcome := practical_shot_outcome(shot, reading, include_reviewed_subtype=False)) is not None:
            return _result(shot.id, outcome.result in SHOT_FAILURES, practical_sources=outcome.sources)
        return _unknown(shot.id, "shot_outcome_not_admitted")
    return sample


def _shot_measurement(
    shot: Contact, metric_id: str, *, reading: StatisticsReading | None = None,
) -> Sample:
    row = shot.geometry
    if row is None:
        return _unknown(shot.id, "shot_geometry_missing")
    quality = row["quality_json"]
    speed = metric_id == "shot.mean_speed"
    column = "outgoing_speed_mps" if speed else "contact_height_m"
    if reading is not None:
        kind = FactKind.OUTGOING_SPEED if speed else FactKind.CONTACT_HEIGHT
        admitted = reading.admission(kind, "shot_geometry_features", row["id"])
        if admitted is None:
            return _unknown(shot.id, f"{column}_not_admitted")
        measurement = float(admitted.value) * 3.6 if speed else float(admitted.value)
        return _result(shot.id, True, measurement=measurement, practical_sources=practical_sources(admitted))
    value = row.get(column)
    if value is None or not isfinite(value):
        reason = "outgoing_speed_missing" if speed else "contact_height_missing"
        return _unknown(shot.id, reason)
    source = (
        quality.get("speed_source_kind", {}).get("outgoing") if speed else
        quality.get("contact", {}).get("position_source_kind")
    )
    return _result(
        shot.id, True, measurement=value * 3.6 if speed else value,
        estimated_measurement=source != "observed", geometry_ids=(row["id"],),
    ).with_estimates(*shot.geometry_inputs.get(column, ()))


def _shot_miss_sample(
    shot: Contact, metric_id: str, reading: StatisticsReading | None = None,
) -> Sample:
    if reading is not None:
        record = reading.fact(FactKind.SHOT_OUTCOME, "ball_events", shot.id)
        if record is not None:
            metadata = record.metadata or {}
            route = ConfirmationRoute(metadata["confirmation_route"])
            admitted = reading.adopted.get(record.id)
            if admitted is not None:
                result = admitted.value
                requested = SHOT_MISS_RESULTS[metric_id]
                geometry = tuple(metadata["evidence_geometry_ids"])
                return _result(
                    shot.id, result in SHOT_FAILURES if requested is None else result == requested,
                    route=route, shots=shot.evidence_ids,
                    geometry_line_call=GeometryLineCall(
                        "in" if result == "legal" else result, geometry,
                    ) if geometry else None,
                )
            if record.hold_reason == OUTCOME_DEPENDENT_CONFIRMATION:
                return replace(
                    _excluded(shot.id, OUTCOME_DEPENDENT_CONFIRMATION),
                    route=route, shots=shot.evidence_ids,
                )
            return _unknown(shot.id, record.hold_reason or "immediate_result_unknown")
    outcome = shot_analysis_outcome(shot)
    if reading is not None and not (outcome.geometry_line_call and shot.geometry_inputs.get("line")):
        return _geometry_unresolved(shot.id, outcome.hold_reason or "immediate_result_unknown")
    if outcome.result is None:
        assert outcome.hold_reason is not None
        return _geometry_unresolved(shot.id, outcome.hold_reason)
    requested = SHOT_MISS_RESULTS[metric_id]
    return _result(
        shot.id,
        outcome.result in SHOT_FAILURES if requested is None else outcome.result == requested,
        route=outcome.source, shots=shot.evidence_ids,
        geometry_line_call=outcome.geometry_line_call,
    )


def _geometry_call_sample(shot: Contact, filters: dict[str, Any]) -> Sample:
    if not shot.geometry_line_call_allowed:
        return _unknown(shot.id, "geometry_line_call_source_not_selected")
    """S4's line call as a candidate. It is never a confirmed line call."""
    landing = shot.landing_geometry
    if landing is None:
        return _unknown(shot.id, "geometry_missing")
    call = landing["landing_result"]
    if call == "uncertain":
        return _unknown(shot.id, "geometry_line_call_uncertain")
    if call not in ("in", *OUT_CAUSES):
        return _unknown(shot.id, "geometry_line_call_unavailable")
    requested = filters.get("landing_result")
    return _result(
        shot.id, call in OUT_CAUSES if requested is None else call == requested
    ).with_estimates(*shot.geometry_inputs.get("geometry_line", ()))


def _shot_result(
    metric_id: str,
    shot: Contact,
    filters: dict[str, Any],
    attempts: tuple[int, ...],
    policy: ConfirmationPolicy,
) -> Sample:
    if metric_id == "conditional.landing_geometry_out_rate":
        return _geometry_call_sample(shot, filters)
    geometry = shot.reference_line_call if shot.reference_line_hold is None else None
    geometry_route = ConfirmationRoute.GEOMETRY_LINE_CALL if geometry is not None else None
    if metric_id == "conditional.landing_out_rate":
        requested = filters.get("landing_result")
        if shot.estimated_line is not None:
            call = shot.estimated_line
            return _result(
                shot.id, call.result != "in" if requested is None else call.result == requested,
                route=ConfirmationRoute.GEOMETRY_LINE_CALL, geometry_line_call=call,
                estimates=shot.line_estimates,
            )
        if geometry is not None and policy.choose((shot.landing_route, geometry_route)) == geometry_route:
            return _result(
                shot.id, geometry.result != "in" if requested is None else geometry.result == requested,
                route=geometry_route, geometry_line_call=geometry,
            )
        line = shot.landing_call
        if line not in ("in", *OUT_CAUSES):
            return _unknown(shot.id, shot.estimated_line_hold or shot.reference_line_hold or "landing_line_call_unknown")
        return _result(
            shot.id,
            line in OUT_CAUSES if requested is None else line == requested,
            route=shot.landing_route,
            shots=shot.evidence_ids,
            attempts=attempts,
        )
    immediate = shot.immediate
    if shot.role == "serve":
        decisions = [serve_number_evidence(attempt) for attempt in shot.attempts]
        if not decisions and any(view.number_estimates for view in shot.views):
            basis = _number_basis(
                item.rule for view in shot.views for item in view.number_estimates if item.field == "serve_number"
            )
            if immediate in ("in", "fault"):
                return _result(
                    shot.id, immediate == "fault",
                    route=ConfirmationRoute.ESTIMATED_REPLY
                    if shot.disputed_landing else ConfirmationRoute.RULE_SERVE,
                    number_basis=basis,
                )
            return replace(_unknown(shot.id, "serve_result_unresolved"), number_basis=basis)
        basis = _number_basis(basis for basis, _ in decisions)
        holds = {hold for _, hold in decisions if hold is not None}
        route = None
        if not decisions:
            sample = _unknown(shot.id, "serve_number_unknown")
        elif all(hold is not None for _, hold in decisions):
            hold_reason = only_known(holds) or "serve_number_or_result_unknown"
            sample = (
                _excluded(shot.id, hold_reason)
                if hold_reason == NUMBER_DEPENDS_ON_RESULT
                else _unknown(shot.id, hold_reason)
            )
            if hold_reason == NUMBER_DEPENDS_ON_RESULT:
                route = ConfirmationRoute.OWN_FAULT_NUMBERING
        else:
            numbered = tuple(
                (attempt, basis) for attempt, (basis, hold) in zip(shot.attempts, decisions, strict=True)
                if hold is None
            )
            routes = (
                tuple(serve_outcome_route(attempt) for attempt, _ in numbered)
                if immediate in ("in", "fault") else ()
            )
            if shot.disputed_landing:
                route = ConfirmationRoute.ESTIMATED_REPLY
            else:
                route = policy.choose((*routes, geometry_route if len(shot.attempts) == 1 else None))
            if geometry is not None and route == ConfirmationRoute.GEOMETRY_LINE_CALL:
                return _trace_geometry_numbering(_result(
                    shot.id, geometry.result != "in", route=route, number_basis=basis,
                    attempts=tuple(attempt["id"] for attempt, _ in numbered), geometry_line_call=geometry,
                ), numbered)
            sample = (
                _result(shot.id, immediate == "fault") if immediate in ("in", "fault")
                else _geometry_unresolved(shot.id, shot.reference_line_hold or "serve_result_unknown")
            )
            route = route or sample.route
        return replace(
            sample,
            number_basis=basis,
            attempts=attempts,
            shots=shot.evidence_ids,
            route=route,
        )
    if geometry is not None and len({
        view.immediate for view in shot.views if view.immediate is not None and view.excluded is None
    }) > 1:
        return _unknown(shot.id, "overlapping_shot_outcome_conflict")
    route = policy.choose((*shot.immediate_routes, geometry_route))
    if geometry is not None and route == ConfirmationRoute.GEOMETRY_LINE_CALL:
        return _result(
            shot.id, geometry.result != "in", route=route, geometry_line_call=geometry,
        )
    if immediate not in ("legal", *SHOT_FAILURES):
        return _geometry_unresolved(shot.id, shot.reference_line_hold or "immediate_result_unknown")
    return _result(
        shot.id,
        immediate in SHOT_FAILURES,
        route=route,
        shots=shot.evidence_ids,
    )


def _shot_point_sample(
    metric_id: str, subject: Subject, point: CanonicalPoint, filters: dict[str, Any],
    *, reading: StatisticsReading | None = None,
) -> Sample | None:
    if point.sequence_point_ids and point.id is None:
        assert point.reason is not None
        return _unknown(None, point.reason)
    conditional = metric_id.startswith("conditional.")
    if not point.shots:
        if not conditional or point.reason == "score_not_point":
            return None
        reason = point.contact_coverage_reason
        return _unknown(point.id, reason) if reason else _outside_condition(point, "no_qualifying_shot")
    eligible = []
    holds = []
    for shot in point.shots:
        hold = _shot_population(shot, subject, metric_id, filters, reading=reading)
        if hold is None:
            eligible.append(shot)
        else:
            holds.append(hold)
    decisions = tuple(item for hold in holds for item in hold.estimates)
    if not eligible:
        reasons = sorted(
            {sample.reason for sample in holds if sample.reason and not sample.excluded}
        )
        if reasons:
            if len(reasons) > 1 and point.selected is not None and (last := _last_contact(point)) is not None:
                last_hold: Sample = holds[point.shots.index(last)]
                assert point.id is not None
                return replace(last_hold, id=point.id, shots=(last.id,)).with_estimates(
                    *_shot_inputs(last, metric_id, filters), *last.attribution_inputs(subject.kind),
                    EstimatedInput("points", point.id, "selected_shot_id", "multiple_unresolved_shots",
                                   "last_annotated_contact", last.id),
                )
            return _unknown(
                point.id,
                reasons[0] if len(reasons) == 1 else "multiple_unresolved_shots",
            ).with_estimates(*decisions, *(
                item for shot, hold in zip(point.shots, holds, strict=True)
                if not hold.excluded for item in _shot_inputs(shot, metric_id, filters)
            ))
        if conditional and (reason := point.contact_coverage_reason) is not None:
            return _unknown(point.id, reason).with_estimates(*decisions)
        excluded = sorted({sample.reason for sample in holds if sample.reason})
        reason = excluded[0] if len(excluded) == 1 else "no_qualifying_shot"
        excluded_sample = _outside_condition(point, reason) if conditional else _excluded(point.id, reason)
        return excluded_sample.with_estimates(*decisions)
    assert point.id is not None
    estimated = tuple(
        item for shot in eligible
        for item in (*_shot_inputs(shot, metric_id, filters), *shot.attribution_inputs(subject.kind))
    ) + decisions
    refs = tuple(
        ref for shot in eligible for ref in _shot_population_gt(shot, metric_id, filters)
    )
    if metric_id == "shot.unreturned_point_count":
        if only_known(view.double_fault for view in point.local) is True:
            return _excluded(point.id, "double_fault")
        if not point.unreturned or point.unreturned_shot_id is None:
            return _unknown(point.id, "unreturned_shot_unknown").with_estimates(*estimated)
        credit = next(
            shot for shot in point.shots if shot.id == point.unreturned_shot_id
        )
        actor, _ = _shot_owner(credit, subject)
        if actor is None or credit.eligibility_reason is not None:
            return _unknown(point.id, "unreturned_attribution_unknown").with_estimates(*estimated)
        estimated += credit.attribution_inputs(subject.kind)
        player_inputs = credit.attribution_inputs("player")
        pair_inputs: tuple[EstimatedInput, ...] = credit.attribution_inputs("pair") if subject.kind == "pair" else ()
        if player_inputs or pair_inputs:
            # A held player can require both a hitter and a track lookup.
            # With an observed player, only the borrowed pair supplied credit.
            source = player_inputs[0] if player_inputs else pair_inputs[-1]
            estimated += (EstimatedInput(
                "ball_events", credit.id, f"unreturned/{subject.kind}", "unreturned_attribution_unknown",
                source.rule, actor,
            ),)
        refs = (*refs, *_shot_population_gt(credit, metric_id, filters))
        if point.terminal_from_gt:
            refs = (*refs, *point.outcome_gt)
        return _with_legal_serve_gt(
            _result(
                point.id,
                actor == subject.id,
                estimates=estimated,
                shots=tuple(sorted({credit.id, *(shot.id for shot in eligible)})),
            ),
            refs,
            (legal_serve_gt_ref(view.attempt) for view in credit.views if view.excluded is None and view.context_hold is None),
        )
    def side(shot: Contact) -> Side | None:
        if point.sequence is not None and subject.kind != "team":
            pair = only_known(
                view.attribution.pair for view in shot.views if view.excluded is None
            )
            return point.pairs.get(pair) if pair is not None else None
        return _shot_owner(shot, subject)[1]

    sides = {side(shot) for shot in eligible} - {None}
    if len(sides) != 1:
        reason = "winner_unknown" if point.winner is None else "shot_scoring_team_unknown"
        return _unknown(point.id, reason).with_estimates(*estimated)
    credited = next(iter(sides))
    for shot in eligible:
        team_inputs = shot.attribution_inputs("team")
        if point.sequence is not None and subject.kind != "team":
            team_inputs = (*shot.attribution_inputs("pair"), *point.pair_team_inputs)
        if team_inputs and side(shot) == credited:
            estimated += team_inputs
            if any(item.reason == "no_confirmed_scoring_anchor" for item in team_inputs):
                estimated += (EstimatedInput(
                    "ball_events", shot.id, "shot_scoring_team", "shot_scoring_team_unknown",
                    "first_serving_pair_is_a", credited,
                ),)
    if point.winner is None:
        if point.sequence is not None:
            return Sample(
                point.id, shots=tuple(shot.id for shot in eligible), estimates=estimated,
                route=ConfirmationRoute.RULE_WINNER,
                excluded=True, reason=OUTCOME_DEPENDENT_CONFIRMATION,
            )
        return _unknown(point.id, "winner_unknown").with_estimates(*estimated)
    sources = tuple(
        sorted({
            source for shot in eligible if side(shot) == credited
            for source in _ledger_bin_sources(shot, filters, reading)
        })
    ) if reading is not None and reading.practical else ()
    return _with_outcome_gt(
        _result(
            point.id,
            point.winner == credited,
            estimates=estimated,
            shots=tuple(
                shot.id for shot in eligible if side(shot) == credited
            ),
            route=ConfirmationRoute.RULE_WINNER if point.inferred else None,
            practical_sources=sources,
        ),
        refs,
        used=bool(refs),
    )


def _outside_condition(point: CanonicalPoint, reason: str) -> Sample:
    # An independently covered view already proves absence in an overlapping clip.
    covered = [view for view in point.local if view.contact_coverage_reason is None]
    inputs = min((view.coverage_estimates for view in covered), key=len, default=())
    return _excluded(point.id, reason).with_estimates(*inputs, *point.path_estimates("bounds"))


def _filters(
    definition: MetricDefinition, contacts: tuple[Contact, ...]
) -> Iterable[dict[str, Any]]:
    metric_id = definition.metric_id
    if metric_id in SERVE_METRIC_AXES:
        yield from ({"bins": bins} for bins in serve_metric_bins(metric_id))
    elif metric_id in SHOT_ANALYSIS_METRICS:
        yield from ({"bins": bins} for bins in shot_conditions())
    elif metric_id == "point.terminal_cause_count":
        yield from ({"terminal_cause": cause} for cause in CAUSES)
    elif metric_id == "shot.type_share":
        yield from ({"shot_subtype": subtype} for subtype in SHOT_SUBTYPES)
    elif definition.bin_axes:
        bins: dict[str, set[str]] = defaultdict(set)
        bins.update(
            {
                "shot_role": set(SHOT_ROLES),
                "shot_subtype": set(SHOT_SUBTYPES),
                "landing_lane": set(LANES),
                "landing_depth": set(DEPTH_BINS),
            }
        )
        for shot in contacts:
            actual = _shot_bins(shot)
            if metric_id.startswith("conditional.landing_"):
                actual = shot.nominal_landing_bins | actual
                if shot.landing_geometry is not None:
                    for axis, key in shot.landing_geometry["bins_json"].items():
                        if axis in _LANDING_AXES:
                            bins[axis].add(key)
            for axis, key in actual.items():
                bins[axis].add(key)
            if shot.geometry:
                bins["contact_height"].update(
                    shot.geometry["quality_json"].get(
                        "contact_height_bin_candidates", ()
                    )
                )
        for axis in definition.bin_axes:
            for bin_id in sorted(bins.get(axis, ())):
                condition = {"bins": {axis: bin_id}}
                if metric_id == "conditional.shot_error_rate":
                    for role in (*SHOT_ROLES, "non_serve"):
                        yield {**condition, "shot_role": role}
                elif metric_id in _LANDING_CALL_METRICS:
                    yield condition
                    for result in OUT_CAUSES:
                        yield {**condition, "landing_result": result}
                else:
                    yield condition
    else:
        yield {}


_SHOT_POINT_METRICS = {
    "conditional.point_win_rate",
    "conditional.landing_point_win_rate",
    "shot.unreturned_point_count",
}


def aggregate_statistics(
    tables: Tables, *, generation: str, input_policy: InputPolicy | None = None,
    ledger: FactLedger | None = None,
    fact_policy: FactPolicy | None = None,
    practical: StatisticsInput | None = None,
) -> tuple[StatisticsInput, list[Cell]]:
    if fact_policy is not None and ledger is None:
        raise ValueError("A fact policy requires the scope's fact ledger")
    if practical is not None and fact_policy is not None:
        raise ValueError("Use the fact policy or the bound practical input")
    data = statistics_input(tables, input_policy=input_policy, ledger=ledger)
    if practical is not None and practical.best_estimate != data.best_estimate:
        raise ValueError("Statistics readings disagree on estimation mode")
    if (
        data.best_estimate and practical is not None
        and practical.reading is not None and practical.reading.policy is not None
    ):
        raise ValueError("Choose best estimates or a fact policy")
    if practical is None and ledger is not None:
        practical = practical_input(tables, ledger, input_policy, fact_policy)
    mode = input_policy.mode if input_policy is not None else "gt"
    scope: dict[str, Any] = {"generation": generation}
    outcome_gt = input_policy.outcome_gt if input_policy is not None else None
    if input_policy is not None:
        scope.update(mode=mode, input_policy=input_policy.to_record())
    if mode == ANNOTATED_SEQUENCE:
        runs = tables.get("ingest_runs", ())
        comparison = runs[0]["summary_json"].get("comparison_estimator") if runs else None
        if comparison is not None:
            scope["comparison_estimator"] = comparison
    return data, aggregate_cells(
        tables, data, scope=scope, reference=mode in ("auto", ANNOTATED_SEQUENCE),
        reference_below_high=outcome_gt is not None and outcome_gt.reference_below_high,
        practical=practical,
    )


def _position_sample(row: Row, zone: PositionZone) -> Sample:
    sample = (
        _unknown(row["id"], row["zone_missing_reason"])
        if row["zone"] is None else _result(row["id"], row["zone"] == zone)
    )
    return sample.with_estimates(*row.get("position_estimates", ()))


def _position_samples(
    moments: Iterable[list[Row]], side: Side, winner: Side, zone: PositionZone,
) -> Iterable[Sample]:
    for moment in moments:
        if moment[0]["winner_side"] != winner:
            continue
        players = [row for row in moment if row["side"] == side]
        if len(players) > 2:
            raise ValueError("Positioning moment has more than two players on one side")
        for row in players:
            yield _position_sample(row, zone)
        for _ in range(2 - len(players)):
            yield _unknown(None, "player_side_unresolved")


def _player_position_samples(
    moments: Iterable[list[Row]], player: str, outcome: PositionOutcome, zone: PositionZone,
) -> Iterable[Sample]:
    for moment in moments:
        winner = moment[0]["winner_side"]
        if winner is None:
            continue
        side = winner if outcome == "won" else other_side(winner)
        side_has_room = sum(row["side"] == side for row in moment) < 2
        possible_slots = [row for row in moment if row["side"] == side or (row["side"] is None and side_has_room)]
        selected = next((row for row in moment if row["player_id"] == player), None)
        if selected is None:
            if any(row["player_id"] is None for row in possible_slots):
                yield _unknown(None, "position_player_unresolved")
        elif selected["outcome"] is None and selected in possible_slots:
            yield _unknown(selected["id"], selected["outcome_missing_reason"])
        elif selected["outcome"] == outcome:
            yield _position_sample(selected, zone)


def _inactive_position_inputs(
    row: Row, inactive_contacts: Mapping[tuple[int, str], EstimatedInput],
) -> list[EstimatedInput]:
    """A reviewed end depends on both its annotation and the deciding shot."""
    end = (row.get("estimation_support") or {}).get("point_end")
    source = end if end is not None else row["evidence_json"]
    return [
        inactive_contacts[row["clip_id"], event_id]
        for event_id in (source["source_event_id"], source.get("deciding_source_event_id"))
        if event_id is not None and (row["clip_id"], event_id) in inactive_contacts
    ]


def _position_population(
    rows: list[Row], players: tuple[str, ...], *, best: bool,
    inactive_contacts: Mapping[tuple[int, str], EstimatedInput] | None,
) -> tuple[list[list[Row]], dict[Side, list[EstimatedInput]], dict[str, list[EstimatedInput]]]:
    """Decide which moments contribute before projecting outcomes and zones."""
    grouped: dict[tuple[int, int | None, int | None], list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["clip_id"], row["point_id"], row["event_id"]].append(row)

    moments: list[list[Row]] = []
    by_winner: dict[Side, list[EstimatedInput]] = defaultdict(list)
    memberships: dict[str, list[EstimatedInput]] = defaultdict(list)
    for moment in grouped.values():
        if len(moment) != 4 or len({row["winner_side"] for row in moment}) != 1:
            raise ValueError("Positioning requires four rows with the same winner per moment")
        first = moment[0]
        winner = first["winner_side"]
        if best and winner is not None and inactive_contacts:
            outside = _inactive_position_inputs(first, inactive_contacts)
            if outside:
                by_winner[winner].extend(outside)
                roster = {row["player_id"] for row in moment}
                for player in players:
                    if first["phase"] == "point_end" or None in roster or player in roster:
                        memberships[player].extend(outside)
                if first["phase"] == "point_end":
                    # A confirmed point still has two candidate slots per side.
                    # No player can be identified from the inactive observation.
                    moments.append([{**row, "side": None, "player_id": None, "outcome": None} for row in moment])
                continue

        if best and winner is not None:
            moment = [estimated_position(row) for row in moment]
            # An estimated end determines the entire roster, including players
            # absent from this point and both possible outcomes.
            if end := moment[0].get("end_estimate"):
                by_winner[winner].append(end)
                for player in players:
                    memberships[player].append(end)
            for row in moment:
                if row["player_id"] is not None:
                    memberships[row["player_id"]].extend(row.get("membership_estimates", ()))
        known = [row["player_id"] for row in moment if row["player_id"] is not None]
        if len(known) != len(set(known)):
            raise ValueError("A player has multiple positions in one moment")
        moments.append(moment)
    return moments, by_winner, memberships


def _position_cells(
    rows: list[Row], scope: Row, players: tuple[str, ...],
    *, inactive_contacts: Mapping[tuple[int, str], EstimatedInput] | None = None,
) -> Iterable[Cell]:
    definition = METRIC_DEFINITIONS[POSITION_METRIC]
    best = scope.get("input_policy", {}).get("best_estimate", False)
    by_phase = group_rows(rows, "phase")
    for phase in get_args(PositionPhase):
        moments, by_winner, memberships = _position_population(
            by_phase.get(phase, []), players, best=best, inactive_contacts=inactive_contacts,
        )
        for side in get_args(Side):
            for outcome in get_args(PositionOutcome):
                winner = side if outcome == "won" else other_side(side)
                for zone in get_args(PositionZone):
                    yield _cell(
                        definition,
                        Subject("team", side),
                        _position_samples(moments, side, winner, zone),
                        {**scope, "phase": phase, "outcome": outcome, "zone": zone},
                        reference=True,
                        population_estimates=by_winner[winner],
                    )
        for player in players:
            for outcome in get_args(PositionOutcome):
                for zone in get_args(PositionZone):
                    yield _cell(
                        definition,
                        Subject("player", player),
                        _player_position_samples(moments, player, outcome, zone),
                        {**scope, "phase": phase, "outcome": outcome, "zone": zone},
                        reference=True,
                        population_estimates=memberships[player],
                    )


class PracticalPopulation:
    """Metric populations evaluated from the scope's single practical reading."""

    def __init__(
        self, tables: Tables, data: StatisticsInput, *, sequence: bool,
        clip_subset: frozenset[int] | None, reference_below_high: bool,
    ) -> None:
        reading = data.reading
        if reading is None or not reading.practical:
            raise ValueError("Practical statistics require admitted ledger facts")
        self.reading = reading
        self.reference_below_high = reference_below_high
        match = tables["match_contexts"][0]
        self.games, self.opportunities = score_populations(data.points, match)
        self.score_points = {point.id: point for point in data.points if point.id is not None}
        if clip_subset is not None:
            data = _statistics_subset(tables, data, clip_subset)
        self.data = data
        self.points = {point.id: point for point in data.points if point.id is not None}
        if clip_subset is not None:
            self.games = [game for game in self.games if game.point_ids and all(key in self.points for key in game.point_ids)]
        self.pair_points = tuple(pair_point(point, reading) for point in data.points) if sequence else data.points
        self.serves = tuple(observe_serves(tables, data))
        held_clips = {point.clip_id for point in data.points if point.sequence_point_ids and point.id is None}
        self.orphans = tuple(point for point in data.orphan_shot_groups if point.clip_id not in held_clips)

    def samples(self, definition: MetricDefinition, subject: Subject, filters: Row) -> Iterable[Sample]:
        metric = definition.metric_id
        if definition.unit == "shot_attempt":
            yield from (_shot_sample(metric, subject, shot, filters, reading=self.reading) for shot in self.data.contacts)
            return
        if metric in SERVE_METRIC_AXES:
            for serve in self.serves:
                yield _serve_analysis_sample(metric, subject, serve, filters["bins"], practical=True)
            return
        if definition.unit == "game":
            for game in self.games:
                yield self._score_sources(_game_sample(
                    metric, subject, game, self.points, best_estimate=self.data.best_estimate,
                ))
            return
        points = (
            self.data.points if subject.kind == "team" or (
                subject.kind == "player" and metric in _PLAYER_LOSS_METRICS
            ) else self.pair_points
        )
        if metric in _SHOT_POINT_METRICS:
            points = (*points, *self.orphans)
        for point in points:
            if metric in _SHOT_POINT_METRICS:
                sample = _shot_point_sample(metric, subject, point, filters, reading=self.reading)
            elif definition.unit == "serve_attempt":
                sample = _return_sample(subject, point)
            else:
                sample = _point_result(
                    metric, subject, point, filters, self.opportunities,
                    reference_below_high=self.reference_below_high, practical=True,
                    best_estimate=self.data.best_estimate,
                )
            if sample is not None:
                sample = self._point_sources(sample, point, metric)
                yield self._score_sources(sample) if metric.startswith("score.") else sample

    def _score_sources(self, sample: Sample) -> Sample:
        """Include predictions that establish the complete game supporting a sample."""
        if sample.numerator_ids is None:
            return sample
        facts = (
            self.reading.by_id[fact_id]
            for point_id in sample.points
            for view in self.score_points[point_id].local
            for fact_id in view.row.get("ledger_fact_ids", ())
        )
        sources = self.reading.sources(
            fact for fact in facts
            if fact.decision == Decision.HELD and fact.kind in _SCORE_SUPPORT_KINDS
        )
        return replace(sample, practical_sources=(*sample.practical_sources, *sources))

    def _point_sources(self, sample: Sample, point: CanonicalPoint, metric: str) -> Sample:
        if sample.numerator_ids is None:
            return sample
        kinds: set[FactKind] = set()
        if _point_role(metric) is not None or metric in SERVE_METRIC_AXES or metric.startswith("score."):
            kinds.update((FactKind.POINT_SERVER_TEAM, FactKind.POINT_SERVER_PAIR))
        if metric in _PRACTICAL_WINNER_METRICS:
            kinds.update((FactKind.POINT_WINNER, FactKind.POINT_WINNER_PAIR))
        if metric in _PLAYER_LOSS_METRICS or metric == "point.terminal_cause_count":
            kinds.add(FactKind.TERMINAL_CAUSE)
        sources = self.reading.sources(
            self.reading.by_id[fact_id] for view in point.local for fact_id in view.row.get("ledger_fact_ids", ())
            if self.reading.by_id[fact_id].kind in kinds
        )
        attempt_sources = {
            source for attempt in point.attempts if attempt["id"] in sample.attempts
            for source in attempt.get("practical_sources", ())
        }
        return replace(sample, practical_sources=(*sample.practical_sources, *sources, *sorted(attempt_sources)))


def _statistics_subset(tables: Tables, data: StatisticsInput, clip_subset: frozenset[int]) -> StatisticsInput:
    all_clips = {clip["id"] for clip in tables["clips"]}
    if not clip_subset or not clip_subset <= all_clips:
        raise ValueError("Statistics require a non-empty subset of ingest clips")
    for point in data.points:
        origins = {view.row["clip_id"] for view in point.local}
        if origins & clip_subset and origins - clip_subset:
            raise ValueError("A canonical point spans the statistics subset boundary")
    return replace(
        data,
        points=tuple(point for point in data.points if point.clip_id in clip_subset),
        contacts=tuple(shot for shot in data.contacts if shot.views[0].event["clip_id"] in clip_subset),
        orphan_shot_groups=tuple(point for point in data.orphan_shot_groups if point.clip_id in clip_subset),
    )


def aggregate_cells(
    tables: Tables, data: StatisticsInput, *, scope: Row, reference: bool,
    inferred_point_reference: bool = False,
    reference_below_high: bool = False,
    clip_subset: frozenset[int] | None = None,
    practical: StatisticsInput | None = None,
) -> list[Cell]:
    """Evaluate cells, computing score context before any clip selection."""
    spatial_bin_version = geometry_bin_version(tables.get("shot_geometry_features", ()))
    sequence = scope.get("mode") == ANNOTATED_SEQUENCE
    if sequence and clip_subset is not None:
        comparison = scope.get("comparison_estimator")
        if comparison is None or comparison != tables["ingest_runs"][0]["summary_json"].get(
            "comparison_estimator"
        ):
            raise ValueError("Annotated sequence statistics require the whole match")
    auto_identity = any(
        row.get("evidence_json", {}).get("source") == "auto_link" for row in tables["player_identity_maps"]
    )
    predicted_events = any(row.get("event_source", "annotation") != "annotation" for row in tables["ball_events"])
    match = tables["match_contexts"][0]
    runs = tables.get("ingest_runs", ())
    config = runs[0]["summary_json"].get(SCORE_EVIDENCE, {}) if runs else {}
    sequence_population = None
    if sequence or scope.get("mode") == REVIEWED_SEQUENCE:
        rules = match_scoring_rules(match)
        if rules is None:
            raise ValueError("Annotated sequence statistics require valid scoring rules")
        if sequence:
            sequence_population = SequenceRatePopulation(
                tables, data.points, rules, clip_subset=clip_subset,
                inactive_contacts=data.inactive_contacts, path=data.sequence_path,
                best_estimate=data.best_estimate,
            )
    candidate_population = None
    if config.get("estimator_version") == AUTO_SCORE_VERSION:
        rules = match_scoring_rules(match)
        if rules is None:
            raise ValueError("Candidate score statistics require valid scoring rules")
        candidate_population = score_candidate_population(data.points, rules, best_estimate=data.best_estimate)
    games, opportunities = (
        score_populations(data.points, match)
        if candidate_population is None and sequence_population is None else ([], {})
    )
    if clip_subset is not None:
        data = _statistics_subset(tables, data, clip_subset)
    points = {point.id: point for point in data.points if point.id is not None}
    pair_points = tuple(pair_point(point, data.reading) for point in data.points) if sequence else data.points
    held_clips = {point.clip_id for point in data.points if point.sequence_point_ids and point.id is None}
    orphan_groups = tuple(point for point in data.orphan_shot_groups if point.clip_id not in held_clips)
    if clip_subset is not None:
        games = [
            game for game in games
            if game.point_ids and all(key in points for key in game.point_ids)
        ]
    subjects = (
        Subject("team", "A"),
        Subject("team", "B"),
        *(Subject("pair", pair) for pair in data.pairs),
        *(Subject("player", player) for player in data.players),
    )
    predicted_coverage = _predicted_coverage(tables, clip_subset)
    reading = data.reading
    serves = tuple(observe_serves(tables, data))
    practical_population = (
        PracticalPopulation(tables, practical, sequence=sequence, clip_subset=clip_subset,
                            reference_below_high=reference_below_high)
        if practical is not None else None
    )
    cells: list[Cell] = []
    for definition in METRIC_DEFINITIONS.values():
        metric_id = definition.metric_id
        if metric_id == POSITION_METRIC:
            rows = [
                row for row in tables.get(POSITION_TABLE, ())
                if clip_subset is None or row["clip_id"] in clip_subset
            ]
            if rows and scope.get("mode") == REVIEWED_SEQUENCE:
                cells.extend(_position_cells(rows, scope, data.players, inactive_contacts=data.inactive_contacts))
            continue
        if metric_id.startswith("rally."):
            for point_id, point in points.items():
                cells.append(
                    _cell(
                        definition,
                        Subject("point", str(point_id)),
                        [_trace_sequence(_rally_sample(metric_id, point), point, metric_id)],
                        scope,
                        reference=reference or (inferred_point_reference and point.inferred),
                        reference_below_high=reference_below_high,
                    )
                )
            continue
        uses_attribution = (
            definition.unit in ("shot_attempt", "serve_attempt")
            or metric_id.startswith("conditional.")
            or metric_id == "shot.unreturned_point_count"
        )
        reference_inputs = (
            reference or metric_id in SERVE_METRIC_AXES or metric_id == "conditional.landing_geometry_out_rate"
            or ((auto_identity or predicted_events) and uses_attribution)
            or (inferred_point_reference and definition.unit in ("point", "serve_attempt", "game"))
        )
        for filters in _filters(definition, data.contacts):
            for subject in subjects:
                if subject.kind not in definition.subject_types:
                    continue
                samples: Iterable[Sample]
                subject_points = (
                    data.points
                    if subject.kind == "team" or (
                        subject.kind == "player" and metric_id in _PLAYER_LOSS_METRICS
                    )
                    else pair_points
                )
                if sequence_population is not None and metric_id in SCORE_METRICS:
                    sequence_units: Iterable[tuple[CanonicalPoint, RateUnit]] = sequence_population.units(
                        metric_id, subject.kind, subject.id,
                    )
                    samples = (
                        _trace_sequence(_candidate_sample(unit, game=definition.unit == "game"), point, metric_id)
                        for point, unit in sequence_units
                    )
                elif sequence_population is not None and (route := SEQUENCE_SERVICE_RATE_ROUTES.get(metric_id)) is not None:
                    samples = (
                        _trace_sequence(_candidate_sample(unit, game=False, route=route), point, metric_id)
                        for point, unit in sequence_population.service_units(metric_id, subject.kind, subject.id)
                    )
                elif candidate_population is not None and metric_id in SCORE_METRICS:
                    is_game = definition.unit == "game"
                    units: Iterable[RateUnit] = candidate_population.units(metric_id, subject.kind, subject.id)
                    if clip_subset is not None:
                        if is_game:
                            units = (
                                unit for unit in units
                                if unit.point_ids and all(key in points for key in unit.point_ids)
                            )
                        else:
                            units = (unit for unit in units if unit.point_id in points)
                    samples = (_candidate_sample(unit, game=is_game) for unit in units)
                elif definition.unit == "shot_attempt":
                    samples = (
                        _shot_sample(metric_id, subject, shot, filters, reading=reading)
                        for shot in data.contacts
                    )
                elif definition.unit == "game":
                    samples = (
                        _game_sample(metric_id, subject, game, points, best_estimate=data.best_estimate)
                        for game in games
                    )
                elif metric_id in SERVE_METRIC_AXES:
                    samples = (
                        _serve_analysis_sample(metric_id, subject, serve, filters["bins"])
                        for serve in serves
                    )
                elif definition.unit == "serve_attempt":
                    samples = (
                        _trace_sequence(
                            _point_identity(_return_sample(subject, point), subject, point, metric_id), point, metric_id,
                        )
                        for point in subject_points
                    )
                elif metric_id in _SHOT_POINT_METRICS:
                    samples = (
                        _trace_sequence(sample, point, metric_id)
                        for point in (*subject_points, *orphan_groups)
                        if (
                            sample := _shot_point_sample(
                                metric_id, subject, point, filters
                            )
                        )
                        is not None
                    )
                else:
                    samples = (
                        _trace_sequence(_point_identity(_point_result(
                            metric_id, subject, point, filters, opportunities,
                            reference_below_high=reference_below_high,
                            best_estimate=data.best_estimate,
                        ), subject, point, metric_id), point, metric_id)
                        for point in subject_points
                    )
                cells.append(
                    _cell(
                        definition,
                        subject,
                        samples,
                        {**filters, **scope},
                        reference=reference_inputs or (auto_identity and subject.kind in ("pair", "player")),
                        reference_below_high=reference_below_high,
                        predicted_contact_coverage=(
                            predicted_coverage if metric_id in PREDICTED_CONTACT_POLICIES else None
                        ),
                        practical_samples=(practical_population.samples(definition, subject, filters)
                                           if practical_population is not None else None),
                        spatial_bin_version=spatial_bin_version,
                    )
                )
    return cells


def _trace_sequence(sample: Sample, point: CanonicalPoint, metric: str) -> Sample:
    evidence = point.sequence_point_ids
    reviewed = any(view.reviewed_play is not None for view in point.local)
    if point.selected is not None or reviewed:
        play = [metric]
        if metric == "point.terminal_cause_count" and sample.reason != "point_won":
            play.append("terminal_cause")
        elif metric.startswith("serve.ace"):
            play.extend(("double_fault", "ace"))
        elif metric.startswith("serve.double_fault"):
            play.append("double_fault")
        elif metric == "return.in_play_rate":
            play.extend(("double_fault", "legal", "return"))
        elif metric == "shot.unreturned_point_count":
            play.extend(("double_fault", "unreturned"))
        elif metric.startswith("rally."):
            play.append("double_fault")
        if reviewed and "double_fault" in play:
            play.append("terminal_cause")
        if sample.reason not in ("other_point_role", "other_player"):
            sample = sample.with_estimates(*(
                item for view in point.local for name in play for item in view.play_inputs.get(name, ())
            ))
    if point.path_inputs:
        fields: list[str] = []
        if metric in ("conditional.point_win_rate", "conditional.landing_point_win_rate"):
            fields.append("outside_shots")
        if metric.startswith(("game.", "score.")):
            fields.extend(("server_team", "score_before"))
        if metric.startswith(("serve.", "return.")):
            fields.append("server_team")
        if metric in _REVIEWED_WINNER_METRICS and (
            not sample.excluded or sample.reason in ("point_won", "other_player", OUTCOME_DEPENDENT_CONFIRMATION)
        ):
            fields.append("winner_team")
            if point.selected is not None and point.path_inputs.get("winner_team") is not None:
                fields.append("server_team")
        if metric == "point.terminal_cause_count" and not sample.excluded:
            fields.append("terminal_cause")
        if metric.startswith("rally."):
            fields.extend(("bounds", "terminal_cause"))
        if (metric.startswith(("serve.ace", "serve.double_fault")) or metric in (
            "return.in_play_rate", "shot.unreturned_point_count",
        )) and sample.reason not in ("other_point_role", "other_player"):
            fields.append("terminal_cause")
        sample = sample.with_estimates(*point.path_estimates(*fields))
        server = point.path_inputs.get("server_team")
        if "server_team" in fields and server is not None and server.table == "ball_events":
            kind = "pair" if server.field == "server_pair" else "team"
            for shot in point.shots:
                if any(view.id == server.row_id for view in shot.views):
                    sample = sample.with_estimates(*shot.estimates, *shot.attribution_inputs(kind))
    if sample.shots:
        sample = sample.with_estimates(*(
            item for shot in point.shots if shot.id in sample.shots for item in shot.estimates
        ))
    return replace(sample, sequence_points=evidence) if evidence else sample


def _predicted_coverage(
    tables: Tables,
    clip_subset: frozenset[int] | None = None,
) -> dict[str, Any] | None:
    streams = [
        row for row in tables.get("event_streams", ())
        if row["source_kind"] in ("rule", "model")
        and (clip_subset is None or row["clip_id"] in clip_subset)
    ]
    if not streams:
        return None
    return {
        "source": streams[0]["source_kind"],
        "event_stream_ids": sorted(row["id"] for row in streams),
        "clips_by_status": dict(sorted(Counter(row["status"] for row in streams).items())),
        "covered_frames": sum(
            end - start for row in streams for start, end in row["coverage"]
        ),
        "total_frames": sum(
            clip["num_frames"] for clip in tables["clips"]
            if clip_subset is None or clip["id"] in clip_subset
        ),
    }
