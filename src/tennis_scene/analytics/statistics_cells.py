"""Evaluate one metric cell from the samples of its population."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from itertools import chain
from math import fsum
from typing import Any

from src.tennis_scene.analytics.facts.metric_evidence import (
    PRACTICAL_VERSION,
    PracticalEstimate,
    PracticalSource,
    practical_value,
)
from src.tennis_scene.analytics.geometry import BIN_VERSION, contact_zone_version
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    MATCH_SEQUENCE_SOURCE,
    REVIEWED_SEQUENCE,
    SCORE_METRICS,
    EstimateKind,
    MetricDefinition,
    MetricRecord,
    SourceId,
    metric_status,
    rate_bounds,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    ZONE_VERSION,
)
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_ANALYSIS_VERSION,
    SERVE_METRIC_AXES,
)
from src.tennis_scene.analytics.shot_analysis import SHOT_ANALYSIS_METRICS
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    OUTCOME_DEPENDENT_CONFIRMATION,
    OUTCOME_DEPENDENT_EXCLUSIONS,
    PREDICTED_CONTACT_POLICIES,
    SCORE_CANDIDATE_OUTCOMES,
    ConfirmationPolicy,
)
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    estimate_records,
)
from src.tennis_scene.analytics.statistics_samples import (
    NUMBERED_POINT_METRICS,
    Sample,
    Subject,
)

REVIEWED_WINNER_METRICS = SCORE_METRICS | {
    POSITION_METRIC,
    "point.win_rate", "serve.point_win_rate", "return.point_win_rate",
    "serve.first_point_win_rate", "serve.second_point_win_rate",
    "conditional.point_win_rate", "conditional.landing_point_win_rate",
    "point.terminal_cause_count", "point.forced_error_count", "point.unforced_error_count",
}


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


def evaluate_cell(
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
        or (filters.get("mode") == REVIEWED_SEQUENCE and definition.metric_id in REVIEWED_WINNER_METRICS)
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
    if definition.metric_id in NUMBERED_POINT_METRICS or (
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
