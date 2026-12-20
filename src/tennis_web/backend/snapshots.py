"""Read a single saved statistics generation and present its metric cells."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sqlalchemy import ColumnElement, Connection, select

from src.tennis_scene.analytics.db.models import MetricSnapshot
from src.tennis_scene.analytics.db.statistics import saved_fact_policy
from src.tennis_scene.analytics.facts.metric_evidence import PracticalEstimate
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.input_policy import InputPolicy, snapshot_policy
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS, MetricRecord
from src.tennis_scene.analytics.positioning_contract import POSITION_METRIC
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_MEAN_SPEED,
    SERVE_METRIC_AXES,
    serve_condition_key,
)
from src.tennis_scene.analytics.shot_analysis import (
    SHOT_ANALYSIS_METRICS,
    SHOT_MEASUREMENT_UNITS,
    shot_condition_key,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_EXCLUSIONS,
)
from src.tennis_web.backend.schemas import (
    ConfirmedValue,
    EstimatedInputGroup,
    EstimationMode,
    IntervalValue,
    MetricCell,
    MetricDefinition,
    MetricEvidence,
    MetricScope,
    MetricValue,
    ReferenceValue,
    StrictMetricValue,
    UnavailableValue,
)
from src.utils.tennis_scoring import Side, require_side

_PROVENANCE_FILTERS = frozenset(
    {
        "confirmation_evidence",
        "generation",
        "input_policy",
        "mode",
        "comparison_estimator",
        "fact_policy_sha256",
        "fact_policy",
    }
)
_GROUPS: dict[str, Literal["scoring", "serve", "return", "rally"]] = {
    "point": "scoring",
    "game": "scoring",
    "score": "scoring",
    "serve": "serve",
    "return": "return",
    "rally": "rally",
    "shot": "rally",
    "conditional": "rally",
    "position": "rally",
}


@dataclass(frozen=True)
class SavedGeneration:
    id: str
    generated_at: datetime
    policy: InputPolicy
    comparison_estimator: str | None
    snapshots: list[Row]
    fact_policy: FactPolicy | None = None
    best_estimate_available: bool = False


def _best_estimate() -> ColumnElement[bool]:
    table = MetricSnapshot.__table__
    predicate: ColumnElement[bool] = table.c.filters["input_policy"]["best_estimate"].astext.is_not_distinct_from(
        "true"
    )
    return predicate


def strict_snapshot() -> ColumnElement[bool]:
    """Publication and list revisions use strict snapshots, including pre-v20 rows."""
    predicate: ColumnElement[bool] = MetricSnapshot.archived.is_(False) & ~_best_estimate()
    return predicate


def read_generation(
    connection: Connection, match: Row, estimation_mode: EstimationMode = EstimationMode.STRICT,
) -> SavedGeneration:
    """Select the newest generation within the reading. Offline readers default to strict."""
    table = MetricSnapshot.__table__
    generation = table.c.filters["generation"].astext
    scope = (
        table.c.match_context_id == match["id"],
        table.c.owner_team_id == match["owner_team_id"],
        table.c.archived.is_(False),
    )
    match_id = match["id"]
    candidates = (
        select(table.c.filters, table.c.created_at)
        .where(*scope)
        .order_by(table.c.id.desc())
        .limit(1)
    )
    best = connection.execute(candidates.where(_best_estimate())).one_or_none()
    latest = (
        best if estimation_mode == EstimationMode.BEST_ESTIMATE and best is not None
        else connection.execute(candidates.where(~_best_estimate())).one()
    )
    generation_id = latest.filters.get("generation")
    if not isinstance(generation_id, str) or not re.fullmatch(
        r"[0-9a-f]{64}", generation_id
    ):
        raise ValueError(f"Match {match_id} has an invalid statistics generation ID")
    policy = snapshot_policy(latest.filters)
    comparison = latest.filters.get("comparison_estimator")
    fact_policy_digest = latest.filters.get("fact_policy_sha256")
    rows = [
        dict(row)
        for row in connection.execute(
            select(table)
            .where(*scope, generation == generation_id)
            .order_by(table.c.id)
        ).mappings()
    ]
    for row in rows:
        filters = row["filters"]
        if (
            filters.get("comparison_estimator") != comparison
            or snapshot_policy(filters) != policy
            or filters.get("fact_policy_sha256") != fact_policy_digest
        ):
            raise ValueError(
                f"Match {match_id} has inconsistent statistics generation provenance"
            )
    fact_policy = saved_fact_policy(fact_policy_digest, (
        row["filters"]["fact_policy"] for row in rows if "fact_policy" in row["filters"]
    ))
    return SavedGeneration(
        generation_id, latest.created_at, policy, comparison, rows, fact_policy,
        best_estimate_available=best is not None,
    )


def _estimated_inputs(confirmation: Row, policy: InputPolicy) -> tuple[int, list[EstimatedInputGroup] | None]:
    # Only legacy strict cells predate the input provenance fields.
    if not policy.best_estimate and confirmation.keys().isdisjoint(
        {"estimation_mode", "estimated_input_count", "estimated_inputs"}
    ):
        return 0, None
    count = confirmation.get("estimated_input_count")
    estimates = confirmation.get("estimated_inputs")
    if (
        confirmation.get("estimation_mode") != policy.estimation_mode
        or type(count) is not int
        or not isinstance(estimates, list)
        or count != len(estimates)
        or (count and not policy.best_estimate)
    ):
        raise ValueError("Inconsistent saved estimated inputs for the statistics reading")
    if not policy.best_estimate:
        return 0, None

    # The writer stores exactly one record per (table, row_id, field). Reject
    # duplicates before grouping so a repeated input cannot inflate the count.
    seen: set[tuple[str, int, str]] = set()
    groups: Counter[tuple[str, str, str]] = Counter()
    for item in estimates:
        if (
            not isinstance(item, dict)
            or type(item.get("row_id")) is not int
            or item.get("value") is None
            or any(not isinstance(item.get(key), str) or not item[key].strip()
                   for key in ("table", "field", "rule", "reason"))
        ):
            raise ValueError("Invalid record in saved estimated inputs")
        key = (item["table"], item["row_id"], item["field"])
        if key in seen:
            raise ValueError("Duplicate field in saved estimated inputs")
        seen.add(key)
        groups[item["rule"], item["reason"], item["table"]] += 1
    return count, [
        EstimatedInputGroup(rule=rule, reason=reason, table=table, count=size)
        for (rule, reason, table), size in sorted(groups.items())
    ]


def metric_value(snapshot: Row, unknown_by_reason: dict[str, int]) -> StrictMetricValue:
    """Map coverage and estimate kind without deriving a value from the counts."""
    status = snapshot["status"]
    estimate = snapshot["estimate_kind"]
    denominator = snapshot["denominator"]
    unresolved = snapshot["unknown_count"] + sum(
        count
        for reason, count in snapshot["excluded_by_reason"].items()
        if reason in OUTCOME_DEPENDENT_EXCLUSIONS
    )
    value = snapshot["value"]
    low, high = snapshot["lower_bound"], snapshot["upper_bound"]
    if status not in ("complete", "partial", "unavailable"):
        raise ValueError(f"Unsupported metric coverage status {status!r}")
    if estimate == "bounds" and value is None and low is not None and high is not None:
        return IntervalValue(
            low=low,
            high=high,
            reference=None,
            denominator=denominator,
            unresolved=unresolved,
        )
    if low is None and high is None:
        if status == "unavailable" and estimate == "unavailable" and value is None:
            reasons = unknown_by_reason.keys() | snapshot["excluded_by_reason"].keys()
            reason = (
                ", ".join(sorted(reasons)) if reasons else "no_resolved_observations"
            )
            return UnavailableValue(reason=reason)
        if (
            status in ("complete", "partial")
            and estimate in ("exact", "reference")
            and value is not None
        ):
            numerator = snapshot["numerator"]
            if status == "complete" and estimate == "exact" and unresolved == 0:
                return ConfirmedValue(
                    value=value, numerator=numerator, denominator=denominator
                )
            return ReferenceValue(
                value=value,
                numerator=numerator,
                denominator=denominator,
                unresolved=unresolved,
            )
    raise ValueError(
        f"Unsupported metric coverage and estimate combination {status!r}/{estimate!r}"
    )


def practical_metric_value(
    strict: StrictMetricValue, practical: PracticalEstimate | None
) -> MetricValue:
    if practical is None:
        if isinstance(strict, IntervalValue):
            return UnavailableValue(reason="practical_estimate_requires_regeneration")
        return strict
    if practical.value is None:
        return strict if isinstance(strict, UnavailableValue) else UnavailableValue(
            reason="no_practical_observations"
        )
    if (
        isinstance(strict, ConfirmedValue)
        and practical.estimated_count == practical.unknown_count == 0
        and (strict.value, strict.numerator, strict.denominator)
        == (practical.value, practical.numerator, practical.denominator)
    ):
        return strict
    return ReferenceValue(
        value=practical.value, numerator=practical.numerator,
        denominator=practical.denominator, unresolved=practical.unknown_count,
    )


def _semantic_filters(snapshot: MetricRecord) -> dict[str, object]:
    return {
        key: value
        for key, value in snapshot.filters.items()
        if key not in _PROVENANCE_FILTERS
    }


def _metric_scope(subject_type: str) -> MetricScope:
    if subject_type == "team":
        return "side"
    return "player" if subject_type == "player" else "match"


def _metric_id(metric_id: str, scope: MetricScope) -> str:
    if scope == "match" and "team" in METRIC_DEFINITIONS[metric_id].subject_types:
        return f"{metric_id}:match"
    return metric_id


def _condition(record: MetricRecord, filters: dict[str, object]) -> str | None:
    if record.metric_id in SERVE_METRIC_AXES:
        serve_key: str = serve_condition_key(record.filters["bins"])
        return serve_key
    if record.metric_id in SHOT_ANALYSIS_METRICS:
        shot_key: str = shot_condition_key(record.filters["bins"])
        return shot_key
    if record.metric_id == POSITION_METRIC:
        return "&".join(f"{key}={filters[key]}" for key in ("phase", "outcome", "zone"))
    condition: dict[str, object] = {}
    if filters:
        condition["filters"] = filters
    if record.bin_version is not None:
        condition["binVersion"] = record.bin_version
    if record.subject_type not in ("team", "player"):
        condition["subject"] = [record.subject_type, record.subject_id]
    return (
        json.dumps(condition, sort_keys=True, separators=(",", ":"))
        if condition
        else None
    )


def metric_cells(
    generation: SavedGeneration, *, metric_ids: Collection[str] | None = None,
) -> list[MetricCell]:
    cells = []
    keys: set[tuple[str, Side | None, str | None, str | None]] = set()
    for row in generation.snapshots:
        if metric_ids is not None and row["metric_id"] not in metric_ids:
            continue
        record = MetricRecord.from_record(row)
        scope = _metric_scope(record.subject_type)
        metric_id = _metric_id(record.metric_id, scope)
        side = (
            require_side(record.subject_id, "metric subject")
            if scope == "side"
            else None
        )
        player_id = record.subject_id if scope == "player" else None
        filters = _semantic_filters(record)
        condition = _condition(record, filters)
        key = (metric_id, side, player_id, condition)
        if key in keys:
            raise ValueError(f"Duplicate Web metric cell {key!r}")
        keys.add(key)
        unknown: Counter[str] = Counter()
        confirmation = record.filters.get("confirmation_evidence", {})
        estimated_count, breakdown = _estimated_inputs(confirmation, generation.policy)
        for route in confirmation.get("by_route", {}).values():
            unknown.update(route["unknown_by_reason"])
        strict = metric_value(row, dict(unknown))
        practical = record.practical_estimate
        cells.append(
            MetricCell(
                metric_id=metric_id,
                side=side,
                player_id=player_id,
                condition=condition,
                value=practical_metric_value(strict, practical),
                evidence=MetricEvidence.model_validate(
                    {
                        "snapshot_id": str(row["id"]),
                        "subject_type": record.subject_type,
                        "subject_id": record.subject_id,
                        "filters": filters,
                        "bin_version": record.bin_version,
                        "status": record.status,
                        "estimate_kind": record.estimate_kind,
                        "numerator": record.numerator,
                        "denominator": record.denominator,
                        "candidate_count": record.candidate_count,
                        "unknown_count": record.unknown_count,
                        "estimated_input_count": estimated_count,
                        "estimated_input_breakdown": breakdown,
                        "unknown_by_reason": dict(unknown),
                        "excluded_by_reason": record.excluded_by_reason,
                        "winner_source": confirmation.get("winner_source"),
                        "strict_value": strict,
                        "practical": practical.to_record() if practical is not None else None,
                    }
                ),
            )
        )
    return cells


def metric_definitions(generation: SavedGeneration) -> list[MetricDefinition]:
    definitions = []
    scopes = {
        (row["metric_id"], _metric_scope(row["subject_type"]))
        for row in generation.snapshots
    }
    for metric_id, scope in sorted(scopes):
        definition = METRIC_DEFINITIONS[metric_id]
        measurement_unit = "kmh" if metric_id == SERVE_MEAN_SPEED else SHOT_MEASUREMENT_UNITS.get(metric_id)
        definitions.append(
            MetricDefinition(
                id=_metric_id(metric_id, scope),
                scope=scope,
                label=definition.numerator,
                description=definition.denominator,
                group=_GROUPS[metric_id.split(".")[0]],
                unit=measurement_unit or (
                    "ratio" if definition.value_kind == "rate"
                    else "shots" if definition.unit == "shot_attempt" or definition.count_relation == "multi_per_unit"
                    else "count"
                ),
                higher_is_better=None,
                definition_version=definition.definition_version,
            )
        )
    return definitions
