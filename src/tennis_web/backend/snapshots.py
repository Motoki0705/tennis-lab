"""Read a single saved statistics generation and present its metric cells."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sqlalchemy import Connection, select

from src.tennis_scene.analytics.db.models import MetricSnapshot
from src.tennis_scene.analytics.input_policy import InputPolicy, snapshot_policy
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS, MetricRecord
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_web.backend.schemas import (
    ConfirmedValue,
    IntervalValue,
    LostCounts,
    MetricCell,
    MetricDefinition,
    MetricEvidence,
    MetricValue,
    PointEnding,
    PointEndings,
    ReferenceValue,
    UnavailableValue,
)
from src.utils.tennis_scoring import require_side

_PROVENANCE_FILTERS = frozenset(
    {
        "confirmation_evidence",
        "generation",
        "input_policy",
        "mode",
        "comparison_estimator",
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
}


@dataclass(frozen=True)
class SavedGeneration:
    id: str
    generated_at: datetime
    policy: InputPolicy
    comparison_estimator: str | None
    snapshots: list[Row]


def read_generation(connection: Connection, match: Row) -> SavedGeneration:
    table = MetricSnapshot.__table__
    generation = table.c.filters["generation"].astext
    scope = (
        table.c.match_context_id == match["id"],
        table.c.owner_team_id == match["owner_team_id"],
        table.c.archived.is_(False),
    )
    match_id = match["id"]
    latest = connection.execute(
        select(table.c.filters, table.c.created_at)
        .where(*scope)
        .order_by(table.c.id.desc())
        .limit(1)
    ).one()
    generation_id = latest.filters.get("generation")
    if not isinstance(generation_id, str) or not re.fullmatch(
        r"[0-9a-f]{64}", generation_id
    ):
        raise ValueError(f"Match {match_id} has an invalid statistics generation ID")
    policy = snapshot_policy(latest.filters)
    comparison = latest.filters.get("comparison_estimator")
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
        ):
            raise ValueError(
                f"Match {match_id} has inconsistent statistics generation provenance"
            )
    return SavedGeneration(generation_id, latest.created_at, policy, comparison, rows)


def metric_value(snapshot: Row, unknown_by_reason: dict[str, int]) -> MetricValue:
    """Map coverage and estimate kind without deriving a value from the counts."""
    status = snapshot["status"]
    estimate = snapshot["estimate_kind"]
    denominator = snapshot["denominator"]
    unknown = snapshot["unknown_count"]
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
            unresolved=unknown,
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
            if status == "complete" and estimate == "exact":
                return ConfirmedValue(
                    value=value, numerator=numerator, denominator=denominator
                )
            return ReferenceValue(
                value=value,
                numerator=numerator,
                denominator=denominator,
                unresolved=unknown,
            )
    raise ValueError(
        f"Unsupported metric coverage and estimate combination {status!r}/{estimate!r}"
    )


def _semantic_filters(snapshot: MetricRecord) -> dict[str, object]:
    return {
        key: value
        for key, value in snapshot.filters.items()
        if key not in _PROVENANCE_FILTERS
    }


def metric_cells(generation: SavedGeneration) -> list[MetricCell]:
    cells = []
    for row in generation.snapshots:
        record = MetricRecord.from_record(row)
        unknown: Counter[str] = Counter()
        for route in (
            record.filters.get("confirmation_evidence", {}).get("by_route", {}).values()
        ):
            unknown.update(route["unknown_by_reason"])
        cells.append(
            MetricCell(
                metric_id=record.metric_id,
                side=require_side(record.subject_id, "metric subject")
                if record.subject_type == "team"
                else None,
                value=metric_value(row, dict(unknown)),
                evidence=MetricEvidence.model_validate(
                    {
                        "snapshot_id": str(row["id"]),
                        "subject_type": record.subject_type,
                        "subject_id": record.subject_id,
                        "filters": _semantic_filters(record),
                        "bin_version": record.bin_version,
                        "status": record.status,
                        "estimate_kind": record.estimate_kind,
                        "numerator": record.numerator,
                        "denominator": record.denominator,
                        "candidate_count": record.candidate_count,
                        "unknown_count": record.unknown_count,
                        "unknown_by_reason": dict(unknown),
                        "excluded_by_reason": record.excluded_by_reason,
                    }
                ),
            )
        )
    return cells


def metric_definitions(generation: SavedGeneration) -> list[MetricDefinition]:
    definitions = []
    for metric_id in sorted({row["metric_id"] for row in generation.snapshots}):
        definition = METRIC_DEFINITIONS[metric_id]
        definitions.append(
            MetricDefinition(
                id=metric_id,
                label=definition.numerator,
                description=definition.denominator,
                group=_GROUPS[metric_id.split(".")[0]],
                unit="ratio"
                if definition.value_kind == "rate"
                else (
                    "shots"
                    if definition.count_relation == "multi_per_unit"
                    or definition.unit == "shot_attempt"
                    else "count"
                ),
                higher_is_better=None,
                definition_version=definition.definition_version,
            )
        )
    return definitions


def point_endings(generation: SavedGeneration, point_count: int) -> PointEndings:
    """Display the saved loss counts and the size of their covered population."""
    definition = METRIC_DEFINITIONS["point.terminal_cause_count"]
    by_cause: dict[str, dict[str, int | None]] = {}
    covered: set[int | str] = set()
    for row in generation.snapshots:
        if row["metric_id"] != definition.metric_id or row["subject_type"] != "team":
            continue
        cause, team = row["filters"]["terminal_cause"], row["subject_id"]
        counts = by_cause.setdefault(cause, {})
        if team in counts:
            raise ValueError(
                "Duplicate terminal cause and team in the saved statistics"
            )
        counts[team] = row["numerator"] if row["value"] is not None else None
        if row["value"] is not None:
            covered.update(row["source_ids"][definition.evidence_keys["denominator"]])
    if len(covered) > point_count:
        raise ValueError("Saved loss counts cover more points than the match contains")
    return PointEndings(
        causes=[
            PointEnding.model_validate(
                {
                    "cause": cause,
                    "lost": LostCounts(A=counts.get("A"), B=counts.get("B")),
                }
            )
            for cause, counts in by_cause.items()
        ],
        excluded_points=point_count - len(covered),
    )
