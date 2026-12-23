"""Compare cells without collapsing bounds or aligning unrelated subjects."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.analytics.statistics_cells import Cell

from .inputs import clip_ids

_SCOPE_FILTERS = {
    "generation", "mode", "input_policy", "confirmation_evidence", "comparison_estimator",
}
_GEOMETRY_DIAGNOSTIC = "conditional.landing_geometry_out_rate"


def index_cells(
    cells: Sequence[Cell],
    tables: Tables,
    *,
    player_map: Mapping[str, str] | None = None,
    oracle: bool = True,
) -> dict[str, dict[str, Row]]:
    clips = clip_ids(tables)
    points = {
        str(row["id"]): clips[row["clip_id"]]
        if oracle
        else f"{clips[row['clip_id']]}:{row['point_key']}"
        for row in tables["points"]
    }
    pairs = {
        row["pair_key"]: row["evidence_json"]["global_player_ids"]
        for row in tables["team_pair_assignments"]
        if row["pair_key"] is not None
    }
    indexed: dict[str, dict[str, Row]] = {
        metric_id: {} for metric_id in METRIC_DEFINITIONS
    }

    def player(name: str) -> str:
        return name if player_map is None else player_map.get(name, f"auto_link:{name}")

    for cell in cells:
        row = cell.record
        subject = row.subject_id
        if row.subject_type == "point":
            subject = points[subject]
        elif row.subject_type == "player":
            subject = player(subject)
        elif row.subject_type == "pair":
            subject = "+".join(sorted(player(name) for name in pairs[subject]))
        filters = {
            key: value
            for key, value in row.filters.items()
            if key not in _SCOPE_FILTERS
        }
        key = digest_json([row.subject_type, subject, filters, row.bin_version])
        metric = indexed[row.metric_id]
        if key in metric:
            raise ValueError(
                f"Duplicate metric cell: {row.metric_id}, {row.subject_type}, {subject}, {filters}"
            )
        metric[key] = {
            "subject_type": row.subject_type,
            "subject_id": subject,
            "filters": filters,
            "bin_version": row.bin_version,
            "value": {
                "estimate_kind": row.estimate_kind,
                "status": row.status,
                "value": row.value,
                "lower_bound": row.lower_bound,
                "upper_bound": row.upper_bound,
                "numerator": row.numerator,
                "denominator": row.denominator,
                "candidate_count": row.candidate_count,
                "unknown_count": row.unknown_count,
                "unknown_by_reason": cell.unknown_by_reason,
                "excluded_by_reason": row.excluded_by_reason,
                "confirmation_evidence": row.filters["confirmation_evidence"],
            },
        }
    return indexed


def _missing_cell_reason(row: Row, available: Sequence[Row]) -> str:
    if not available:
        return "metric_has_no_cells"
    if not any(
        (other["subject_type"], other["subject_id"])
        == (row["subject_type"], row["subject_id"])
        for other in available
    ):
        return "subject_not_generated"
    for axis, label in row["filters"].get("bins", {}).items():
        if not any(
            other["bin_version"] == row["bin_version"]
            and other["filters"].get("bins", {}).get(axis) == label
            for other in available
        ):
            return "bin_not_generated"
    if not any(
        (other["filters"], other["bin_version"]) == (row["filters"], row["bin_version"])
        for other in available
    ):
        return "filter_not_generated"
    return "subject_filter_combination_not_generated"


def _join_metric(scopes: Mapping[str, dict[str, Row]]) -> tuple[list[Row], list[Row]]:
    common, non_common = [], []
    available = {name: list(rows.values()) for name, rows in scopes.items()}
    keys = set().union(*(rows.keys() for rows in scopes.values()))
    for key in keys:
        present = {name: rows[key] for name, rows in scopes.items() if key in rows}
        representative = next(iter(present.values()))
        row = {
            **{
                field: value
                for field, value in representative.items()
                if field != "value"
            },
            "cells": {name: cell["value"] for name, cell in present.items()},
        }
        if len(present) == len(scopes):
            common.append(row)
        else:
            non_common.append(
                {
                    **row,
                    "present_in": list(present),
                    "absent_by_scope": {
                        name: _missing_cell_reason(representative, available[name])
                        for name in scopes.keys() - present.keys()
                    },
                }
            )

    def sort_key(row: Row) -> tuple[str, str, str, str]:
        return (
            row["subject_type"],
            row["subject_id"],
            digest_json(row["filters"]),
            row["bin_version"] or "",
        )

    return sorted(common, key=sort_key), sorted(non_common, key=sort_key)


def compare_cells(scopes: Mapping[str, dict[str, dict[str, Row]]]) -> Row:
    """Join the shared cells by metric, subject, filters and bin version."""
    if not scopes:
        raise ValueError("A cell comparison requires at least one scope")
    result = {}
    non_common: list[Row] = []
    for metric, definition in METRIC_DEFINITIONS.items():
        shared, extra = _join_metric(
            {name: index[metric] for name, index in scopes.items()}
        )
        non_common.extend({"metric_id": metric, **row} for row in extra)
        result[metric] = {
            "definition_version": definition.definition_version,
            "unit": definition.unit,
            "value_kind": definition.value_kind,
            "cells": shared,
        }
    diagnostic = result.pop(_GEOMETRY_DIAGNOSTIC)
    return {
        "metrics": result,
        "diagnostic_metrics": {_GEOMETRY_DIAGNOSTIC: diagnostic},
        "common_cell_counts": {
            name: _count_values(
                row["cells"][name]
                for metric in result.values()
                for row in metric["cells"]
            )
            for name in scopes
        },
        "non_common_cells": non_common,
    }


def cell_counts(index: dict[str, dict[str, Row]]) -> Row:
    return _count_values(
        row["value"] for metric in index.values() for row in metric.values()
    )


def _count_values(values: Iterable[Row]) -> Row:
    rows = list(values)
    return {
        "total": len(rows),
        **{
            field: dict(sorted(Counter(row[field] for row in rows).items()))
            for field in ("estimate_kind", "status")
        },
    }


def changes(
    before: dict[str, dict[str, Row]],
    after: dict[str, dict[str, Row]],
) -> tuple[Row, list[Row]]:
    result = {}
    population_changes = []
    for metric in METRIC_DEFINITIONS:
        left, right = before[metric], after[metric]
        counts: Counter[str] = Counter()
        for key in left.keys() & right.keys():
            a, b = left[key]["value"], right[key]["value"]
            # Cell evidence uses IDs local to its execution. The aligned cell
            # keeps each execution's evidence while quantifying metric changes.
            compared_fields = (a.keys() | b.keys()) - {"confirmation_evidence"}
            counts["changed"] += any(a.get(field) != b.get(field) for field in compared_fields)
            for field in ("estimate_kind", "status"):
                counts[f"{field}_changed"] += a[field] != b[field]
            counts["scalar_changed"] += (
                a["value"] is not None
                and b["value"] is not None
                and a["value"] != b["value"]
            )
            counts["bounds_changed"] += a["estimate_kind"] == b[
                "estimate_kind"
            ] == "bounds" and (a["lower_bound"], a["upper_bound"]) != (
                b["lower_bound"],
                b["upper_bound"],
            )
        result[metric] = {
            "added": len(right.keys() - left.keys()),
            "removed": len(left.keys() - right.keys()),
            **counts,
        }
        if left.keys() != right.keys():
            _, extra = _join_metric({"before": left, "after": right})
            for row in extra:
                [present] = row["present_in"]
                population_changes.append(
                    {
                        "metric_id": metric,
                        "change": "removed" if present == "before" else "added",
                        **row,
                    }
                )
    return result, population_changes
