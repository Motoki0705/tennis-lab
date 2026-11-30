"""Compare cells without collapsing bounds or aligning unrelated subjects."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.statistics import Cell
from src.tennis_scene.analytics.statistics_attribution import Row, Tables

from .inputs import clip_ids

_SCOPE_FILTERS = {"generation", "mode", "input_policy", "confirmation_evidence"}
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
            },
        }
    return indexed


def compare_cells(scopes: Mapping[str, dict[str, dict[str, Row]]]) -> Row:
    """Join by the full metric, subject and filter key, including absent cells."""
    result = {}
    for metric, definition in METRIC_DEFINITIONS.items():
        keys = set().union(*(index[metric].keys() for index in scopes.values()))
        records = []
        for key in sorted(keys):
            values = {name: index[metric].get(key) for name, index in scopes.items()}
            common = next(row for row in values.values() if row is not None)
            records.append(
                {
                    **{
                        field: value
                        for field, value in common.items()
                        if field != "value"
                    },
                    "cells": {
                        name: cell["value"] if cell is not None else None
                        for name, cell in values.items()
                    },
                }
            )
        records.sort(
            key=lambda row: (
                row["subject_type"],
                row["subject_id"],
                digest_json(row["filters"]),
            )
        )
        result[metric] = {
            "definition_version": definition.definition_version,
            "unit": definition.unit,
            "value_kind": definition.value_kind,
            "cells": records,
        }
    diagnostic = result.pop(_GEOMETRY_DIAGNOSTIC)
    return {"metrics": result, "diagnostic_metrics": {_GEOMETRY_DIAGNOSTIC: diagnostic}}


def cell_counts(index: dict[str, dict[str, Row]]) -> Row:
    rows = [row["value"] for metric in index.values() for row in metric.values()]
    return {
        field: dict(sorted(Counter(row[field] for row in rows).items()))
        for field in ("estimate_kind", "status")
    }


def changes(before: dict[str, dict[str, Row]], after: dict[str, dict[str, Row]]) -> Row:
    result = {}
    for metric in METRIC_DEFINITIONS:
        left, right = before[metric], after[metric]
        counts: Counter[str] = Counter()
        for key in left.keys() & right.keys():
            a, b = left[key]["value"], right[key]["value"]
            counts["changed"] += a != b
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
    return result
