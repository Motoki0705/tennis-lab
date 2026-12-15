"""Compare the selected collection and the citations represented in training."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .schemas import Citation, SourceRecord


def eligible_cell_locators(
    collection: Sequence[dict[str, Any]],
    selection: Mapping[str, Any],
    sources: Mapping[str, SourceRecord],
) -> dict[tuple[str, str], set[Citation]]:
    policies = {(row["sport"], row["cell"]): row for row in collection}
    eligible: dict[tuple[str, str], set[Citation]] = defaultdict(set)
    for source_id, entry in selection.items():
        if source_id not in sources:
            continue
        sport = sources[source_id].sport
        for cell, evidence in entry["evidence"].items():
            key = sport, cell
            policy = policies[key]
            if entry["group_id"] not in policy["source_groups"]:
                continue
            if policy["official_scope_required"] and (
                not evidence.get("official_scope")
                or evidence.get("rule_qualification")
                not in {"target_rules", "supporting"}
            ):
                continue
            eligible[key].update(
                Citation(source_id=source_id, locator=locator)
                for locator in evidence["locators"]
            )
    return eligible


def source_floor_report(
    collection: Sequence[dict[str, Any]],
    selection: Mapping[str, Any],
    eligible: Mapping[tuple[str, str], set[Citation]],
    citations: Iterable[Citation],
) -> dict[str, Any]:
    """Measure the collection's source floor, including eligible locators lost in the shard."""
    present = set(citations)
    rows = []
    for row in collection:
        key = row["sport"], row["cell"]
        expected = eligible.get(key, set())
        linked = expected & present
        groups = {selection[c.source_id]["group_id"] for c in linked}
        official = {c.source_id for c in linked}.intersection(
            row["official_scope_source_ids"]
        )
        minimum = row["minimum_independent_sources"]
        floor_met = len(groups) >= minimum and (
            not row["official_scope_required"] or bool(official)
        )
        rows.append(
            {
                "sport": key[0],
                "cell": key[1],
                "collection_status": row["status"],
                "required_sources": minimum,
                "training_linked_groups": sorted(groups),
                "training_linked_official_sources": sorted(official),
                "training_linked_source_floor": floor_met,
                "collection_to_training_regression": row["status"] == "met"
                and not floor_met,
                "unrepresented_eligible_locators": [
                    c.model_dump()
                    for c in sorted(
                        expected - linked, key=lambda c: (c.source_id, c.locator)
                    )
                ],
            }
        )
    return {
        "cells": rows,
        "collection_met": sum(row["status"] == "met" for row in collection),
        "training_linked_source_floor_met": sum(
            row["training_linked_source_floor"] for row in rows
        ),
        "collection_to_training_regressions": sum(
            row["collection_to_training_regression"] for row in rows
        ),
        "required_cells": len(rows),
    }
