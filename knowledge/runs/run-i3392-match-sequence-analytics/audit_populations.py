"""Check held points and distinct contact populations in the regenerated statistics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, METRIC_DEFINITIONS
from src.tennis_scene.analytics.statistics_inputs import statistics_input


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    args = parser.parse_args()
    report = json.loads(args.statistics.read_text())
    if report["mode"] != ANNOTATED_SEQUENCE:
        raise ValueError("Expected a regenerated annotated sequence report")
    engine = analytics_engine()
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
            )
            tables, policy = read_statistics_tables(
                connection,
                report["match_context_id"],
                report["owner_team_id"],
                ANNOTATED_SEQUENCE,
                None,
                None,
                report["manifest_sha256"],
            )
    finally:
        engine.dispose()

    data = statistics_input(tables, input_policy=policy)
    held = {
        p.sequence["id"]: p.reason
        for p in data.points
        if p.id is None and p.sequence is not None
    }
    held_clips = {
        p.clip_id for p in data.points if p.id is None and p.sequence is not None
    }
    expected_holds = Counter(held.values())
    if expected_holds != {
        "point_correspondence_unresolved": 1,
        "point_opening_unobserved": 1,
    }:
        raise ValueError(f"Unexpected Meiji held projections: {held}")
    rallies = {
        str(p.id): p.sequence["id"]
        for p in data.points
        if p.id is not None and p.sequence is not None
    }
    unlinked_shots = sorted(
        shot.id
        for shot in data.contacts
        if shot.point_id is None
        and any(
            view.event["clip_id"] in held_clips
            and view.context_hold == "point_correspondence_unresolved"
            for view in shot.views
        )
    )
    if not unlinked_shots:
        raise ValueError("No contact candidates traced to the held clip")

    checked: dict[str, Counter[str]] = {}
    for cell in report["metric_snapshots"]:
        metric = cell["metric_id"]
        source = cell["source_ids"].get("support_match_sequence_point_ids", [])
        if metric.startswith("rally."):
            if source != [rallies[cell["subject_id"]]] or cell["candidate_count"] != 1:
                raise ValueError(f"Rally cell {cell['id']} disagrees with its point")
            population = "rally_points"
        elif METRIC_DEFINITIONS[metric].unit == "shot_attempt":
            if (
                cell["candidate_count"] != len(data.contacts)
                or set(source) & held.keys()
            ):
                raise ValueError(
                    f"Shot cell {cell['id']} disagrees with its contact population"
                )
            population = "contacts"
        else:
            unknown: Counter[str] = Counter()
            for route in cell["filters"]["confirmation_evidence"]["by_route"].values():
                unknown.update(route["unknown_by_reason"])
            if not held.keys() <= set(source) or any(
                unknown[reason] < count for reason, count in expected_holds.items()
            ):
                raise ValueError(
                    f"Missing held point or reason in {metric} cell {cell['id']}"
                )
            population = "points_games_and_returns"
        checked.setdefault(population, Counter())[metric] += 1
    print(
        json.dumps(
            {
                "generation": report["generation"],
                "held_projection_reasons": held,
                "contact_units": len(data.contacts),
                "unlinked_contact_candidate_ids_in_held_clip": unlinked_shots,
                "checked_cells_by_population_and_metric": checked,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
