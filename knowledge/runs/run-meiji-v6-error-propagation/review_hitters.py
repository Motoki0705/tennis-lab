"""Describe saved hitter estimates for the 110 track-matched C14 visual labels."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from subprocess import check_output
from typing import Any

from assessment_inputs import _rows, event_lineage
from assessment_outputs import write_csv
from freeze import file_sha256
from reaggregate_game_rates import read_stages
from sqlalchemy import Connection

from src.tennis_scene.analytics.comparison.inputs import match_contacts
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.hitter_eval.evaluation import (
    VisualLabel,
    read_visual_labels,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.statistics_attribution import Tables
from src.utils.io import write_json_atomic

Row = dict[str, Any]


def shot_tables(db: Connection, context: int, splits: list[str]) -> Tables:
    clips = _rows(
        db,
        "SELECT id, clip_id, split FROM clips WHERE match_context_id = %s AND split = ANY(%s)",
        context,
        splits,
    )
    events = _rows(
        db,
        """
        SELECT e.id, e.clip_id, e.frame, e.kind, e.subtype, e.source_event_id, e.event_source,
               e.statistical_eligible
        FROM ball_events e JOIN clips c ON c.id = e.clip_id
        WHERE c.match_context_id = %s AND c.split = ANY(%s) AND e.kind = 'shot'
          AND e.statistical_eligible
        ORDER BY c.clip_id, e.frame, e.id
        """,
        context,
        splits,
    )
    return {"clips": clips, "ball_events": events}


def reference(work: Path) -> tuple[dict[tuple[str, str], VisualLabel], Tables, Row]:
    directory = work / "c14-control"
    context = json.loads((directory / "gt-ingest.json").read_bytes())[
        "match_context_id"
    ]
    engine = analytics_engine(os.environ["C22_REFERENCE_DATABASE_URL"])
    try:
        with engine.connect().execution_options(postgresql_readonly=True) as db:
            tables = shot_tables(db, context, ["val", "test"])
    finally:
        engine.dispose()
    names = {row["id"]: row["clip_id"] for row in tables["clips"]}
    path = directory / "hitter-reference-v6.csv"
    labels, pin = read_visual_labels(
        path, {row["clip_id"]: row["split"] for row in tables["clips"]}
    )
    expected = json.loads((directory / "receipt.json").read_bytes())[
        "reference_sha256"
    ][path.name]
    events = {
        (names[row["clip_id"]], row["source_event_id"]): row
        for row in tables["ball_events"]
    }
    if (
        pin != expected
        or len(events) != len(tables["ball_events"])
        or labels.keys() != events.keys()
        or any(
            (label.frame, label.subtype, "annotation")
            != (
                events[key]["frame"],
                events[key]["subtype"],
                events[key]["event_source"],
            )
            for key, label in labels.items()
        )
    ):
        raise ValueError(
            "The C14 visual labels differ from the fixed V6 annotated shots"
        )
    resolved = {
        key: label
        for key, label in labels.items()
        if label.gt_local_player_id is not None
    }
    counts = dict(Counter(label.split for label in resolved.values()))
    if counts != {"val": 60, "test": 50}:
        raise ValueError(
            f"The fixed visual-label population differs from the expected 110: {counts}"
        )
    return (
        resolved,
        tables,
        {
            "source_sha256": pin,
            "source_count_by_split": dict(
                Counter(label.split for label in labels.values())
            ),
            "resolved_count_by_split": counts,
            "population_sha256": digest_json(
                [asdict(label) for _, label in sorted(resolved.items())]
            ),
            "excluded": [
                asdict(label) for key, label in labels.items() if key not in resolved
            ],
        },
    )


def persisted_estimates(
    db: Connection,
    document: Row,
    boundary: str,
    splits: list[str],
) -> tuple[Tables, dict[int, Row]]:
    context = document["contexts"][boundary]
    key = context["match_context_id"]
    [run] = _rows(
        db,
        """
        SELECT r.id, r.summary_json FROM ingest_runs r
        JOIN match_contexts m ON m.ingest_run_id = r.id WHERE m.id = %s
        """,
        key,
    )
    if (
        run["id"] != context["ingest_run_id"]
        or run["summary_json"]["condition_sha256"] != document["condition_sha256"]
        or run["summary_json"]["point_inference"]["boundaries"] != boundary
    ):
        raise ValueError(
            "Saved hitter estimates do not belong to the registered condition"
        )
    tables = shot_tables(db, key, splits)
    estimates = _rows(
        db,
        """
        SELECT h.ball_event_id, h.local_player_id, h.local_player_index, h.resolution_status,
               h.evidence_json->>'source' AS source
        FROM shot_hitter_estimates h JOIN ball_events e ON e.id = h.ball_event_id
        JOIN clips c ON c.id = e.clip_id
        WHERE c.match_context_id = %s AND c.split = ANY(%s) AND e.statistical_eligible
        """,
        key,
        splits,
    )
    by_event = {row["ball_event_id"]: row for row in estimates}
    if len(by_event) != len(estimates) or any(
        row["source"] != "rule" for row in estimates
    ):
        raise ValueError("Expected a single archived rule hitter per shot")
    return tables, by_event


def compare(
    labels: Mapping[tuple[str, str], VisualLabel],
    truth: Tables,
    trial: Tables,
    estimates: Mapping[int, Row],
    alignment: Row | None,
    document: Row,
) -> dict[str, Counter[str]]:
    results = {label.split: Counter() for label in labels.values()}
    if alignment is None:
        ids = {row["id"]: row["clip_id"] for row in truth["clips"]}
        corresponding = match_contacts(truth, trial)
        matching = {
            (ids[row["clip_id"]], row["source_event_id"]): corresponding[row["id"]]
            for row in truth["ball_events"]
            if row["id"] in corresponding
        }
    else:
        ids = {row["id"]: row["clip_id"] for row in trial["clips"]}
        by_frame = {
            (ids[row["clip_id"]], row["frame"]): row["id"]
            for row in trial["ball_events"]
        }
        if len(by_frame) != len(trial["ball_events"]):
            raise ValueError("Duplicate eligible rule shot at a replay frame")
        mappings = {
            name: event_lineage(alignment[name], document["diagnostic_by_clip"][name])[
                0
            ]
            for name in ids.values()
        }
        matching = {
            key: by_frame[label.clip_id, frame]
            for key, label in labels.items()
            if (frame := mappings[label.clip_id].get((label.frame, "shot"))) is not None
        }
    for key, label in labels.items():
        counts = results[label.split]
        counts["reference"] += 1
        event = matching.get(key)
        if event is None:
            counts["unmatched"] += 1
            continue
        prediction = estimates.get(event)
        if prediction is None or prediction["resolution_status"] != "resolved":
            counts["hitter_held"] += 1
            continue
        player = prediction["local_player_id"], prediction["local_player_index"]
        expected = label.gt_local_player_id, label.gt_local_player_index
        counts["correct" if player == expected else "wrong"] += 1
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen, stages = read_stages(args.work)
    labels, truth, evidence = reference(args.work)
    records = []
    for stage in stages:
        splits = ["val"] if stage.name == "development" else ["val", "test"]
        stage_labels = {
            key: label for key, label in labels.items() if label.split in splits
        }
        path = args.work / f"{stage.name}-e-alignment.json"
        alignment = json.loads(path.read_bytes())
        if file_sha256(path) != (
            frozen.document["development_e_alignment_sha256"]
            if stage.name == "development"
            else json.loads((args.work / "confirmation-replay.json").read_bytes())[
                "e_alignment_sha256"
            ]
        ):
            raise ValueError("Saved E alignment differs from the registered receipt")
        engine = analytics_engine(os.environ[f"C22_{stage.name.upper()}_DATABASE_URL"])
        try:
            with engine.connect().execution_options(postgresql_readonly=True) as db:
                for case, document in stage.documents(args.work):
                    for boundary in frozen.document["settings"]["boundaries"]:
                        trial, predictions = persisted_estimates(
                            db, document, boundary, splits
                        )
                        counts = compare(
                            stage_labels,
                            truth,
                            trial,
                            predictions,
                            alignment if case.control == "E-control" else None,
                            document,
                        )
                        for split in splits:
                            rows = counts[split]
                            resolved = rows["correct"] + rows["wrong"]
                            records.append(
                                {
                                    "stage": stage.name,
                                    "label": case.label,
                                    "boundary": boundary,
                                    "split": split,
                                    "reference": rows["reference"],
                                    "unmatched": rows["unmatched"],
                                    "hitter_held": rows["hitter_held"],
                                    "correct": rows["correct"],
                                    "wrong": rows["wrong"],
                                    "resolved": resolved,
                                }
                            )
                    print(
                        f"{stage.name}/{case.label}: saved hitters checked", flush=True
                    )
        finally:
            engine.dispose()
    csv = args.output / "review-hitter-results.csv"
    write_csv(csv, records)
    write_json_atomic(
        args.output / "review-hitter-evidence.json",
        {
            **evidence,
            "implementation_head": check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "script_sha256": file_sha256(Path(__file__)),
            "freeze_sha256": frozen.sha256,
            "scopes": len(records),
            "results_sha256": file_sha256(csv),
            "usage": "descriptive_only",
            "held_out_timing": "after_registered_single_test_scoring",
        },
    )
    print(
        f"110 matched visual labels, {len(records)} saved condition/boundary/split summaries",
        flush=True,
    )


if __name__ == "__main__":
    main()
