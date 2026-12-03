"""Read PostgreSQL directly and compare a frozen match sequence export."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

Row = dict[str, Any]
COMMON_EVENT_REFS = {
    "terminal_event_id": "terminal_ball_event_id",
    "deciding_contact_event_id": "deciding_contact_ball_event_id",
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return sha256(canonical(value).encode()).hexdigest()


def _fact(value: Row) -> Row:
    return {
        "confirmed": value["confirmed"],
        "candidates": sorted(value["candidates"], key=json.dumps),
        "bounds": value["bounds"],
        "missing_value": value["missing_value"],
        "hold_reason": value["hold_reason"],
    }


class Comparison:
    def __init__(self) -> None:
        self.checked: Counter[str] = Counter()
        self.mismatches: Counter[str] = Counter()
        self.examples: list[Row] = []

    def check(self, kind: str, key: Any, expected: Any, actual: Any) -> None:
        self.checked[kind] += 1
        if canonical(expected) == canonical(actual):
            return
        self.mismatches[kind] += 1
        if len(self.examples) < 24:
            self.examples.append(
                {"category": kind, "key": key, "c18": expected, "db": actual}
            )

    def inventory(self, kind: str, expected: dict, actual: dict) -> None:
        self.check(
            kind, "missing", [], sorted(expected.keys() - actual.keys(), key=canonical)
        )
        self.check(
            kind, "extra", [], sorted(actual.keys() - expected.keys(), key=canonical)
        )


def _read(
    owner: int, run_id: int
) -> tuple[Row, list[Row], list[Row], list[Row], list[Row], list[Row]]:
    url = os.environ["DATABASE_URL"].replace(
        "postgresql+psycopg://", "postgresql://", 1
    )
    with psycopg.connect(url, row_factory=dict_row) as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        header = connection.execute(
            """
            SELECT r.id, r.match_context_id, r.result_sha256, r.source_head,
                   r.input_pins, r.layer_count, r.rejected_groups, r.rule_version,
                   r.estimator, r.settings, i.projects_json_sha256, i.manual_supplement_sha256,
                   i.summary_json->>'input_mode' AS mode, m.first_server
            FROM match_sequence_runs r
            JOIN match_contexts m ON m.id = r.match_context_id AND m.owner_team_id = r.owner_team_id
            JOIN ingest_runs i ON i.id = m.ingest_run_id AND i.owner_team_id = m.owner_team_id
            WHERE r.id = %s AND r.owner_team_id = %s
            """,
            (run_id, owner),
        ).fetchall()
        if len(header) != 1:
            raise ValueError(
                f"Expected one sequence run for owner {owner} and run {run_id}"
            )
        [run] = header
        points = connection.execute(
            """
            SELECT c.clip_id, p.projection_key, p.point_id, p.anchor_frame,
                   e.source_event_id AS anchor_source_event_id, p.facts, p.attempts, p.evidence
            FROM match_sequence_points p
            JOIN clips c ON c.id = p.clip_id AND c.owner_team_id = p.owner_team_id
            LEFT JOIN ball_events e ON e.id = p.anchor_event_id AND e.owner_team_id = p.owner_team_id
            WHERE p.sequence_run_id = %s AND p.owner_team_id = %s
            ORDER BY p.id
            """,
            (run_id, owner),
        ).fetchall()
        options = connection.execute(
            """
            SELECT c.clip_id, o.option_index, o.start_frame, o.stop_frame, o.status, o.evidence
            FROM match_sequence_options o
            JOIN clips c ON c.id = o.clip_id AND c.owner_team_id = o.owner_team_id
            WHERE o.sequence_run_id = %s AND o.owner_team_id = %s
            ORDER BY o.id
            """,
            (run_id, owner),
        ).fetchall()
        edges = connection.execute(
            """
            SELECT c.clip_id, o.option_index, t.start_layer, t.stop_layer, t.before_state,
                   t.after_state, t.before, t.after, t.facts, t.evidence
            FROM match_sequence_transitions t
            JOIN match_sequence_options o ON o.id = t.option_id AND o.owner_team_id = t.owner_team_id
            JOIN clips c ON c.id = t.clip_id AND c.owner_team_id = t.owner_team_id
            WHERE t.sequence_run_id = %s AND t.owner_team_id = %s
            ORDER BY t.id
            """,
            (run_id, owner),
        ).fetchall()
        common = connection.execute(
            """
            SELECT p.id, c.clip_id, p.point_key, p.match_point_key, p.start_frame, p.end_frame,
                   p.winner_team, p.server_team, p.terminal_cause, p.terminal_cause_source,
                   p.score_source, p.score_status, p.score_before_json, p.score_after_json,
                   p.outcome_prediction_id, p.error_assessment, p.error_assessment_source,
                   p.evidence_json,
                   CASE WHEN t.id IS NOT NULL THEN jsonb_build_array(t.source_event_id, t.frame) END AS terminal_event_id,
                   CASE WHEN d.id IS NOT NULL THEN jsonb_build_array(d.source_event_id, d.frame) END AS deciding_contact_event_id,
                   ARRAY(SELECT e.source_event_id FROM ball_events e WHERE e.point_id = p.id
                         AND e.owner_team_id = p.owner_team_id AND e.in_point
                         ORDER BY e.frame, e.source_event_id) AS members
            FROM points p
            JOIN clips c ON c.id = p.clip_id AND c.owner_team_id = p.owner_team_id
            LEFT JOIN ball_events t ON to_jsonb(t.id) = p.evidence_json->'terminal_ball_event_id'
                 AND t.clip_id = p.clip_id AND t.owner_team_id = p.owner_team_id
            LEFT JOIN ball_events d ON to_jsonb(d.id) = p.evidence_json->'deciding_contact_ball_event_id'
                 AND d.clip_id = p.clip_id AND d.owner_team_id = p.owner_team_id
            WHERE p.match_context_id = %s AND p.owner_team_id = %s
            """,
            (run["match_context_id"], owner),
        ).fetchall()
        attempts = connection.execute(
            """
            SELECT a.point_id, e.source_event_id, e.frame, a.source_kind,
                   a.serve_number, a.replay_index, a.result, a.fault_cause
            FROM serve_attempts a
            JOIN points p ON p.id = a.point_id AND p.owner_team_id = a.owner_team_id
            LEFT JOIN ball_events e ON e.id = a.ball_event_id AND e.owner_team_id = a.owner_team_id
            WHERE p.match_context_id = %s AND a.owner_team_id = %s
            """,
            (run["match_context_id"], owner),
        ).fetchall()
    return run, points, options, edges, common, attempts


def _point_key(row: Row) -> tuple:
    return row["clip_id"], row["anchor_frame"], row["anchor_source_event_id"]


def _edge_key(row: Row) -> tuple:
    return tuple(
        row[key]
        for key in (
            "clip_id",
            "start_layer",
            "stop_layer",
            "before_state",
            "after_state",
            "option_index",
        )
    )


def _point_columns(reference: Row) -> Row:
    facts = reference["facts"]
    expected = {
        name: facts[name]["confirmed"] for name in ("winner_team", "server_team")
    }
    cause = facts["terminal_cause"]["confirmed"]
    before, after = (
        facts["score_before"]["confirmed"],
        facts["score_after"]["confirmed"],
    )
    return {
        **expected,
        "score_before_json": before,
        "score_after_json": after,
        "point_key": f"event/{reference['anchor_source_event_id']}",
        "match_point_key": f"{reference['clip_id']}:event/{reference['anchor_source_event_id']}",
        "start_frame": reference["anchor_frame"],
        "end_frame": facts["point_end"]["confirmed"],
        "terminal_cause": cause or "unknown",
        "terminal_cause_source": "match_sequence" if cause is not None else "unknown",
        "score_source": "match_sequence",
        "score_status": "auto"
        if before is not None and after is not None
        else "unknown",
        "outcome_prediction_id": None,
        "error_assessment": "undetermined",
        "error_assessment_source": None,
    }


def compare_common_events(
    comparison: Comparison, key: tuple, expected: Row, row: Row
) -> None:
    evidence = row.get("evidence_json") or {}
    for event, column in COMMON_EVENT_REFS.items():
        actual = row.get(event)
        if actual is None and evidence.get(column) is not None:
            actual = {"unresolved_ball_event_id": evidence[column]}
        comparison.check("common_point_event", (*key, event), expected[event], actual)


def audit(reference: Row, owner: int, sequence_run: int, head: str) -> Row:
    run, points, options, edges, common, attempts = _read(owner, sequence_run)
    comparison = Comparison()
    for key in ("input_pins", "layer_count", "rejected_groups"):
        comparison.check("run", key, reference[key], run[key])
    setup = {
        "mode": "annotated_sequence",
        "estimator": "connected_dp",
        "rule_version": "jsta-2021.v1",
        "source_head": head,
        "first_server": None,
        "projects_json_sha256": None,
        "manual_supplement_sha256": None,
    }
    for key, expected in setup.items():
        comparison.check("run", key, expected, run[key])
    comparison.check(
        "run",
        "settings",
        {
            "events": "detailed_annotations",
            "boundaries": "observed",
            "opening": "unknown",
            "identity": "match_default",
            "player_weight": 0.5,
            "repair_weight": 2.0,
        },
        {
            key: run["settings"][key]
            for key in (
                "events",
                "boundaries",
                "opening",
                "identity",
                "player_weight",
                "repair_weight",
            )
        },
    )
    result_sha = digest(
        {
            "points": [
                {key: value for key, value in row.items() if key != "point_id"}
                for row in points
            ],
            "options": options,
            "transitions": edges,
            "layer_count": run["layer_count"],
            "rejected_groups": run["rejected_groups"],
        }
    )
    comparison.check("run", "result_checksum", run["result_sha256"], result_sha)
    comparison.check(
        "run",
        "clip_inventory",
        sorted(reference["clip_ids"]),
        sorted({row["clip_id"] for row in points}),
    )

    frozen_points = {_point_key(row): row for row in reference["points"]}
    db_points = {_point_key(row): row for row in points}
    comparison.inventory("point_inventory", frozen_points, db_points)
    all_common = {row["id"]: row for row in common}
    allowed_points = set()
    expected_attempts = {}
    for key in frozen_points.keys() & db_points.keys():
        expected, stored = frozen_points[key], db_points[key]
        comparison.check(
            "point_projection",
            key,
            expected["projected"],
            stored["point_id"] is not None,
        )
        for field in ("option_indices", "member_source_event_ids"):
            comparison.check(
                "point_projection",
                (*key, field),
                expected[field],
                stored["evidence"][field],
            )
        comparison.inventory("point_fact_inventory", expected["facts"], stored["facts"])
        for field in sorted(expected["facts"].keys() & stored["facts"].keys()):
            comparison.check(
                "point_fact",
                (*key, field),
                expected["facts"][field],
                _fact(stored["facts"][field]),
            )
        comparison.inventory(
            "attempt_inventory", expected["attempts"], stored["attempts"]
        )
        for source in expected["attempts"].keys() & stored["attempts"].keys():
            expected_attempt, stored_attempt = (
                expected["attempts"][source],
                stored["attempts"][source],
            )
            comparison.check(
                "attempt_fact",
                (*key, source),
                expected_attempt,
                {
                    **stored_attempt,
                    "facts": {
                        field: _fact(fact)
                        for field, fact in stored_attempt["facts"].items()
                    },
                },
            )
            if (
                expected["projected"]
                and expected_attempt["same_point"]
                and source in expected["member_source_event_ids"]
            ):
                facts = expected_attempt["facts"]
                result = facts["result"]["confirmed"]
                expected_attempts[(stored["point_id"], source)] = {
                    "frame": expected_attempt["frame"],
                    "source_kind": "match_sequence",
                    "serve_number": facts["number"]["confirmed"],
                    "replay_index": facts["replay_index"]["confirmed"],
                    "result": result or "unknown",
                    "fault_cause": facts["fault_cause"]["confirmed"]
                    if result == "fault"
                    else None,
                }
        if expected["projected"]:
            common_row = all_common.get(stored["point_id"], {})
            columns = _point_columns(expected)
            comparison.check(
                "common_point",
                key,
                columns,
                {name: common_row.get(name) for name in columns},
            )
            comparison.check(
                "common_point",
                (*key, "members"),
                sorted(expected["member_source_event_ids"]),
                sorted(common_row.get("members", [])),
            )
            compare_common_events(
                comparison, key, expected["common_events"], common_row
            )
            allowed_points.add(stored["point_id"])
    comparison.check(
        "common_point", "untraced", [], sorted(all_common.keys() - allowed_points)
    )
    actual_attempts = {
        (row["point_id"], row["source_event_id"]): {
            key: value
            for key, value in row.items()
            if key not in ("point_id", "source_event_id")
        }
        for row in attempts
    }
    comparison.inventory("common_attempt", expected_attempts, actual_attempts)
    for key in expected_attempts.keys() & actual_attempts.keys():
        comparison.check(
            "common_attempt", key, expected_attempts[key], actual_attempts[key]
        )

    db_options = {row["option_index"]: row for row in options}
    frozen_options = {row["option_index"]: row for row in reference["options"]}
    comparison.inventory("option_inventory", frozen_options, db_options)
    for key in frozen_options.keys() & db_options.keys():
        stored = db_options[key]
        comparison.check(
            "option",
            key,
            frozen_options[key],
            {
                **{name: value for name, value in stored.items() if name != "evidence"},
                **stored["evidence"],
            },
        )

    db_edges = {_edge_key(row): row for row in edges}
    frozen_edges = {_edge_key(row): row for row in reference["transitions"]}
    comparison.inventory("transition_inventory", frozen_edges, db_edges)
    for key in frozen_edges.keys() & db_edges.keys():
        stored, expected = db_edges[key], frozen_edges[key]
        comparison.check(
            "transition",
            key,
            {name: value for name, value in expected.items() if name != "rejections"},
            {
                **{name: value for name, value in stored.items() if name != "evidence"},
                "cost": stored["evidence"]["cost"],
            },
        )
        comparison.check(
            "transition_rejections",
            key,
            sorted(expected["rejections"], key=canonical),
            sorted(stored["evidence"]["rejections"], key=canonical)
            if "rejections" in stored["evidence"]
            else None,
        )
    return {
        "reference_head": reference["reference_head"],
        "build_head": head,
        "reference_sha256": digest(reference),
        "result_sha256": result_sha,
        "clip_count": len(reference["clip_ids"]),
        "projection_rows": len(points),
        "common_points": len(common),
        "common_attempts": len(attempts),
        "options_by_status": dict(Counter(row["status"] for row in options)),
        "supported_edges": len(edges),
        "generated_edges": reference["generated_arcs"],
        "checked": dict(comparison.checked),
        "mismatches": dict(comparison.mismatches),
        "mismatch_examples": comparison.examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--owner", type=int, required=True)
    parser.add_argument("--sequence-run", type=int, required=True)
    parser.add_argument("--build-head", required=True)
    args = parser.parse_args()
    report = audit(
        json.loads(args.reference.read_bytes()),
        args.owner,
        args.sequence_run,
        args.build_head,
    )
    print(json.dumps(report, sort_keys=True, indent=2))
    return 42 if report["mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
