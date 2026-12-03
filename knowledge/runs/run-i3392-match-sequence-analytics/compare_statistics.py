"""Record differences against the C14 C5 comparison and preserved C8 snapshots."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

C14_SHA = "20c7045f719b19f195a9dff9be16b7c6b9868f6c6f0f6b325ff8e31f353404e1"
C8_GENERATION = "geometry-max"
GEOMETRY = "conditional.landing_geometry_out_rate"
FILTER_SCOPE = {"generation", "mode", "input_policy", "confirmation_evidence"}
COUNTS = (
    "value",
    "lower_bound",
    "upper_bound",
    "numerator",
    "denominator",
    "candidate_count",
    "unknown_count",
    "estimate_kind",
    "status",
)
Row = dict[str, Any]
Key = tuple[str, str, str, str, str, str]
REASON_GROUPS = ("unknown", "excluded", "routes")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _open_db(env: str) -> psycopg.Connection:
    return psycopg.connect(
        os.environ[env].replace("postgresql+psycopg://", "postgresql://", 1),
        row_factory=dict_row,
    )


def _anchors(
    connection: psycopg.Connection, match_id: int
) -> dict[str, tuple[str, str | None, int | None]]:
    rows = connection.execute(
        """
        SELECT DISTINCT ON (p.id) p.id::text AS point_id, c.clip_id, e.source_event_id, e.frame
        FROM points p
        JOIN clips c ON c.id = p.clip_id AND c.owner_team_id = p.owner_team_id
        LEFT JOIN ball_events e ON e.point_id = p.id AND e.owner_team_id = p.owner_team_id
          AND e.in_point AND e.adopted_in_v4 IS TRUE AND e.subtype IN ('serve_overhead', 'serve_underhand')
        WHERE p.match_context_id = %s
        ORDER BY p.id, e.frame, e.source_event_id
        """,
        (match_id,),
    ).fetchall()
    return {
        row["point_id"]: (row["clip_id"], row["source_event_id"], row["frame"])
        for row in rows
    }


def _key(row: Row, subject: str) -> Key:
    return (
        row["metric_id"],
        row["definition_version"],
        row["subject_type"],
        subject,
        canonical(
            {
                key: value
                for key, value in row["filters"].items()
                if key not in FILTER_SCOPE
            }
        ),
        row["bin_version"] or "",
    )


def _subject(
    row: Row,
    point_keys: dict[str, str],
    identity_map: dict[str, str] | None,
) -> str:
    subject = row["subject_id"]
    if row["subject_type"] == "point":
        return point_keys[subject]
    if row["subject_type"] in ("pair", "player"):
        names = (
            json.loads(subject)
            if subject.startswith("[") and row["subject_type"] == "pair"
            else [subject]
        )
        if identity_map is not None:
            names = [identity_map.get(name, f"auto_link:{name}") for name in names]
        return "+".join(sorted(names))
    return subject


def _unique(entries: list[tuple[Key, Row]]) -> dict[Key, Row]:
    rows = dict(entries)
    if len(rows) != len(entries):
        raise ValueError("Multiple metric cells share a comparison key")
    return rows


def _c5(oracle: Row, mode: str) -> dict[Key, Row]:
    groups = oracle["metrics"]
    rows = [
        (
            _key(
                {
                    **cell,
                    "metric_id": metric,
                    "definition_version": group["definition_version"],
                },
                cell["subject_id"],
            ),
            cell["cells"][mode],
        )
        for metric, group in groups.items()
        for cell in group["cells"]
        if mode in cell["cells"]
    ]
    rows.extend(
        (
            _key(
                {
                    **cell,
                    "definition_version": groups[cell["metric_id"]][
                        "definition_version"
                    ],
                },
                cell["subject_id"],
            ),
            cell["cells"][mode],
        )
        for cell in oracle["non_common_cells"]
        if mode in cell["cells"] and cell["metric_id"] in groups
    )
    return _unique(rows)


def _c8() -> tuple[list[Row], dict[str, tuple[str, str | None, int | None]]]:
    with _open_db("C14_DEMO_DB_URL") as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        rows = connection.execute("""
            SELECT id, match_context_id, metric_id, definition_version, subject_type,
                   subject_id, filters, bin_version, numerator, denominator, value, candidate_count,
                   resolved_count, unknown_count, excluded_by_reason, status, source_ids,
                   estimate_kind, lower_bound, upper_bound
            FROM metric_snapshots
            WHERE filters#>>'{input_policy,geometry_line_call_reference}' = 'true' AND NOT archived
            ORDER BY id
            """).fetchall()
        [match_id] = set(row["match_context_id"] for row in rows)
        anchors = _anchors(connection, match_id)
    return rows, anchors


def _reason_evidence(row: Row) -> Row:
    confirmation = row.get(
        "confirmation_evidence", row.get("filters", {}).get("confirmation_evidence", {})
    )
    routes = confirmation.get("by_route", {})
    unknown: Counter[str] = Counter()
    for route in routes.values():
        unknown.update(route.get("unknown_by_reason", {}))
    return {
        "unknown": row.get("unknown_by_reason", dict(unknown)),
        "excluded": row["excluded_by_reason"],
        "routes": {
            name: [route["candidates"], route["adopted"]]
            for name, route in routes.items()
        },
    }


def _reason_changes(reference: Row | None, sequence: Row | None) -> Row:
    changes = {}
    for field in REASON_GROUPS:
        old = reference[field] if reference is not None else {}
        new = sequence[field] if sequence is not None else {}
        changes[field] = [
            [key, old.get(key), new.get(key)]
            for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)
        ]
    return changes


def _write_chunks(
    out: Path, name: str, rows: list[list[Any]], header: tuple[str, ...]
) -> None:
    for start in range(0, len(rows), 400):
        with (out / f"{name}-{1 + start // 400:02}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows[start : start + 400])


def _differences(
    mode: str,
    baseline: dict[Key, Row],
    current: dict[Key, Row],
    out: Path,
    reasons: dict[str, int],
) -> Row:
    rows = []
    by_metric: dict[str, Counter[str]] = {}
    for key in sorted(baseline.keys() | current.keys()):
        old, new = baseline.get(key), current.get(key)
        metric, _, subject_type, subject, *_ = key
        counts = by_metric.setdefault(metric, Counter())
        counts["reference_cells"] += int(old is not None)
        counts["sequence_cells"] += int(new is not None)
        counts["reference_with_denominator"] += int(bool(old and old["denominator"]))
        counts["sequence_with_denominator"] += int(bool(new and new["denominator"]))
        before = [old[field] for field in COUNTS] if old is not None else None
        after = [new[field] for field in COUNTS] if new is not None else None
        old_reason = _reason_evidence(old) if old is not None else None
        new_reason = _reason_evidence(new) if new is not None else None
        if before == after and old_reason == new_reason:
            continue
        counts["changed"] += 1
        counts["changed_values_or_counts"] += int(before != after)
        if old is None:
            category = "sequence_only"
        elif new is None:
            category = "reference_only"
        else:
            category = "matched"
        counts[category] += 1
        flags = []
        if subject_type == "team" and metric != "point.played_count":
            flags.append("sequence_absolute_team_unanchored")
        if subject_type == "point" and "@" in subject:
            flags.append("unmatched_opening_event")
        detail = canonical(
            {
                "changes": _reason_changes(old_reason, new_reason),
                "category": category,
                "notes": flags,
            }
        )
        reason_id = reasons.setdefault(detail, len(reasons) + 1)
        rows.append([*key, canonical(before), canonical(after), reason_id])
    _write_chunks(
        out,
        mode,
        rows,
        (
            "metric_id",
            "definition_version",
            "subject_type",
            "subject_id",
            "filters",
            "bin_version",
            "reference_cell",
            "sequence_cell",
            "reason_id",
        ),
    )
    return {
        "reference_cells": len(baseline),
        "sequence_cells": len(current),
        "changed": len(rows),
        "by_metric": {
            metric: dict(counts) for metric, counts in sorted(by_metric.items())
        },
    }


def _write_reasons(out: Path, reasons: dict[str, int]) -> None:
    labels: dict[str, int] = {}
    rows = []
    for detail, reason_id in reasons.items():
        reason = json.loads(detail)
        columns = [
            [
                [labels.setdefault(label, len(labels) + 1), before, after]
                for label, before, after in reason["changes"][group]
            ]
            for group in REASON_GROUPS
        ]
        rows.append(
            [
                reason_id,
                reason["category"],
                " ".join(reason["notes"]),
                *(canonical(column) if column else "" for column in columns),
            ]
        )
    _write_chunks(
        out, "reasons", rows, ("reason_id", "category", "notes", *REASON_GROUPS)
    )
    _write_chunks(
        out,
        "reason-labels",
        [[key, name] for name, key in labels.items()],
        ("label_id", "label"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c14", type=Path, required=True)
    parser.add_argument("--c21", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.c14.read_bytes()
    if sha256(raw).hexdigest() != C14_SHA:
        raise ValueError("C14 comparison SHA-256 differs from the published reference")
    oracle = json.loads(raw)["oracle"]
    final = args.c21.read_bytes()
    sequence = json.loads(final)
    all_rows, old_anchors = _c8()
    with _open_db("DATABASE_URL") as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        anchors = _anchors(connection, sequence["match_context_id"])
    aligned = set(old_anchors.values())
    point_keys = {
        key: clip
        if item in aligned and event is not None
        else f"{clip}@{event}:{frame}"
        for key, item in anchors.items()
        for clip, event, frame in [item]
    }
    c8_point_keys = {key: clip for key, (clip, _, _) in old_anchors.items()}
    identities = oracle["component_accuracy"]["identity"][
        "auto_to_reference_train_mapping"
    ]
    c21 = _unique(
        [
            (_key(row, _subject(row, point_keys, identities)), row)
            for row in sequence["metric_snapshots"]
        ]
    )
    c8 = _unique(
        [(_key(row, _subject(row, c8_point_keys, None)), row) for row in all_rows]
    )
    c21_main = {key: row for key, row in c21.items() if key[0] != GEOMETRY}
    if (
        len({key[0] for key in c21}) != 32
        or len({key[0] for key in c21_main}) != 31
        or len(c8) != 1646
    ):
        raise ValueError("Unexpected C5/C8 metric inventory")
    reasons: dict[str, int] = {}
    args.out.mkdir(exist_ok=False, parents=True)
    summary = {
        mode: _differences(f"c5-{mode}", _c5(oracle, mode), c21_main, args.out, reasons)
        for mode in ("hybrid", "gt", "auto")
    }
    summary["c8"] = _differences("c8", c8, c21, args.out, reasons)
    _write_reasons(args.out, reasons)
    report = {
        "c14_comparison_sha256": C14_SHA,
        "sequence_statistics_sha256": sha256(final).hexdigest(),
        "c8_selection": C8_GENERATION,
        "cell_value_order": list(COUNTS),
        "reason_value_order": ["label_id", "reference", "sequence"],
        "comparisons": summary,
        "point_alignment": {
            "matched": sum(value in aligned for value in anchors.values()),
            "sequence_points": len(anchors),
        },
    }
    (args.out / "summary.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
