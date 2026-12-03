"""Read C14 reference units and evaluate the stored C21 statistic populations."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from assessment_archive import Row, SavedCondition
from assessment_inputs import ReferencePoint, read_reference
from sqlalchemy import Connection

from src.tennis_scene.analytics.comparison.report import index_cells
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics import aggregate_cells, statistics_input
from src.tennis_scene.analytics.statistics_attribution import Tables
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput

DEVELOPMENT = {"train": 47, "val": 11}
CONFIRMATION = {"test": 11}
ALL_CLIPS = DEVELOPMENT | CONFIRMATION
POINT_FIELDS = {
    "winner_side": "winner_side",
    "winner": "winner_team",
    "cause": "terminal_cause",
    "score_after": "score_after",
}


@dataclass(frozen=True)
class Reference(ReferencePoint):
    winner_side: int
    confidence: str


@dataclass(frozen=True)
class AssessmentScope:
    cells: dict[str, dict[str, dict[str, Row]]]
    points: dict[str, Row]
    depths: dict[str, dict[str, Row]]


def scoring_reference(
    db: Connection, directory: Path, settings: Row, *, phase: str
) -> tuple[dict[str, Reference], Row]:
    # The SQL, including C22's ledger and attempts queries, is restricted
    # before any rows reach Python. A phase cannot supply custom splits.
    splits = {"development": DEVELOPMENT, "confirmation": CONFIRMATION}[phase]
    points = read_reference(db, directory, settings, splits)
    context = json.loads((directory / "gt-ingest.json").read_bytes())
    release_sha = settings["terminal_gt_policy"]["gt_sha256"]
    rows = (
        db.exec_driver_sql(
            """
        SELECT c.clip_id, c.split, l.winner_side, l.winner_team,
               l.label_source_kind, l.confidence
        FROM point_outcome_gt_labels l
        JOIN point_outcome_gt_releases r ON r.id = l.release_id
        JOIN clips c ON c.id = l.clip_id
        WHERE c.match_context_id = %s AND c.split = ANY(%s)
          AND r.ingest_run_id = %s AND r.release_manifest_sha256 = %s
          AND r.gt_sha256 = %s
        ORDER BY c.clip_id
        """,
            (
                context["match_context_id"],
                list(splits),
                context["ingest_run_id"],
                V6_MANIFEST,
                release_sha,
            ),
        )
        .mappings()
        .all()
    )
    if len(rows) != len(points) or {row["clip_id"] for row in rows} != points.keys():
        raise ValueError(
            "C14 court-end labels and the reference ledger have different units"
        )
    reference = {}
    for row in rows:
        name = row["clip_id"]
        point = points[name]
        if (
            row["split"] != point.split
            or row["winner_team"] != point.winner
            or row["winner_side"] not in (-1, 1)
            or row["label_source_kind"] != point.cause_source
        ):
            raise ValueError(f"C14 label disagrees with the scoring ledger: {name}")
        reference[name] = Reference(
            point.split,
            point.winner,
            point.cause,
            point.cause_source,
            point.score_after,
            point.opening,
            point.terminal,
            row["winner_side"],
            row["confidence"],
        )
    provenance = {
        **context,
        "splits": splits,
        "release_manifest_sha256": V6_MANIFEST,
        "projects_sha256": settings["projects_sha256"],
        "terminal_gt_policy": settings["terminal_gt_policy"],
    }
    return reference, provenance


def _point_values(point: Row) -> Row:
    facts = point["facts"]
    return {
        **{key: facts[field]["confirmed"] for key, field in POINT_FIELDS.items()},
        "projection_key": point["projection_key"],
        "after_candidates": facts["score_after"]["candidates"],
        "holds": {
            key: facts[field]["hold_reason"]
            for key, field in POINT_FIELDS.items()
            if facts[field]["hold_reason"] is not None
        },
    }


def align_point(
    reference: ReferencePoint, points: Sequence[Row], options: Mapping[int, Row]
) -> Row:
    anchor = reference.opening if reference.opening is not None else reference.terminal
    matches = []
    if anchor is not None:
        for point in points:
            if not point["evidence"]["same_point"]:
                continue
            windows = [options[index] for index in point["evidence"]["option_indices"]]
            if windows and all(
                row["start_frame"] <= anchor < row["stop_frame"] for row in windows
            ):
                matches.append(point)
    aligned = matches[0] if len(matches) == 1 else None
    if aligned is None:
        if anchor is None:
            reason = "reference_anchor_missing"
        elif matches:
            reason = "multiple_observed_points"
        else:
            reason = "no_observed_point_at_anchor"
    else:
        reason = None
    terminal = (
        aligned["facts"]["point_end"]["confirmed"] if aligned is not None else None
    )
    return {
        "aligned": _point_values(aligned) if aligned is not None else None,
        "hold_reason": reason,
        "unmatched": [_point_values(point) for point in points if point is not aligned],
        "ends_before_reference_terminal": (
            terminal < reference.terminal
            if terminal is not None and reference.terminal is not None
            else None
        ),
        "score_stop_reasons": sorted(
            {
                hold
                for point in points
                if (hold := point["evidence"].get("score_hold_reason"))
            }
        ),
    }


def _verify_projection(
    tables: Tables, predictions: Row, expected_hash: str
) -> list[Row]:
    [run] = tables["match_sequence_runs"]
    if (
        predictions["result_sha256"] != expected_hash
        or run["result_sha256"] != expected_hash
    ):
        raise ValueError("Stored projected points disagree with the archived result")
    clips = {row["id"]: row["clip_id"] for row in tables["clips"]}
    events = {row["id"]: row["source_event_id"] for row in tables["ball_events"]}
    projections = [
        {
            "clip_id": clips[row["clip_id"]],
            "anchor_source_event_id": events[row["anchor_event_id"]]
            if row["anchor_event_id"] is not None
            else None,
            **{
                key: row[key]
                for key in (
                    "projection_key",
                    "anchor_frame",
                    "facts",
                    "attempts",
                    "evidence",
                )
            },
        }
        for row in tables["match_sequence_points"]
    ]

    def key(point: Row) -> tuple[str, str]:
        return point["clip_id"], point["projection_key"]

    if sorted(projections, key=key) != sorted(predictions["points"], key=key):
        raise ValueError("Saved and stored point projection values differ")
    return projections


def eligible_depths(
    data: StatisticsInput, clips: Mapping[int, str]
) -> dict[str, dict[str, Row]]:
    result: dict[str, dict[str, Row]] = defaultdict(dict)
    for shot in data.contacts:
        [view] = shot.views
        event = view.event
        if event["statistical_eligible"] is not True:
            continue
        name, event_id = clips[event["clip_id"]], event["source_event_id"]
        if event_id in result[name]:
            raise ValueError(f"Repeated detailed contact in {name}: {event_id}")
        geometry = shot.geometry
        result[name][event_id] = {
            "frame": event["frame"],
            "depth_m": geometry["landing_depth_m"] if geometry is not None else None,
            "depth_bin_hold": shot.bin_reasons.get("landing_depth"),
            "landing_missing_reason": (
                geometry["landing_missing_reason"]
                if geometry is not None
                else "geometry_missing"
            ),
        }
    return dict(result)


def load_scope(
    db: Connection,
    saved: SavedCondition,
    method: str,
    reference: Mapping[str, Reference],
    groups: Mapping[str, tuple[str, ...]],
) -> AssessmentScope:
    item = saved.receipt["methods"][method]
    scope = item["scope"]
    tables, policy = read_statistics_tables(
        db,
        scope["match_context_id"],
        saved.owner_team_id,
        ANNOTATED_SEQUENCE,
        None,
        None,
        V6_MANIFEST,
        comparison_estimator=method,
    )
    clips = {row["id"]: row["clip_id"] for row in tables["clips"]}
    labels = {row["clip_id"]: row["split"] for row in tables["clips"]}
    if (
        len(clips) != len(labels)
        or Counter(labels.values()) != ALL_CLIPS
        or any(labels.get(name) != row.split for name, row in reference.items())
        or "point_outcome_gt_labels" in tables
        or policy.outcome_gt is not None
    ):
        raise ValueError("Prediction inventory or reference isolation differs")
    rows = _verify_projection(tables, saved.predictions(method), scope["result_sha256"])
    options = {row["option_index"]: row for row in tables["match_sequence_options"]}
    by_clip = defaultdict(list)
    for row in rows:
        by_clip[row["clip_id"]].append(row)
    points = {
        name: align_point(ref, by_clip[name], options)
        for name, ref in reference.items()
    }
    data = statistics_input(tables, input_policy=policy)
    cell_scope = {
        "generation": item["evidence"]["statistics_generation"],
        "comparison_estimator": method,
        "mode": ANNOTATED_SEQUENCE,
        "input_policy": policy.to_record(),
    }
    indexes = {}
    for group, names in groups.items():
        subset = frozenset(key for key, name in clips.items() if name in names)
        cells = aggregate_cells(
            tables, data, scope=cell_scope, reference=True, clip_subset=subset
        )
        indexes[group] = index_cells(cells, tables, oracle=False)
    return AssessmentScope(indexes, points, eligible_depths(data, clips))
