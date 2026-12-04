"""Read the pinned scoring references and bind persisted observations to stable units."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from assessment_rules import fraction_record
from pilot import V6_MANIFEST
from sqlalchemy import Connection

from src.tennis_scene.analytics.comparison.inputs import CONTACT_TOLERANCE_FRAMES
from src.tennis_scene.analytics.point_outcome.auto_point import stored_outcome
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput
from src.tennis_scene.analytics.statistics_outcome_gt import (
    OutcomeGtPolicy,
    select_outcome_gt,
)
from src.tennis_scene.clip_studio.project import count_from_dict, count_to_dict
from src.utils.physics.ball.events import match_event_pairs


@dataclass(frozen=True)
class ReferencePoint:
    split: str
    winner: str
    cause: str | None
    cause_source: str
    score_after: Row | None
    opening: int | None
    terminal: int | None


def _rows(db: Connection, query: str, *params: Any) -> list[Row]:
    return [dict(row) for row in db.exec_driver_sql(query, params).mappings()]


def _score(value: Any) -> Row | None:
    return None if value is None else count_to_dict(count_from_dict(value))


def read_reference(
    db: Connection,
    directory: Path,
    settings: Row,
    splits: Mapping[str, int],
) -> dict[str, ReferencePoint]:
    context = json.loads((directory / "gt-ingest.json").read_bytes())
    context_id, ingest_id = context["match_context_id"], context["ingest_run_id"]
    [ingest] = _rows(
        db,
        """
        SELECT r.id, r.v4_manifest_sha256, r.projects_json_sha256
        FROM match_contexts m JOIN ingest_runs r ON r.id = m.ingest_run_id WHERE m.id = %s
        """,
        context_id,
    )
    if ingest != {
        "id": ingest_id,
        "v4_manifest_sha256": V6_MANIFEST,
        "projects_json_sha256": settings["projects_sha256"],
    }:
        raise ValueError("The reference scope differs from the pinned C14 ledger")
    split_filter = list(splits)
    gt = {
        "point_outcome_gt_releases": _rows(
            db,
            """
            SELECT id, gt_sha256 FROM point_outcome_gt_releases
            WHERE ingest_run_id = %s AND release_manifest_sha256 = %s
            """,
            ingest_id,
            V6_MANIFEST,
        ),
        "point_outcome_gt_labels": _rows(
            db,
            """
            SELECT l.* FROM point_outcome_gt_labels l JOIN clips c ON c.id = l.clip_id
            WHERE c.match_context_id = %s AND c.split = ANY(%s)
            """,
            context_id,
            split_filter,
        ),
        "point_outcome_gt_serve_attempts": _rows(
            db,
            """
            SELECT a.*, b.frame FROM point_outcome_gt_serve_attempts a
            JOIN clips c ON c.id = a.clip_id LEFT JOIN ball_events b ON b.id = a.ball_event_id
            WHERE c.match_context_id = %s AND c.split = ANY(%s)
            """,
            context_id,
            split_filter,
        ),
    }
    policy = OutcomeGtPolicy.from_json(settings["terminal_gt_policy"])
    if policy is None:
        raise ValueError(
            "Independent terminal scoring requires the registered C14 policy"
        )
    labels = select_outcome_gt(gt, policy)
    reference = {}
    for point in _rows(
        db,
        """
        SELECT c.clip_id, c.split, p.id, p.winner_team, p.score_source, p.score_after_json
        FROM points p JOIN clips c ON p.clip_id = c.id
        WHERE c.match_context_id = %s AND c.split = ANY(%s) ORDER BY c.clip_id
        """,
        context_id,
        split_filter,
    ):
        name = point["clip_id"]
        if (
            name in reference
            or point["score_source"] != "projects_json"
            or point["winner_team"] not in {"A", "B"}
        ):
            raise ValueError(f"Expected one frozen point and ledger winner in {name}")
        label = labels[point["id"]]
        reference[name] = ReferencePoint(
            point["split"],
            point["winner_team"],
            label.cause,
            label.ref.source_kind,
            _score(point["score_after_json"]),
            label.attempts[0]["frame"] if label.attempts else None,
            label.label["terminal_frame"],
        )
    if Counter(row.split for row in reference.values()) != dict(splits):
        raise ValueError(
            "Reference point counts differ from the registered scoring split"
        )
    return reference


def _match_point(
    boundary: str, ref: ReferencePoint, points: Sequence[Row]
) -> tuple[Row | None, str | None]:
    if boundary == "oracle_clip":
        if len(points) != 1:
            raise ValueError(
                "The oracle scope must contain one point per original clip"
            )
        return points[0], None
    if boundary != "observed":
        raise ValueError(f"Unknown point boundary: {boundary}")
    anchor = ref.opening if ref.opening is not None else ref.terminal
    if anchor is None:
        return None, "reference_anchor_missing"
    matches = [p for p in points if p["start_frame"] <= anchor <= p["end_frame"]]
    if len(matches) == 1:
        return matches[0], None
    return (
        None,
        "multiple_observed_points" if matches else "no_observed_point_at_anchor",
    )


def aligned_points(
    tables: Tables,
    boundary: str,
    reference: Mapping[str, ReferencePoint],
) -> dict[str, Row]:
    clips = {clip["id"]: clip for clip in tables["clips"]}
    predictions = {row["id"]: row for row in tables["point_outcome_predictions"]}
    by_clip: dict[int, list[Row]] = defaultdict(list)
    for point in tables["points"]:
        if clips[point["clip_id"]]["clip_id"] not in reference:
            continue
        prediction_id = point["outcome_prediction_id"]
        outcome = (
            stored_outcome(predictions[prediction_id])
            if prediction_id is not None
            else None
        )
        score = point["evidence_json"][SCORE_EVIDENCE]
        candidates = {
            count_from_dict(row["after"]["count"])
            for row in score.get("transitions", [])
        }
        by_clip[point["clip_id"]].append(
            {
                "point_key": point["point_key"],
                "start_frame": point["start_frame"],
                "end_frame": point["end_frame"],
                "winner": point["winner_team"],
                "cause": outcome.terminal_cause
                if outcome is not None and outcome.terminal_cause != "unknown"
                else None,
                "score_after": _score(point["score_after_json"]),
                "after_candidates": [
                    count_to_dict(count) for count in sorted(candidates, key=repr)
                ],
                "score_hold_reason": score.get("hold_reason"),
            }
        )
    result = {}
    for clip_id, clip in clips.items():
        name = clip["clip_id"]
        if name not in reference:
            continue
        ref = reference[name]
        if clip["split"] != ref.split:
            raise ValueError(
                f"Persisted split differs from the scoring reference for {name}"
            )
        points = by_clip[clip_id]
        match, hold = _match_point(boundary, ref, points)
        result[name] = {
            "aligned": match,
            "hold_reason": hold,
            "unmatched": [p for p in points if p is not match],
            "ends_before_reference_terminal": (
                match["end_frame"] < ref.terminal
                if match is not None and ref.terminal is not None
                else None
            ),
        }
    if result.keys() != reference.keys():
        raise ValueError("The Auto scopes are missing clips from the scoring reference")
    return result


def depth_units(data: StatisticsInput, tables: Tables) -> dict[str, dict[int, Row]]:
    clips = {row["id"]: row["clip_id"] for row in tables["clips"]}
    units: dict[str, dict[int, Row]] = defaultdict(dict)
    for shot in data.contacts:
        [event] = [view.event for view in shot.views]
        if event["statistical_eligible"] is not True:
            continue
        name, frame = clips[event["clip_id"]], event["frame"]
        if frame in units[name]:
            raise ValueError(f"Duplicate eligible shot at {name} frame {frame}")
        geometry = shot.geometry
        units[name][frame] = {
            "source_event_id": event["source_event_id"],
            "depth_m": geometry["landing_depth_m"] if geometry is not None else None,
            "landing_source": geometry["landing_source_kind"]
            if geometry is not None
            else None,
            "landing_missing_reason": geometry["landing_missing_reason"]
            if geometry is not None
            else "geometry_missing",
            "depth_bin_hold": shot.bin_reasons.get("landing_depth"),
        }
    return units


def event_lineage(
    alignment: Sequence[Row],
    diagnostic: Row,
) -> tuple[dict[tuple[int, str], int], set[tuple[int, str]]]:
    """Map original hypotheses to supported replay frames and to remaining holds."""
    targets = {
        (row["frame"], row["kind"]): row["supported"]
        for row in diagnostic["checked_destination_evidence"]
    }
    edits = {
        tuple(edit["original"]): edit
        for edit in diagnostic["edits"]
        if edit["original"] is not None
    }
    supported, held = {}, set()
    for row in alignment:
        original = (row["original_frame"], row["kind"])
        frame = row["selected_frame"]
        edit = edits.get(original)
        if edit is not None:
            if edit["action"] == "deleted":
                continue
            if edit["action"] == "shifted":
                frame = edit["after"][0]
        if frame is None or not targets[(frame, row["kind"])]:
            held.add(original)
        else:
            supported[original] = frame
    return supported, held


def compare_depth(
    control: Mapping[str, dict[int, Row]],
    trial: Mapping[str, dict[int, Row]],
    clips: Iterable[str],
    control_lineage: Mapping[str, Mapping[tuple[int, str], int]] | None,
    trial_lineage: Mapping[str, Mapping[tuple[int, str], int]] | None,
) -> Row:
    counts: Counter[str] = Counter()
    mapping = []
    for name in sorted(clips):
        old, new = control.get(name, {}), trial.get(name, {})
        if control_lineage is None or trial_lineage is None:
            matched = match_event_pairs(
                np.array(sorted(new), dtype=np.int64),
                np.array(sorted(old), dtype=np.int64),
                CONTACT_TOLERANCE_FRAMES,
            )
            frames = {int(left): int(right) for right, left in matched}
        else:
            base = {
                key: frame
                for key, frame in control_lineage[name].items()
                if key[1] == "shot"
            }
            modified = {
                key: frame
                for key, frame in trial_lineage[name].items()
                if key[1] == "shot"
            }
            if (
                set(base.values()) != old.keys()
                or not set(modified.values()) <= new.keys()
            ):
                raise ValueError(
                    f"The E shot lineage and persisted events differ for {name}"
                )
            frames = {base[key]: modified[key] for key in base.keys() & modified.keys()}
        counts["control_shots"] += len(old)
        counts["trial_shots"] += len(new)
        counts["new_shots"] += len(new) - len(frames)
        for frame, before in old.items():
            trial_frame = frames.get(frame)
            after = new[trial_frame] if trial_frame is not None else None
            before_depth = before["depth_m"]
            after_depth = after["depth_m"] if after is not None else None
            counts["control_depth"] += before_depth is not None
            counts["trial_depth_on_control"] += after_depth is not None
            counts["retained_depth"] += (
                before_depth is not None and after_depth is not None
            )
            mapping.append(
                {
                    "clip": name,
                    "control_frame": frame,
                    "trial_frame": trial_frame,
                    "control": before,
                    "trial": after,
                }
            )
    return {
        "coverage_relative": fraction_record(
            counts["retained_depth"], counts["control_depth"]
        ),
        "coverage_absolute_control": fraction_record(
            counts["control_depth"], counts["control_shots"]
        ),
        "coverage_absolute_trial": fraction_record(
            counts["trial_depth_on_control"], counts["control_shots"]
        ),
        "counts": dict(counts),
        "units": mapping,
    }
