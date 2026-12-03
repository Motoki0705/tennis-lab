"""Score the stored development points and audit the two pilot control streams."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from pilot import (
    SETTINGS,
    SETTINGS_SHA256,
    V6_IDENTITY_LINKS,
    V6_MANIFEST,
    V6_SUMS,
    _control_gate,
    _registered_conditions,
)
from sqlalchemy import Connection
from summarize import _read_case

from src.tennis_scene.analytics.comparison.inputs import CONTACT_TOLERANCE_FRAMES
from src.tennis_scene.analytics.db.auto_points import point_frames
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.ingest.auto import (
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.point_outcome.auto_point import (
    BOUNDARY_KINDS,
    BoundaryKind,
    infer_points,
    replay_contacts,
    stored_outcome,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.tennis_scene.analytics.point_outcome.stored import observed_point_index
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.analytics.statistics_outcome_gt import (
    OutcomeGtPolicy,
    select_outcome_gt,
)
from src.tennis_scene.ball_events.rules import EventKind

Row = dict[str, Any]
Contact = tuple[int, EventKind]


@dataclass(frozen=True)
class ReferencePoint:
    split: str
    winner_team: str
    cause: str | None
    cause_source: str
    opening: int | None
    terminal: int | None
    coverage: list[list[int]]
    annotated_bounces: tuple[Row, ...]


def rows(db: Connection, statement: str, *parameters: Any) -> list[Row]:
    return [dict(row) for row in db.exec_driver_sql(statement, parameters).mappings()]


def reference_points(
    db: Connection,
    control: Path,
    policy: OutcomeGtPolicy,
    projects_hash: str,
) -> dict[str, ReferencePoint]:
    context = json.loads((control / "gt-ingest.json").read_bytes())
    context_id = context["match_context_id"]
    [run] = rows(
        db,
        """
        SELECT r.id, r.v4_manifest_sha256, r.projects_json_sha256
        FROM ingest_runs r JOIN match_contexts m ON m.ingest_run_id = r.id WHERE m.id = %s
    """,
        context_id,
    )
    if run != {
        "id": context["ingest_run_id"],
        "v4_manifest_sha256": V6_MANIFEST,
        "projects_json_sha256": projects_hash,
    }:
        raise ValueError("The evaluation DB is not the frozen C14 GT ingest")
    truth = rows(
        db,
        """
        SELECT c.clip_id, c.split, p.id, p.winner_team, p.score_source, s.coverage
        FROM clips c JOIN points p ON p.clip_id = c.id
        JOIN event_streams s ON s.clip_id = c.id AND s.source_kind = 'annotation'
        WHERE c.match_context_id = %s AND c.split IN ('train', 'val') ORDER BY c.clip_id
    """,
        context_id,
    )
    gt = {
        "point_outcome_gt_releases": rows(
            db,
            """
            SELECT id, gt_sha256 FROM point_outcome_gt_releases
            WHERE ingest_run_id = %s AND release_manifest_sha256 = %s
        """,
            run["id"],
            V6_MANIFEST,
        ),
        "point_outcome_gt_labels": rows(
            db,
            """
            SELECT l.* FROM point_outcome_gt_labels l JOIN clips c ON c.id = l.clip_id
            WHERE c.match_context_id = %s AND c.split IN ('train', 'val')
        """,
            context_id,
        ),
        "point_outcome_gt_serve_attempts": rows(
            db,
            """
            SELECT a.*, b.frame FROM point_outcome_gt_serve_attempts a
            JOIN clips c ON c.id = a.clip_id LEFT JOIN ball_events b ON b.id = a.ball_event_id
            WHERE c.match_context_id = %s AND c.split IN ('train', 'val')
        """,
            context_id,
        ),
    }
    labels = select_outcome_gt(gt, policy)
    annotated_bounces: dict[str, list[Row]] = defaultdict(list)
    for event in rows(
        db,
        """
        SELECT c.clip_id, b.frame, b.in_point, b.adopted_in_v4, b.excluded_reason
        FROM clips c JOIN ball_events b ON b.clip_id = c.id
        WHERE c.match_context_id = %s AND c.split IN ('train', 'val')
            AND b.event_source = 'annotation' AND b.kind = 'bounce'
        ORDER BY c.clip_id, b.frame, b.id
    """,
        context_id,
    ):
        annotated_bounces[event.pop("clip_id")].append(event)
    by_clip = {}
    for point in truth:
        label = labels[point["id"]]
        if point["score_source"] != "projects_json" or point["winner_team"] not in {
            "A",
            "B",
        }:
            raise ValueError(f"Missing frozen C14 ledger winner: {point['clip_id']}")
        by_clip[point["clip_id"]] = ReferencePoint(
            point["split"],
            point["winner_team"],
            label.cause,
            label.ref.source_kind,
            label.attempts[0]["frame"] if label.attempts else None,
            label.label["terminal_frame"],
            point["coverage"],
            tuple(annotated_bounces[point["clip_id"]]),
        )
    if len(truth) != len(by_clip) or Counter(p.split for p in by_clip.values()) != {
        "train": 47,
        "val": 11,
    }:
        raise ValueError(
            "Expected one C14 reference point for each of the 58 development clips"
        )
    return by_clip


def primary_index(
    boundary: BoundaryKind, reference: ReferencePoint, bounds: Sequence[tuple[int, int]]
) -> int | None:
    if boundary == "oracle_clip":
        if len(bounds) != 1:
            raise ValueError("An oracle clip must contain exactly one point")
        return 0
    return observed_point_index(bounds, reference.opening, reference.terminal)


def stored_points(
    db: Connection,
    document: Row,
    boundary: BoundaryKind,
    reference: dict[str, ReferencePoint],
) -> tuple[dict[str, list[Row]], dict[str, str | None]]:
    context = document["contexts"][boundary]
    [run] = rows(
        db,
        """
        SELECT r.id, r.v4_manifest_sha256, r.summary_json->>'input_mode' AS mode,
            r.summary_json->>'condition_sha256' AS condition,
            r.summary_json#>>'{point_inference,boundaries}' AS boundaries,
            r.summary_json->>'score_gap_before_clip' AS score_gap
        FROM ingest_runs r JOIN match_contexts m ON m.ingest_run_id = r.id WHERE m.id = %s
    """,
        context["match_context_id"],
    )
    if (
        run
        != {
            "id": context["ingest_run_id"],
            "v4_manifest_sha256": V6_MANIFEST,
            "mode": "auto",
            "condition": document["condition_sha256"],
            "boundaries": boundary,
            "score_gap": document["score_gap_before_clip"],
        }
        or context["input_policy"]["outcome_gt"] is not None
    ):
        raise ValueError(
            f"Stored Auto ingest disagrees with the result receipt: {context}"
        )
    by_clip: dict[str, list[Row]] = defaultdict(list)
    clip_hold = {}
    for row in rows(
        db,
        """
        SELECT c.clip_id, c.split, c.metadata_json#>>'{point_inference,missing_reason}' AS clip_hold,
            p.point_key, p.start_frame, p.end_frame, p.winner_team,
            p.evidence_json->>'winner_team_missing_reason' AS winner_hold,
            row_to_json(q) AS prediction
        FROM clips c LEFT JOIN points p ON p.clip_id = c.id
        LEFT JOIN point_outcome_predictions q ON q.id = p.outcome_prediction_id
        WHERE c.match_context_id = %s AND c.split IN ('train', 'val')
        ORDER BY c.clip_id, p.start_frame, p.id
    """,
        context["match_context_id"],
    ):
        name = row["clip_id"]
        if row["split"] != reference[name].split:
            raise ValueError(f"Pilot split disagrees with C14: {name}")
        clip_hold[name] = row["clip_hold"]
        points = by_clip[name]
        if row["point_key"] is not None:
            points.append({**row, "outcome": stored_outcome(row["prediction"])})
    points = [point for group in by_clip.values() for point in group]
    report = document["reports"][boundary]
    if (
        by_clip.keys() != reference.keys()
        or len(points) != report["points"]
        or (
            sum(point["winner_team"] is not None for point in points)
            != report["resolved_winners"]
        )
    ):
        raise ValueError(f"Point counts disagree with the pilot receipt: {context}")
    return by_clip, clip_hold


def score_points(
    boundary: BoundaryKind,
    reference: dict[str, ReferencePoint],
    by_clip: dict[str, list[Row]],
) -> tuple[Row, dict[str, Row]]:
    counts: Counter[str] = Counter()
    aligned = {}
    for clip, truth in reference.items():
        points = by_clip[clip]
        index = primary_index(
            boundary, truth, [(p["start_frame"], p["end_frame"]) for p in points]
        )
        if index is not None:
            aligned[clip] = points[index]
        for i, point in enumerate(points):
            cause = point["outcome"].terminal_cause
            for field, prediction, expected in (
                ("winner", point["winner_team"], truth.winner_team),
                ("cause", None if cause == "unknown" else cause, truth.cause),
            ):
                if prediction is None:
                    continue
                counts[f"{field}_confirmed"] += 1
                if i == index and expected is not None:
                    counts[f"{field}_scored"] += 1
                    counts[f"{field}_wrong"] += prediction != expected
    result: Row = {
        "clips": len(reference),
        "aligned_points": len(aligned),
        "winner_reference": len(reference),
        "cause_reference": sum(truth.cause is not None for truth in reference.values()),
    }
    for field in ("winner", "cause"):
        confirmed, scored, wrong = (
            counts[f"{field}_{key}"] for key in ("confirmed", "scored", "wrong")
        )
        result.update(
            {
                f"{field}_confirmed": confirmed,
                f"{field}_scored": scored,
                f"{field}_wrong": wrong,
                f"{field}_unscorable": confirmed - scored,
                f"{field}_wrong_pct": round(100 * wrong / scored, 4)
                if scored
                else None,
            }
        )
    return result, aligned


def control_events(
    db: Connection, document: Row, boundary: BoundaryKind
) -> dict[str, dict[Contact, Row]]:
    by_clip: dict[str, dict[Contact, Row]] = defaultdict(dict)
    for row in rows(
        db,
        """
        SELECT c.clip_id, c.fps, s.input_sha256 AS observation, b.source_event_id, b.frame,
            b.time_s, b.kind, b.statistical_eligible AS eligible, b.confidence,
            b.provenance_json->'event_evidence' AS evidence
        FROM clips c JOIN event_streams s ON s.clip_id = c.id
        LEFT JOIN ball_events b ON b.event_stream_id = s.id
        WHERE c.match_context_id = %s AND c.split IN ('train', 'val') AND s.source_kind = 'rule'
        ORDER BY c.clip_id, b.frame, b.kind
    """,
        document["contexts"][boundary]["match_context_id"],
    ):
        name = row["clip_id"]
        if (
            row["observation"]
            != document["diagnostic_by_clip"][name]["observation_sha256"]
        ):
            raise ValueError(
                f"Rule observations disagree with the pilot receipt: {name}"
            )
        events = by_clip[name]
        if row["source_event_id"] is not None:
            events[row["frame"], row["kind"]] = row
    receipts = document["diagnostic_by_clip"]
    if by_clip.keys() != receipts.keys() or any(
        len(events) != receipts[clip]["selected_contacts"]
        or sum(e["eligible"] for e in events.values())
        != receipts[clip]["eligible_contacts"]
        for clip, events in by_clip.items()
    ):
        raise ValueError("Control event counts disagree with the pilot receipt")
    return by_clip


def evidence_signature(row: Row) -> tuple[Any, ...]:
    return row["eligible"], row["confidence"], row["evidence"]


def nearby_events(events: dict[Contact, Row], deciding: Row, terminal: Row) -> str:
    fps = deciding["fps"]
    start = min(deciding["frame"], terminal["frame"] - fps)
    end = terminal["frame"] + fps
    return "; ".join(
        f"{e['kind']}@{e['frame']}f/{e['time_s']:.3f}s "
        + ("supported" if e["eligible"] else "unsupported")
        + (f" ({', '.join(e['evidence']['flags'])})" if e["evidence"]["flags"] else "")
        for e in events.values()
        if start <= e["frame"] <= end
    )


def has_contact_match(event: Row, contacts: Iterable[Contact]) -> bool:
    return any(
        kind == event["kind"]
        and abs(frame - event["frame"]) <= CONTACT_TOLERANCE_FRAMES
        for frame, kind in contacts
    )


def compare_controls(
    reference: dict[str, ReferencePoint],
    controls: dict[
        tuple[str, BoundaryKind], tuple[dict[str, Row], dict[str, str | None]]
    ],
    ball_events: dict[str, dict[str, dict[Contact, Row]]],
) -> tuple[list[Row], dict[tuple[BoundaryKind, str], tuple[Row, Row, Contact | None]]]:
    comparisons = []
    discordant = {}
    for boundary in BOUNDARY_KINDS:
        b_points, b_clip_hold = controls["B-control", boundary]
        e_points, e_clip_hold = controls["E-control", boundary]
        for clip, truth in reference.items():
            b, e = b_points.get(clip, {}), e_points.get(clip, {})
            row = {
                "boundary": boundary,
                "clip_id": clip,
                "split": truth.split,
                "gt_opening_frame": truth.opening,
                "gt_terminal_frame": truth.terminal,
            }
            for label, point, clip_hold in (
                ("b", b, b_clip_hold),
                ("e", e, e_clip_hold),
            ):
                outcome = point.get("outcome")
                row.update(
                    {
                        f"{label}_point_key": point.get("point_key"),
                        f"{label}_winner": point.get("winner_team"),
                        f"{label}_winner_hold": point.get("winner_hold")
                        if point
                        else clip_hold[clip] or "unmatched_segment",
                        f"{label}_cause": outcome.terminal_cause if outcome else None,
                        f"{label}_rule_hold": outcome.hold_reason if outcome else None,
                        f"{label}_terminal_frame": outcome.terminal_frame
                        if outcome
                        else None,
                    }
                )
            row.update(
                dict.fromkeys(
                    (
                        "b_deciding_contact",
                        "b_terminal_event",
                        "b_terminal_has_e_match_within_2f",
                        "b_terminal_has_supported_e_match_within_2f",
                        "b_post_net_bounce_frame",
                        "b_post_net_bounce_in_annotation_coverage",
                        "b_post_net_bounce_has_e_match_within_2f",
                        "b_post_net_bounce_has_supported_e_match_within_2f",
                        "annotation_bounce_frame",
                        "annotation_bounce_in_point",
                        "annotation_bounce_adopted",
                        "annotation_bounce_excluded_reason",
                        "b_terminal_neighborhood",
                        "e_terminal_neighborhood",
                        "replay_b_selection_reproduces_b",
                        "e_plus_bounce_cause",
                        "e_plus_bounce_hold",
                        "e_plus_bounce_recovers_b_cause_and_side",
                    )
                )
            )
            if b.get("winner_team") is not None and e.get("winner_team") is None:
                b_events, e_events = (
                    ball_events[axis][clip] for axis in ("B-control", "E-control")
                )
                supported_e = {key for key, event in e_events.items() if event["eligible"]}
                by_id = {event["source_event_id"]: event for event in b_events.values()}
                outcome = b["outcome"]
                deciding, terminal = (
                    by_id[key]
                    for key in (
                        outcome.deciding_contact_event_id,
                        outcome.terminal_event_id,
                    )
                )

                bounce_key = None
                if outcome.terminal_cause == "net_error":
                    [bounce] = [
                        by_id[key]
                        for key in outcome.evidence_event_ids
                        if by_id[key]["kind"] == "bounce"
                        and by_id[key]["frame"] > terminal["frame"]
                    ]
                    bounce_found = has_contact_match(bounce, e_events)
                    annotation = min(
                        (
                            a
                            for a in truth.annotated_bounces
                            if has_contact_match(bounce, [(a["frame"], "bounce")])
                        ),
                        key=lambda a, frame=bounce["frame"]: abs(a["frame"] - frame),
                        default={},
                    )
                    row.update(
                        {
                            "b_post_net_bounce_frame": bounce["frame"],
                            "b_post_net_bounce_in_annotation_coverage": any(
                                start <= bounce["frame"] < end
                                for start, end in truth.coverage
                            ),
                            "b_post_net_bounce_has_e_match_within_2f": bounce_found,
                            "b_post_net_bounce_has_supported_e_match_within_2f": has_contact_match(
                                bounce, supported_e
                            ),
                            "annotation_bounce_frame": annotation.get("frame"),
                            "annotation_bounce_in_point": annotation.get("in_point"),
                            "annotation_bounce_adopted": annotation.get(
                                "adopted_in_v4"
                            ),
                            "annotation_bounce_excluded_reason": annotation.get(
                                "excluded_reason"
                            ),
                        }
                    )
                    if not bounce_found:
                        bounce_key = bounce["frame"], "bounce"
                discordant[boundary, clip] = (row, b, bounce_key)
                row.update(
                    {
                        "b_deciding_contact": deciding["source_event_id"],
                        "b_terminal_event": terminal["source_event_id"],
                        "b_terminal_has_e_match_within_2f": has_contact_match(
                            terminal, e_events
                        ),
                        "b_terminal_has_supported_e_match_within_2f": has_contact_match(
                            terminal, supported_e
                        ),
                        "b_terminal_neighborhood": nearby_events(
                            b_events, deciding, terminal
                        ),
                        "e_terminal_neighborhood": nearby_events(
                            e_events, deciding, terminal
                        ),
                    }
                )
            comparisons.append(row)
    return comparisons, discordant


def check_contact_selection(
    release: Path,
    reference: dict[str, ReferencePoint],
    ball_events: dict[str, dict[str, dict[Contact, Row]]],
    discordant: dict[tuple[BoundaryKind, str], tuple[Row, Row, Contact | None]],
) -> None:
    """Probe the cause without changing or persisting any pilot prediction."""
    if sha256((release / "SHA256SUMS").read_bytes()).hexdigest() != V6_SUMS:
        raise ValueError("The diagnostic requires C14's pinned V6 release")
    settings = read_settings(SETTINGS)
    if settings.sha256 != SETTINGS_SHA256:
        raise ValueError("The diagnostic requires C14's pinned match settings")
    identity = (
        release.with_name("multiview-v6-identity") / V6_MANIFEST / "match_default"
    )
    sidecars = read_auto_identities(identity, V6_IDENTITY_LINKS, V6_MANIFEST)
    source = read_auto_release(
        release, V6_MANIFEST, settings, sidecars, development=True
    )
    profile = resolve_profile(
        dataset_id=source.dataset_id,
        sport_type=settings.match.to_dict()["rules"]["type"],
    )
    clips = {clip.clip.clip_id: clip for clip in source.clips}
    if clips.keys() != reference.keys():
        raise ValueError("Diagnostic observations and development reference differ")

    def replay(
        boundary: BoundaryKind, clip: str, keys: Sequence[Contact]
    ) -> PointOutcome | None:
        observed = clips[clip].observed
        stream = replay_contacts(observed, keys)
        inferences = infer_points(
            observed.hitter_scene(),
            observed.trajectory(stream_coverage(stream)),
            stream,
            match_format=settings.match_format,
            profile=profile,
            boundaries=boundary,
        )
        index = primary_index(
            boundary, reference[clip], [point_frames(p) for p in inferences]
        )
        return inferences[index].outcome if index is not None else None

    for (boundary, clip), (row, b_point, bounce) in discordant.items():
        b, e = (ball_events[axis][clip] for axis in ("B-control", "E-control"))
        if (
            clips[clip].observed.observation_sha256
            != next(iter(b.values()))["observation"]
        ):
            raise ValueError(
                f"Diagnostic observations differ from the saved control: {clip}"
            )
        b_outcome = b_point["outcome"]
        row["replay_b_selection_reproduces_b"] = (
            replay(boundary, clip, tuple(b)) == b_outcome
        )
        if bounce is not None:
            added = replay(boundary, clip, (*e, bounce))
            row["e_plus_bounce_cause"] = added.terminal_cause if added else None
            row["e_plus_bounce_hold"] = (
                added.hold_reason if added else "unmatched_segment"
            )
            row["e_plus_bounce_recovers_b_cause_and_side"] = added is not None and (
                added.terminal_cause,
                added.winner_side,
            ) == (b_outcome.terminal_cause, b_outcome.winner_side)


def write_csv(path: Path, records: list[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "pilot", "release", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    hashes = _control_gate(args.control)
    case_list, plan = _registered_conditions()
    plan.pop("execution_head")
    benchmark = json.loads((args.control / "comparison.json").read_bytes())["oracle"]
    policy = OutcomeGtPolicy.from_json(benchmark["terminal_gt_policy"])
    if policy is None:
        raise ValueError("The frozen C14 report has no outcome GT policy")

    gt_engine = analytics_engine(os.environ["C14_DATABASE_URL"])
    pilot_engine = analytics_engine()
    with gt_engine.connect().execution_options(
        postgresql_readonly=True, isolation_level="REPEATABLE READ"
    ) as gt:
        truth = reference_points(
            gt, args.control, policy, benchmark["projects_json_sha256"]
        )
    scores = []
    controls = {}
    ball_events = {}
    control_observations = {}
    with pilot_engine.connect().execution_options(
        postgresql_readonly=True, isolation_level="REPEATABLE READ"
    ) as db:
        for case in case_list:
            doc, raw_hash = _read_case(args.pilot, case)
            if (
                any(
                    doc["execution"][key] != value
                    for key, value in (plan | hashes).items()
                )
                or doc["diagnostic_by_clip"].keys() != truth.keys()
                or doc["condition_sha256"]
                != digest_json(
                    {
                        "condition": asdict(case),
                        **doc["execution"],
                        **doc["fixed_inputs"],
                    }
                )
            ):
                raise ValueError(
                    f"Record differs from the registered development run: {case.label}"
                )
            for boundary in BOUNDARY_KINDS:
                points, clip_hold = stored_points(db, doc, boundary, truth)
                score, aligned = score_points(boundary, truth, points)
                scores.append(
                    {
                        **asdict(case),
                        "boundary": boundary,
                        "raw_result_sha256": raw_hash,
                        **score,
                    }
                )
                if case.axis == case.control and case.seed == 42:
                    controls[case.axis, boundary] = aligned, clip_hold
            if case.axis == case.control and case.seed == 42:
                ball_events[case.axis] = control_events(db, doc, "oracle_clip")
                if ball_events[case.axis] != control_events(db, doc, "observed"):
                    raise ValueError(
                        f"Control contact evidence differs between boundaries: {case.label}"
                    )
                control_observations[case.axis] = {
                    name: row["observation_sha256"]
                    for name, row in doc["diagnostic_by_clip"].items()
                }
    gt_engine.dispose()
    pilot_engine.dispose()
    if control_observations["B-control"] != control_observations["E-control"]:
        raise ValueError("The two controls used different observations")
    shared = 0
    for clip in truth:
        b, e = (ball_events[axis][clip] for axis in ("B-control", "E-control"))
        common = b.keys() & e.keys()
        if any(
            evidence_signature(b[key]) != evidence_signature(e[key]) for key in common
        ):
            raise ValueError(
                f"Shared B/E contacts have different observation evidence: {clip}"
            )
        shared += len(common)
    comparisons, discordant = compare_controls(truth, controls, ball_events)
    check_contact_selection(args.release, truth, ball_events, discordant)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "misconfirmation.csv", scores)
    write_csv(args.out / "control-point-audit.csv", comparisons)
    print(f"Scored {len(scores)} stored scopes on {len(truth)} clips")
    print(
        "C14 known causes by source:",
        dict(Counter(t.cause_source for t in truth.values() if t.cause)),
    )
    print(
        f"Same observations on {len(truth)} clips and identical evidence for {shared} shared contacts"
    )
    for boundary in BOUNDARY_KINDS:
        holds = [
            row for (mode, _), (row, _, _) in discordant.items() if mode == boundary
        ]
        print(
            boundary,
            "B-only winner holds:",
            dict(Counter(row["e_rule_hold"] for row in holds)),
        )
        print(
            boundary,
            "B selection reproduced:",
            sum(row["replay_b_selection_reproduces_b"] for row in holds),
        )


if __name__ == "__main__":
    main()
