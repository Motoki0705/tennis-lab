"""Materialize candidate rows in memory for the unchanged downstream readers."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.tasks.event_vlm.db_qa.generator import generate_db_qa_records
from src.tennis_scene.analytics.db.positioning import _extract
from src.tennis_scene.analytics.db.sequence_outcomes import StoredSequence
from src.tennis_scene.analytics.db.statistics import (
    PRACTICAL_STATISTICS_VERSION,
    _fingerprint,
    _validate_reviewed_outcomes,
    _validate_sequence_projection,
    positioning_input_sha256,
)
from src.tennis_scene.analytics.export import json_export_sha256
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.facts.readings import ReadingMode, admissions, read_view
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.ingest.sequence_store import (
    attempt_columns,
    point_columns,
)
from src.tennis_scene.analytics.input_policy import validate_inputs
from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE
from src.tennis_scene.analytics.point_outcome.auto_point import OUTCOME_COLUMNS
from src.tennis_scene.analytics.point_outcome.auto_score import (
    SCORE_EVIDENCE,
    reconstruct_auto_ledger,
    score_columns,
    score_evidence,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rule_evidence import (
    resolve_rule_teams,
    serve_attempt_evidence,
    serve_number_reasons,
)
from src.tennis_scene.analytics.point_outcome.sequence.selection import (
    most_likely_transitions,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import group_rows

Row = dict[str, Any]
Tables = dict[str, list[Row]]
POINTS = "match_sequence_points"
OPTIONS = "match_sequence_options"
TRANSITIONS = "match_sequence_transitions"
POSITIONS = "player_position_samples"
GT_RELS = "point_outcome_gt_releases"
GT_LABELS = "point_outcome_gt_labels"
GT_SERVES = "point_outcome_gt_serve_attempts"
GT_TABLES = (GT_RELS, GT_LABELS, GT_SERVES)
SUPPLEMENTAL_TABLES = frozenset((*GT_TABLES, POSITIONS))


def projection_record(project: Any) -> Row:
    fields = ("rejected_groups", "layer_count", "points", "options", "transitions")
    return {name: getattr(project, name) for name in fields}


class Keys:
    """Preserve DB IDs for matching physical rows and allocate local IDs for new ones."""

    def __init__(self, rows: list[Row], *columns: str) -> None:
        self.by_key = {tuple(row[column] for column in columns): row for row in rows}
        if len(self.by_key) != len(rows):
            raise ValueError(f"Ambiguous saved row keys for {columns}")
        self.next = 1 + max((row["id"] for row in rows), default=0)

    def row(self, key: tuple[Any, ...]) -> Row:
        if key in self.by_key:
            return self.by_key[key]
        row = {"id": self.next}
        self.next += 1
        self.by_key[key] = row
        return row


def reviewed_tables(
    before: Tables,
    project: Any,
    ledger: Any,
    gt: Any,
    benchmark: IdentityBenchmark,
    input_policy: Any,
) -> Tables:
    [run] = before["match_sequence_runs"]
    result_sha = digest_json(projection_record(project))
    if result_sha == run["result_sha256"]:
        return before

    out: Tables = {
        **before,
        POINTS: [],
        OPTIONS: [],
        TRANSITIONS: [],
        "points": [],
        "serve_attempts": [],
    }
    out["match_sequence_runs"] = [
        {
            **run,
            "result_sha256": result_sha,
            "layer_count": project.layer_count,
            "rejected_groups": project.rejected_groups,
        }
    ]
    clip_map = {row["clip_id"]: row for row in before["clips"]}
    events = {
        clip_id: {row["source_event_id"]: row for row in rows}
        for clip_id, rows in group_rows(before["ball_events"], "clip_id").items()
    }
    point_keys = Keys(before["points"], "clip_id", "point_key")
    projection_keys = Keys(before[POINTS], "clip_id", "projection_key")
    attempts = Keys(before["serve_attempts"], "clip_id", "ball_event_id")
    old_templates = {row["clip_id"]: row for row in before["points"]}
    members: dict[int, int] = {}

    def owner(row: Row) -> Row:
        return {
            "owner_team_id": row["owner_team_id"],
            "visibility": row["visibility"],
            "clip_id": row["id"],
        }

    def scope(row: Row) -> Row:
        return {
            **owner(row),
            "match_context_id": row["match_context_id"],
            "sequence_run_id": run["id"],
        }

    for record in project.points:
        clip = clip_map[record["clip_id"]]
        clip_id, key = clip["id"], record["projection_key"]
        contacts = events[clip_id]
        anchor = contacts.get(record["anchor_source_event_id"])
        point_id = None
        if record["evidence"]["same_point"]:
            assert anchor is not None
            old = point_keys.row((clip_id, key))
            point_id = old["id"]
            facts = record["facts"]
            deciding = contacts.get(facts["deciding_contact_event_id"]["confirmed"])
            terminal = contacts.get(facts["terminal_event_id"]["confirmed"])
            out["points"].append(
                {
                    **old_templates[clip_id],
                    **old,
                    **owner(clip),
                    **point_columns(
                        record,
                        source_event_frames={
                            source: event["frame"] for source, event in contacts.items()
                        },
                    ),
                    "evidence_json": {
                        "point_outcome_hold_reason": facts["terminal_cause"][
                            "hold_reason"
                        ],
                        "deciding_contact_ball_event_id": deciding["id"]
                        if deciding
                        else None,
                        "terminal_ball_event_id": terminal["id"] if terminal else None,
                    },
                }
            )
            point_members = set(record["evidence"]["member_source_event_ids"])
            for source in point_members:
                event_id = contacts[source]["id"]
                if event_id in members:
                    raise ValueError(
                        "An annotation cannot belong to two candidate points"
                    )
                members[event_id] = point_id
            bound = sorted(
                (
                    (source, attempt)
                    for source, attempt in record["attempts"].items()
                    if attempt["same_point"] and source in point_members
                ),
                key=lambda item: (item[1]["frame"], item[0]),
            )
            for index, (source, attempt) in enumerate(bound):
                event_id = contacts[source]["id"]
                out["serve_attempts"].append(
                    {
                        **attempts.row((clip_id, event_id)),
                        **owner(clip),
                        "point_id": point_id,
                        "ball_event_id": event_id,
                        "attempt_index": index,
                        **attempt_columns(attempt),
                        "evidence_json": {
                            "source_event_id": source,
                            "evidence_ball_event_ids": [
                                contacts[item]["id"]
                                for item in attempt["source_event_ids"]
                            ],
                            "sequence_hold_reasons": attempt["hold_reasons"],
                        },
                    }
                )
        out[POINTS].append(
            {
                **projection_keys.row((clip_id, key)),
                **scope(clip),
                **{
                    name: value
                    for name, value in record.items()
                    if name not in ("clip_id", "anchor_source_event_id")
                },
                "point_id": point_id,
                "anchor_event_id": anchor["id"] if anchor else None,
            }
        )

    old_option_ids = sorted(row["id"] for row in before[OPTIONS])
    option_ids = {}
    for index, record in enumerate(project.options):
        clip = clip_map[record["clip_id"]]
        option_id = (
            old_option_ids[index]
            if index < len(old_option_ids)
            else old_option_ids[-1] + index - len(old_option_ids) + 1
        )
        option_ids[record["option_index"]] = option_id
        out[OPTIONS].append({**record, **scope(clip), "id": option_id})
    # The shared path selector breaks equal-weight ties in persisted graph order.
    for index, record in enumerate(project.transitions, start=1):
        clip = clip_map[record["clip_id"]]
        out[TRANSITIONS].append(
            {
                **{
                    name: value
                    for name, value in record.items()
                    if name != "option_index"
                },
                **scope(clip),
                "id": index,
                "option_id": option_ids[record["option_index"]],
            }
        )
    out["ball_events"] = [
        {
            **event,
            "point_id": members.get(event["id"]),
            "in_point": event["id"] in members,
        }
        for event in before["ball_events"]
    ]

    bindings = StoredSequence(ledger, out).bindings(gt)
    [gt_release] = before[GT_RELS]
    out[GT_RELS] = [
        {
            **gt_release,
            "summary_json": {
                **gt_release["summary_json"],
                "sequence_result_sha256": result_sha,
                "confirmed_score_points": sum(
                    value.score is not None for value in bindings.values()
                ),
                "sequence_binding_holds": dict(
                    Counter(
                        value.hold_reason
                        for value in bindings.values()
                        if value.hold_reason is not None
                    )
                ),
                "sequence_terminal_holds": dict(
                    Counter(
                        value.terminal_hold_reason
                        for value in bindings.values()
                        if value.terminal_hold_reason is not None
                    )
                ),
            },
        }
    ]
    clip_names = {row["id"]: row["clip_id"] for row in before["clips"]}
    out[GT_LABELS] = [
        {
            **label,
            "point_id": binding.point_id,
            "evidence_json": {
                **label["evidence_json"],
                SEQUENCE_BINDING: binding.record(),
            },
        }
        for label in before[GT_LABELS]
        for binding in (bindings[clip_names[label["clip_id"]]],)
    ]
    for name in ("points", "serve_attempts", POINTS):
        out[name].sort(key=lambda row: row["id"])
    _validate_sequence_projection(out)
    _validate_reviewed_outcomes(out)

    out["shot_attributions"] = derive_shot_attributions(out)
    position_sha = positioning_input_sha256(out, input_policy)
    out[POSITIONS] = [
        {
            "id": index,
            "owner_team_id": gt_release["owner_team_id"],
            "match_context_id": run["match_context_id"],
            "input_sha256": position_sha,
            **row,
        }
        for index, row in enumerate(_extract(out, benchmark, input_policy), start=1)
    ]
    return out


def auto_tables(before: Tables, outcomes: dict[int, Any], input_policy: Any) -> Tables:
    """Update the persisted oracle-clip inputs, then rerun the Auto score ledger."""
    changed = {key: outcome for key, outcome in outcomes.items() if outcome["changed"]}
    if not changed:
        return before
    clips = {row["id"]: row for row in before["clips"]}
    events = {
        clip_id: {row["source_event_id"]: row for row in rows}
        for clip_id, rows in group_rows(before["ball_events"], "clip_id").items()
    }
    pairs = group_rows(before["team_pair_assignments"], "clip_id")
    keys = Keys(before["serve_attempts"], "clip_id", "ball_event_id")
    attempts = [
        row for row in before["serve_attempts"] if row["clip_id"] not in changed
    ]
    points = []
    new_bounds = {}
    for point in before["points"]:
        clip_id = point["clip_id"]
        if clip_id not in changed:
            points.append(dict(point))
            continue
        clip = clips[clip_id]
        outcome = changed[clip_id]["outcome"]
        local = events[clip_id]
        end = (
            outcome.terminal_frame
            if outcome.terminal_frame is not None
            else clip["num_frames"] - 1
        )
        new_bounds[clip_id] = (point["id"], point["start_frame"], end)
        first = (
            local[outcome.serve_attempts[0].source_event_id]
            if outcome.serve_attempts
            else None
        )
        winner_anchor = outcome.terminal_frame
        winner_attribution = None
        if (source := outcome.winner_attribution_event_id) is not None:
            winner_attribution = winner_anchor = local[source]["frame"]
        teams, evidence = resolve_rule_teams(
            pairs.get(clip_id, []),
            outcome.server_side,
            first["frame"] if first else None,
            outcome.winner_side,
            winner_anchor,
        )
        for label, source in (
            ("deciding_contact", outcome.deciding_contact_event_id),
            ("terminal", outcome.terminal_event_id),
        ):
            evidence[f"{label}_source_event_id"] = source
            evidence[f"{label}_ball_event_id"] = local[source]["id"] if source else None
        points.append(
            {
                **point,
                **teams,
                "end_frame": end,
                "terminal_cause": outcome.terminal_cause,
                "terminal_cause_source": POINT_RULE_SOURCE
                if outcome.terminal_cause != "unknown"
                else "unknown",
                "evidence_json": {
                    **point["evidence_json"],
                    **evidence,
                    "server_side": outcome.server_side,
                    "winner_side": outcome.winner_side,
                    **(
                        {"winner_attribution_frame": winner_attribution}
                        if winner_attribution is not None
                        else {}
                    ),
                    "hold_reason": outcome.hold_reason,
                    "confidence": outcome.confidence,
                    **(
                        {"point_decision": outcome.to_record()["decision"]}
                        if outcome.decision is not None
                        else {}
                    ),
                    "cause_detail": outcome.cause_detail,
                    "cause_hold_reason": outcome.cause_hold_reason,
                    "evidence_ball_event_ids": [
                        local[source]["id"] for source in outcome.evidence_event_ids
                    ],
                },
            }
        )
        reasons = serve_number_reasons(outcome.serve_attempts, "oracle_clip")
        for index, (attempt, reason) in enumerate(
            zip(outcome.serve_attempts, reasons, strict=True)
        ):
            event_id = local[attempt.source_event_id]["id"]
            source = attempt.outcome_event_id
            attempts.append(
                {
                    **keys.row((clip_id, event_id)),
                    "owner_team_id": point["owner_team_id"],
                    "visibility": point["visibility"],
                    "clip_id": clip_id,
                    "point_id": point["id"],
                    "ball_event_id": event_id,
                    "attempt_index": index,
                    "serve_number": attempt.serve_number,
                    "replay_index": attempt.replay_index,
                    "result": attempt.result,
                    "fault_cause": attempt.fault_cause,
                    "source_kind": POINT_RULE_SOURCE,
                    "evidence_json": serve_attempt_evidence(
                        attempt,
                        point["outcome_prediction_id"],
                        reason,
                        event_id,
                        local[source]["id"] if source else None,
                    ),
                }
            )
    ball_events = []
    for event in before["ball_events"]:
        if event["clip_id"] in new_bounds:
            point_id, start, end = new_bounds[event["clip_id"]]
            included = start <= event["frame"] <= end
            event = {
                **event,
                "point_id": point_id if included else None,
                "in_point": included and event["statistical_eligible"],
            }
        ball_events.append(event)
    ledger = reconstruct_auto_ledger(
        before["ingest_runs"][0]["summary_json"],
        before["clips"],
        points,
        before["team_pair_assignments"],
    )
    if ledger.empty_clips:
        raise ValueError("The fixed Auto oracle scope requires one point per clip")
    for point in points:
        state = ledger.points[point["id"]]
        point["evidence_json"] = {
            **point["evidence_json"],
            SCORE_EVIDENCE: score_evidence(state),
        }
        point.update(score_columns(state))
    out = {
        **before,
        "points": points,
        "ball_events": ball_events,
        "serve_attempts": sorted(attempts, key=lambda row: row["id"]),
    }
    predictions = []
    for prediction in before["point_outcome_predictions"]:
        if item := changed.get(prediction["clip_id"]):
            values = item["outcome"].to_record()
            columns = {name: values.pop(name) for name in OUTCOME_COLUMNS}
            prediction = {
                **prediction,
                **columns,
                "evidence_json": {**prediction["evidence_json"], **values},
            }
        predictions.append(prediction)
    out["point_outcome_predictions"] = predictions
    validate_inputs(out, input_policy)
    out["shot_attributions"] = derive_shot_attributions(out)
    return out


def statistic_cells(tables: Tables, input_policy: Any) -> list[Row]:
    fingerprint = _fingerprint(
        tables, input_policy, version=PRACTICAL_STATISTICS_VERSION
    )
    _, cells = aggregate_statistics(
        tables, generation=fingerprint, input_policy=input_policy
    )
    return [cell.record.to_record() for cell in cells]


def cell_deltas(before: list[Row], after: list[Row]) -> list[Row]:
    def select(cells: list[Row]) -> dict[str, Row]:
        items = {}
        for row in cells:
            key = {
                field: row[field]
                for field in ("metric_id", "subject_type", "subject_id", "bin_version")
            }
            key["conditions"] = {
                name: value
                for name, value in row["filters"].items()
                if name
                not in ("generation", "input_policy", "mode", "confirmation_evidence")
            }
            digest = digest_json(key)
            if digest in items:
                raise ValueError(f"Repeated strict cell: {key}")
            items[digest] = {
                "cell": key,
                "strict": {
                    name: row[name]
                    for name in (
                        "value",
                        "lower_bound",
                        "upper_bound",
                        "numerator",
                        "denominator",
                        "estimate_kind",
                        "candidate_count",
                        "resolved_count",
                        "unknown_count",
                        "status",
                    )
                },
            }
        return items

    first, second = select(before), select(after)
    output = []
    for key in first.keys() | second.keys():
        old, new = first.get(key), second.get(key)
        if old == new:
            continue
        cell = (old or new)["cell"]
        old_value, new_value = (item["strict"] if item else None for item in (old, new))
        numeric = (
            old_value is None
            or new_value is None
            or any(
                old_value[field] != new_value[field]
                for field in (
                    "value",
                    "lower_bound",
                    "upper_bound",
                    "numerator",
                    "denominator",
                )
            )
        )
        output.append(
            {
                "cell": cell,
                "before": old_value,
                "after": new_value,
                "numeric_change": numeric,
                "value_or_interval_changed": old_value is None
                or new_value is None
                or any(
                    old_value[field] != new_value[field]
                    for field in ("value", "lower_bound", "upper_bound")
                ),
            }
        )
    return sorted(output, key=lambda item: str(item["cell"]))


def fact_results(
    tables: Tables, fact_names: set[str], scope: Any, policy: FactPolicy
) -> tuple[Any, Row]:
    ledger = project_facts(
        {name: tables.get(name, []) for name in sorted(fact_names)}, scope
    )
    statuses = admissions(ledger, policy)
    counts: dict[tuple[str, str], Counter] = {}
    for fact in ledger.records:
        key = (fact.subject.split, fact.kind.value)
        bucket = counts.setdefault(key, Counter())
        bucket[fact.decision.value] += 1
        for view in ReadingMode:
            bucket[view.value] += statuses[fact.id].admits(view)
    return ledger, {
        split: {
            kind: dict(counts[key])
            for key in sorted(counts)
            for key_split, kind in (key,)
            if key_split == split
        }
        for split in ("train", "val", "test")
    }


def qa_records(
    tables: Tables, mode: str, ledger, policy: FactPolicy
) -> tuple[dict[str, Row], Row]:
    snapshot = tables
    if mode == "reviewed_sequence" and (
        not snapshot[POSITIONS] or not snapshot[GT_RELS]
    ):
        raise ValueError("Reviewed QA input is missing its native positions or GT rows")
    digest = json_export_sha256(snapshot)
    gt_sha = snapshot[GT_RELS][0]["gt_sha256"] if mode == "reviewed_sequence" else None
    rows, selected = generate_db_qa_records(
        snapshot,
        ledger,
        read_view(ledger, ReadingMode.TEACHER, policy),
        snapshot_sha256=digest,
        gt_release_sha256=gt_sha,
    )
    if selected != gt_sha:
        raise ValueError("QA selected a different outcome GT release")
    items = {
        row.question_id: {
            "clip_id": row.clip_id,
            "split": row.split,
            "type": row.question_type,
            "answer": row.answer.model_dump(mode="json"),
            "target_frames": row.target_frames,
        }
        for row in rows
    }
    if set(item["split"] for item in items.values()) - {"train", "val"} or len(
        rows
    ) != len(items):
        raise ValueError("Unexpected QA split or duplicate question")
    counts = {
        split: dict(
            Counter(item["type"] for item in items.values() if item["split"] == split)
        )
        for split in ("train", "val")
    }
    return items, counts


def validate_outcome_scope(tables: Tables, mode: str) -> None:
    """Keep the reviewed binding separate from the annotated and Auto inputs."""
    if mode == "reviewed_sequence":
        missing = sorted(name for name in SUPPLEMENTAL_TABLES if not tables.get(name))
        if missing:
            raise ValueError(f"Reviewed V6 requires populated tables: {missing}")
        clips = {row["id"] for row in tables["clips"]}
        labels = [row["clip_id"] for row in tables[GT_LABELS]]
        if (
            set(labels) != clips
            or len(labels) != len(clips)
            or len(tables[GT_RELS]) != 1
        ):
            raise ValueError(
                "Reviewed V6 requires one outcome release and one binding per clip"
            )
        if any(
            SEQUENCE_BINDING not in row["evidence_json"] for row in tables[GT_LABELS]
        ):
            raise ValueError("A reviewed outcome label is missing its sequence binding")
    elif mode in ("annotated_sequence", "auto"):
        unexpected = sorted(name for name in SUPPLEMENTAL_TABLES if tables.get(name))
        if unexpected:
            raise ValueError(
                f"{mode} cannot load the reviewed outcome supplements: {unexpected}"
            )
    else:
        raise ValueError(f"Unexpected V6 replay mode: {mode}")


def series(tables: Tables, mode: str) -> tuple[Row, dict[int, Row]]:
    validate_outcome_scope(tables, mode)
    if mode == "auto":
        return {"kind": "auto_score", "points": len(tables["points"])}, {
            row["clip_id"]: {
                key: row[key]
                for key in (
                    "winner_team",
                    "server_team",
                    "terminal_cause",
                    "score_status",
                    "score_before_json",
                    "score_after_json",
                )
            }
            | {"score_hold": row["evidence_json"][SCORE_EVIDENCE]["hold_reason"]}
            for row in tables["points"]
        }

    [run] = tables["match_sequence_runs"]
    selected = most_likely_transitions(tables[TRANSITIONS])
    paths = group_rows(selected, "clip_id")
    bindings = (
        {
            row["clip_id"]: row["evidence_json"][SEQUENCE_BINDING]
            for row in tables[GT_LABELS]
        }
        if mode == "reviewed_sequence"
        else None
    )
    points: dict[int, Row] = {}
    for clip_id, rows in group_rows(tables[POINTS], "clip_id").items():
        binding = bindings[clip_id] if bindings is not None else None
        points[clip_id] = {
            "projected": [
                {
                    "key": row["projection_key"],
                    **{
                        key: row["facts"][key]["confirmed"]
                        for key in (
                            "winner_team",
                            "winner_side",
                            "winner_pair",
                            "terminal_cause",
                            "score_before",
                            "score_after",
                            "server_team",
                        )
                    },
                }
                for row in rows
            ],
            "most_likely": [
                {
                    key: row["facts"].get(key)
                    for key in (
                        "winner_team",
                        "winner_side",
                        "terminal_cause",
                        "score_before",
                        "score_after",
                    )
                }
                for row in paths.get(clip_id, [])
                if row["facts"].get("scored_transition")
            ],
            "reviewed": {
                key: binding[key]
                for key in ("score", "hold_reason", "terminal_hold_reason")
            }
            if binding is not None
            else None,
        }
    return {
        "kind": "bounded_single_point",
        "points": len(tables["points"]),
        "minimum_rejected_groups": run["rejected_groups"],
        "layers": run["layer_count"],
        "options": len(tables[OPTIONS]),
        "connected_transitions": len(tables[TRANSITIONS]),
        "likely_path_edges": len(selected),
    }, points
