"""Compare the archived v2 and scoped v3 QA releases on train and val."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from src.tasks.event_vlm.db_qa.questions import FactIndex, QuestionKey, plan_questions
from src.tasks.event_vlm.db_qa.snapshot import load_snapshot

from src.tasks.event_vlm.db_qa.generator import select_gt_release
from src.tasks.event_vlm.db_qa.schema import (
    ALL_QUESTION_TYPES,
    DbQaRecord,
    LedgerQaRecord,
)
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import json_export_bytes, json_export_sha256
from src.tennis_scene.analytics.facts.audit import (
    DEFAULT_SCORED_SPLITS,
    Reference,
    ReferenceStatus,
)
from src.tennis_scene.analytics.facts.audit_cli import _select_gt, _validate_timeline
from src.tennis_scene.analytics.facts.contracts import FactKind, SourceKind
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.reader import project_facts, read_fact_tables
from src.tennis_scene.analytics.facts.readings import ReadingMode, admissions, read_view
from src.tennis_scene.analytics.facts.references import References, for_scored_splits
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.visual_labels import read_visual_labels

V6_MANIFEST = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
VISUAL_SHA256 = "6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2"
OLD_SHA256 = "fd08fc5f534641aed718674f9744ab88d775a05720cca2e3f3fa6c6b63b5b20b"
POINT_QUESTIONS = {"interval_shot_count", "point_terminal_cause", "point_winner_side"}


def read_release(directory, model, expected_sha=None):
    manifest_bytes = (directory / "manifest.json").read_bytes()
    digest = sha256(manifest_bytes).hexdigest()
    if expected_sha is not None and expected_sha != digest:
        raise ValueError(f"{directory}: unexpected manifest SHA-256")
    manifest = json.loads(manifest_bytes)
    for file, pin in manifest["files_sha256"].items():
        if sha256((directory / file).read_bytes()).hexdigest() != pin:
            raise ValueError(f"{directory / file}: SHA-256 mismatch")
    records = []
    for split in sorted(DEFAULT_SCORED_SPLITS):
        rows = [
            model.model_validate_json(line)
            for line in (directory / f"{split}.jsonl").read_bytes().splitlines()
        ]
        if any(row.split != split for row in rows):
            raise ValueError(f"{directory}: split mismatch")
        if manifest["split_counts"][split] != len(rows):
            raise ValueError(f"{directory}: record count mismatch")
        records.extend(rows)
    return records, manifest, digest


def references(args, target):
    engine = analytics_engine(os.environ["FACTS_REFERENCE_DATABASE_URL"])
    try:
        with engine.connect() as connection:
            connection.execution_options(
                isolation_level="REPEATABLE READ", postgresql_readonly=True
            )
            truth, _ = read_fact_tables(connection, match_context_id=2, owner_team_id=1)
    finally:
        engine.dispose()
    benchmark = IdentityBenchmark.load(args.benchmark, V6_MANIFEST)
    _validate_timeline(target, benchmark)
    _validate_timeline(truth, benchmark)
    gt = OutcomeGtPolicy.from_args(
        TERMINAL_GT_V2_SHA256, ["human_reviewed", "human_corrected"], "high"
    )
    visual, digest = read_visual_labels(
        args.hitter_reference,
        {name: clip.split for name, clip in benchmark.clips.items()},
    )
    if digest != VISUAL_SHA256:
        raise ValueError("Unexpected visual hitter reference digest")
    before_filter = {**truth, **_select_gt(truth, TERMINAL_GT_V2_SHA256)}
    return References(
        for_scored_splits(target, DEFAULT_SCORED_SPLITS),
        for_scored_splits(before_filter, DEFAULT_SCORED_SPLITS),
        visual,
        digest,
        gt,
    )


def combined_status(refs):
    statuses = {ref.status for ref in refs}
    for status in (
        ReferenceStatus.UNRESOLVED,
        ReferenceStatus.MISSING,
        ReferenceStatus.SAME_SOURCE,
    ):
        if status in statuses:
            return status
    return ReferenceStatus.INDEPENDENT if statuses else ReferenceStatus.MISSING


def answer_reference(
    question, row_by_id, refs, builder, identity_by_local, geometry, events
):
    by_kind = defaultdict(list)
    for evidence in question.evidence:
        by_kind[evidence.kind].append(row_by_id[evidence.record_id])
    question_type = question.question_type
    missing = Reference(ReferenceStatus.MISSING)
    unresolved = Reference(ReferenceStatus.UNRESOLVED)

    def select(kind):
        return [refs.get(row.id, missing) for row in by_kind[kind]]

    if question_type == "contact_classification":
        kinds, subtypes = (
            select(FactKind.CONTACT_KIND),
            select(FactKind.CONTACT_SUBTYPE),
        )
        status = combined_status([*kinds, *subtypes])
        if status != ReferenceStatus.INDEPENDENT:
            return status, None
        return status, {
            "status": "resolved",
            "kind": kinds[0].witnesses[0].value,
            "subtype": subtypes[0].witnesses[0].value,
        }
    if question_type == "point_winner_side":
        winners = select(FactKind.POINT_WINNER)
        servers = select(FactKind.POINT_SERVER_TEAM)
        status = combined_status([*winners, *servers])
        if status != ReferenceStatus.INDEPENDENT:
            return status, None
        return status, (
            "serving_side"
            if winners[0].witnesses[0].value == servers[0].witnesses[0].value
            else "receiving_side"
        )
    if question_type == "same_player_pair_comparison":
        hitter_rows = by_kind[FactKind.SHOT_HITTER]
        hitters = select(FactKind.SHOT_HITTER)
        status = combined_status(hitters)
        if status != ReferenceStatus.INDEPENDENT:
            return status, None
        players = []
        for hitter, reference in zip(hitter_rows, hitters, strict=True):
            subject = hitter.subject
            track = reference.witnesses[0].value
            identity_refs = [
                refs.get(row.id, missing)
                for row in identity_by_local[subject.clip_db_id, track]
                if row.subject.frame <= subject.frame < row.subject.end_frame
            ]
            if not identity_refs:
                # The identity reference spans can exist even if the target
                # track had no admitted identity map at this moment.
                ref_clip = builder.reference_clip[subject.clip_id]
                witnesses = {
                    row["global_player_id"]
                    for row in builder.identities.get((ref_clip, track), ())
                    if row["start_frame"] <= subject.frame < row["end_frame"]
                }
                if len(witnesses) != 1:
                    return (
                        ReferenceStatus.UNRESOLVED
                        if witnesses
                        else ReferenceStatus.MISSING,
                        None,
                    )
                players.append(witnesses.pop())
                continue
            status = combined_status(identity_refs)
            if status != ReferenceStatus.INDEPENDENT:
                return status, None
            witnesses = {
                witness.value
                for ref in identity_refs
                for witness in ref.witnesses
                if witness.evidence["start_frame"]
                <= subject.frame
                < witness.evidence["stop_frame_exclusive"]
            }
            if len(witnesses) != 1:
                return (
                    ReferenceStatus.UNRESOLVED
                    if witnesses
                    else ReferenceStatus.MISSING,
                    None,
                )
            players.append(witnesses.pop())
        return ReferenceStatus.INDEPENDENT, "same_player" if players[0] == players[
            1
        ] else "partner"
    if question_type == "interval_shot_count":
        # V6 uses the V4 annotation stream for both the interval and its count.
        refs_for_contacts = select(FactKind.CONTACT_KIND) + select(
            FactKind.CONTACT_SUBTYPE
        )
        status = combined_status(refs_for_contacts)
        return (
            ReferenceStatus.MISSING if status == ReferenceStatus.INDEPENDENT else status
        ), None
    if question_type in ("shot_to_bounce_duration", "bounce_within_fixed_window"):
        [row] = by_kind[FactKind.FIRST_BOUNCE]
        anchor = geometry[row.source.row_id]["quality_json"].get(
            "first_bounce_evidence", {}
        )
        linked = events.get((row.subject.clip_db_id, anchor.get("source_event_id")))
        if (
            linked
            and linked["event_source"] == "annotation"
            and linked["id"] in builder.ref_events
        ):
            return ReferenceStatus.SAME_SOURCE, None
        return ReferenceStatus.MISSING, None

    kind = {
        "landing_line_call": FactKind.LANDING_RESULT,
        "serve_result": FactKind.SERVE_RESULT,
        "point_terminal_cause": FactKind.TERMINAL_CAUSE,
    }.get(question_type)
    if kind is None:
        return ReferenceStatus.MISSING, None
    [row] = by_kind[kind]
    ref = refs.get(row.id, missing)
    if ref.status != ReferenceStatus.INDEPENDENT:
        return ref.status, None
    witnesses = ref.witnesses
    if kind == FactKind.SERVE_RESULT and row.source.kind == SourceKind.MATCH_SEQUENCE:
        # A V4 return supports both sequence and GT in these cases. Only
        # distinct visual GT evidence can establish independence here.
        witnesses = tuple(
            w
            for w in witnesses
            if w.evidence["result_basis"] != "returned_after_bounce"
        )
    if kind == FactKind.LANDING_RESULT:
        witnesses = tuple(
            w
            for w in witnesses
            if w.source != "returned_in"
            and w.evidence.get("detail") != "returned_after_bounce"
        )
    if not witnesses:
        return ReferenceStatus.SAME_SOURCE, None
    values = {w.value for w in witnesses}
    if len(values) != 1:
        return unresolved.status, None
    return ref.status, values.pop()


def csv_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def change_keys(rows, key_for):
    result = {}
    for row in rows:
        key = key_for(row)
        if key in result:
            raise ValueError(f"Duplicate semantic key {key}")
        result[key] = row
    return result


def pack(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def run(args):
    tables, scope, snapshot_sha = load_snapshot(args.snapshot)
    ledger = project_facts(tables, scope)
    policy = FactPolicy.load(args.policy.read_bytes())
    reading = read_view(ledger, ReadingMode.TEACHER, policy)
    assessed = admissions(ledger, policy)
    release_id, _ = select_gt_release(tables, TERMINAL_GT_V2_SHA256)
    plan = plan_questions(tables, ledger, reading, release_id)
    index = FactIndex(ledger, reading, tables, release_id)
    by_fact = {r.id: r for r in ledger.records}
    teacher_ids = {r.original.id for r in reading.records}
    clips = {r["id"]: r for r in tables["clips"]}
    point_by_clip = {clips[r["clip_id"]]["clip_id"]: r for r in tables["points"]}
    raw_events = {e["id"]: e for e in tables["ball_events"]}
    events = {(r["clip_id"], r["source_event_id"]): r for r in raw_events.values()}

    old, old_manifest, old_sha = read_release(args.old, DbQaRecord, OLD_SHA256)
    new, manifest, new_sha = read_release(args.new, LedgerQaRecord)
    pins = {
        "snapshot_sha256": snapshot_sha,
        "ledger_sha256": json_export_sha256(ledger.to_record()),
        "teacher_sha256": json_export_sha256(reading.to_record()),
        "policy_sha256": policy.sha256,
    }
    if any(manifest.get(k) != v for k, v in pins.items()):
        raise ValueError("New release does not match the input ledger and policy")
    if old_manifest["split_counts"] != {"train": 1574, "val": 419}:
        raise ValueError("Unexpected v2 baseline counts")

    def legacy_key(row):
        point = point_by_clip[row.clip_id]
        [point_key] = index.keys_by_point[point["id"]]
        anchors = (
            tuple(
                raw_events[ref.row_id]["source_event_id"]
                for ref in row.evidence
                if ref.table == "ball_events"
            )
            if row.question_type not in POINT_QUESTIONS
            else ()
        )
        return QuestionKey(
            row.split, row.clip_id, row.question_type, point_key, anchors
        )

    before = change_keys(old, legacy_key)
    after = change_keys(
        new,
        lambda row: QuestionKey(
            row.split,
            row.clip_id,
            row.question_type,
            row.match_point_key,
            row.anchor_events,
        ),
    )
    excludes = defaultdict(list)
    for item in plan.exclusions:
        excludes[item.key].append(item)
    draft_keys = {draft.key for draft in plan.questions}
    if draft_keys != after.keys():
        raise ValueError("Planned and saved question keys differ")

    def reason_for(row, shape_reason):
        admission = assessed[row.id]
        if row.id in teacher_ids:
            return {
                "decision": row.decision,
                "policy": admission.policy_decision,
                "reason": shape_reason,
            }
        return {
            "decision": row.decision,
            "policy": admission.policy_decision or admission.reason,
            "reason": row.hold_reason or row.exclusion_reason or shape_reason,
        }

    def removal(key, row):
        blockers = list(excludes[key])
        if key.question_type == "same_player_pair_comparison":
            first, last = row.target_frames
            clip = point_by_clip[key.clip_id]["clip_id"]
            for (clip_id, source_id), event in events.items():
                if clip_id == clip and first <= event["frame"] <= last:
                    blockers.extend(excludes[key._replace(anchor_events=(source_id,))])
        if not blockers:
            return [
                {
                    "decision": None,
                    "policy": None,
                    "reason": "video_question_anchor_changed",
                }
            ], []
        reasons = [reason_for(fact, b.reason) for b in blockers for fact in b.facts]
        if not reasons:
            reasons = [
                {"decision": None, "policy": None, "reason": b.reason} for b in blockers
            ]
        return distinct(reasons), sorted(
            {fact.id for b in blockers for fact in b.facts}
        )

    def addition(key, row):
        chosen = [by_fact[ref.record_id] for ref in row.evidence]
        added_reasons = []
        blocker_ids = []
        for fact in chosen:
            if fact.kind == FactKind.SERVE_RESULT:
                alternatives = index.by_event[
                    fact.subject.event_id, FactKind.SERVE_RESULT
                ]
                for alternate in alternatives:
                    if (
                        alternate.source.kind == SourceKind.OUTCOME_GT
                        and alternate.id not in teacher_ids
                    ):
                        added_reasons.append(
                            reason_for(alternate, "legacy_serve_result_unavailable")
                        )
                        blocker_ids.append(alternate.id)
            if fact.kind == FactKind.POINT_WINNER:
                for alternate in index.by_point[
                    fact.subject.point_id, FactKind.TERMINAL_CAUSE
                ]:
                    if (
                        alternate.source.kind == SourceKind.OUTCOME_GT
                        and alternate.id not in teacher_ids
                    ):
                        added_reasons.append(
                            reason_for(alternate, "legacy_outcome_qa_excluded")
                        )
                        blocker_ids.append(alternate.id)
        reason = {
            "decision": row.adoption_basis,
            "policy": "relax" if row.adoption_basis == "policy_relax" else None,
            "reason": "teacher_reading_admitted",
        }
        return distinct([reason, *added_reasons]), sorted(set(blocker_ids))

    grouped = Counter()
    differences = []
    causes = Counter()
    for key in sorted(before.keys() | after.keys()):
        prev, nxt = before.get(key), after.get(key)
        status, reason, blockers = "retained", [], []
        if prev is None:
            status = "added"
            reason, blockers = addition(key, nxt)
        elif nxt is None:
            status = "removed"
            reason, blockers = removal(key, prev)
        elif prev.answer.value != nxt.answer.value:
            status = "answer_changed"
        grouped[key.split, key.question_type, status] += 1
        for why in reason:
            causes[key.split, key.question_type, status, pack(why)] += 1
        differences.append(
            {
                "split": key.split,
                "clip_id": key.clip_id,
                "question_type": key.question_type,
                "match_point_key": key.match_point_key,
                "anchor_events": pack(key.anchor_events),
                "change": status,
                "old_id": prev.question_id if prev else "",
                "new_id": nxt.question_id if nxt else "",
                "old_answer": pack(prev.answer.value) if prev else "",
                "new_answer": pack(nxt.answer.value) if nxt else "",
                "reasons": pack(reason),
                "exclusion_fact_ids": pack(blockers),
                "teacher_fact_ids": pack(sorted(ref.record_id for ref in nxt.evidence))
                if nxt
                else "",
            }
        )

    builder = references(args, tables)
    refs, _ = builder.for_ledger(ledger, DEFAULT_SCORED_SPLITS)
    audits = defaultdict(Counter)
    audit_rows = []
    identities = defaultdict(list)
    for row in ledger.records:
        if (
            row.kind == FactKind.PLAYER_IDENTITY
            and row.subject.split in DEFAULT_SCORED_SPLITS
        ):
            identities[row.subject.clip_db_id, row.subject.local_player_id].append(row)
    geometry = {r["id"]: r for r in tables["shot_geometry_features"]}
    for row in new:
        if not {ref.record_id for ref in row.evidence} <= teacher_ids:
            raise ValueError(f"{row.question_id} cites an unadmitted fact")
        status, answer = answer_reference(
            row, by_fact, refs, builder, identities, geometry, events
        )
        count = audits[row.split, row.question_type, row.adoption_basis]
        count[status] += 1
        if status == ReferenceStatus.INDEPENDENT:
            count["correct"] += answer == row.answer.value
        audit_rows.append(
            {
                "split": row.split,
                "question_type": row.question_type,
                "clip_id": row.clip_id,
                "question_id": row.question_id,
                "adoption_basis": row.adoption_basis,
                "reference_status": status,
                "reference_answer": pack(answer) if answer is not None else "",
                "answer": pack(row.answer.value),
            }
        )

    counts, accuracy = [], []
    for split in sorted(DEFAULT_SCORED_SPLITS):
        for qtype in ALL_QUESTION_TYPES:
            retained = sum(
                grouped[split, qtype, kind] for kind in ("retained", "answer_changed")
            )
            added, dropped = (
                grouped[split, qtype, "added"],
                grouped[split, qtype, "removed"],
            )
            counts.append(
                {
                    "split": split,
                    "question_type": qtype,
                    "old": retained + dropped,
                    "new": retained + added,
                    "added": added,
                    "removed": dropped,
                    "answer_changed": grouped[split, qtype, "answer_changed"],
                }
            )
            for basis in ("confirmed", "policy_relax"):
                row = audits[split, qtype, basis]
                n = row[ReferenceStatus.INDEPENDENT]
                accuracy.append(
                    {
                        "split": split,
                        "question_type": qtype,
                        "adoption_basis": basis,
                        "compared": n,
                        "correct": row["correct"],
                        "accuracy": row["correct"] / n if n else None,
                        **{
                            status.value: row[status]
                            for status in ReferenceStatus
                            if status != ReferenceStatus.INDEPENDENT
                        },
                    }
                )

    item4 = []
    for label in tables["point_outcome_gt_labels"]:
        clip = clips[label["clip_id"]]
        if clip["split"] != "train" or label["release_id"] != release_id:
            continue
        if label["terminal_frame"] is not None and label["terminal_cause"] != "other":
            continue
        [point_key] = index.keys_by_point[label["point_id"]]
        key = QuestionKey(
            "train", clip["clip_id"], "point_terminal_cause", point_key, ()
        )
        b, a = before.get(key), after.get(key)
        item4.append(
            {
                "clip_id": clip["clip_id"],
                "gt_label_id": label["id"],
                "gt_cause": label["terminal_cause"],
                "gt_terminal_frame": label["terminal_frame"],
                "item4_v1_included": False,
                "v2_question_id": b.question_id if b else None,
                "v3_question_id": a.question_id if a else None,
                "v3_terminal_anchor": a.target_frames[-1] if a else None,
                "v3_fact_ids": [ref.record_id for ref in a.evidence] if a else [],
                "v3_exclusion": distinct(
                    [
                        reason_for(fact, failure.reason)
                        for failure in excludes[key]
                        for fact in failure.facts
                    ]
                )
                if a is None
                else [],
            }
        )
    if len(item4) != 14:
        raise ValueError(f"Expected exactly 14 #3694 cases, found {len(item4)}")

    reasons = [
        {
            "split": split,
            "question_type": kind,
            "change": change,
            **json.loads(why),
            "count": count,
        }
        for (split, kind, change, why), count in sorted(causes.items())
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "db_qa_comparison.v1",
        "scope": manifest["match_context_id"],
        "inputs": {
            **pins,
            "v2_manifest_sha256": old_sha,
            "v3_manifest_sha256": new_sha,
            "reference_manifest_sha256": V6_MANIFEST,
            "gt_sha256": TERMINAL_GT_V2_SHA256,
            "hitter_reference_sha256": VISUAL_SHA256,
        },
        "split_totals": {
            "old": {**old_manifest["split_counts"], "test": 0},
            "new": {**manifest["split_counts"], "test": 0},
        },
        "verified_teacher_questions": len(new),
        "counts": counts,
        "change_reasons": reasons,
        "reference_agreement": accuracy,
        "terminal_exclusions_3694": item4,
    }
    (args.output / "comparison.json").write_bytes(json_export_bytes(report))
    for filename, content in (
        ("counts", counts),
        ("change-reasons", reasons),
        ("question-diff", differences),
        (
            "changed-questions",
            [row for row in differences if row["change"] != "retained"],
        ),
        ("agreement", accuracy),
        ("reference-questions", audit_rows),
        (
            "independent-questions",
            [row for row in audit_rows if row["reference_status"] == "independent"],
        ),
    ):
        csv_rows(args.output / f"{filename}.csv", content)


def distinct(reasons):
    return [json.loads(why) for why in sorted({pack(item) for item in reasons})]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "snapshot",
        "policy",
        "old",
        "new",
        "benchmark",
        "hitter-reference",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())
