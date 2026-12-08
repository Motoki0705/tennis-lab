"""Compare pinned V6 outputs using only development-split reference scores."""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

from src.tasks.event_vlm.db_qa.generator import select_gt_release
from src.tasks.event_vlm.db_qa.schema import ALL_QUESTION_TYPES, LedgerQaRecord
from src.tasks.event_vlm.db_qa.snapshot import load_snapshot
from src.tennis_scene.analytics.facts.audit import (
    DEFAULT_SCORED_SPLITS,
    ReferenceStatus,
)
from src.tennis_scene.analytics.facts.audit_cli import (
    _native_identity_reference,
    _select_gt,
)
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.facts.references import References, for_scored_splits
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.visual_labels import read_visual_labels

HERE = Path(__file__).resolve().parent
QA_BASELINE = HERE.parent / "run-i3754-meiji-v6-ledger-qa"
LINE_BASELINE = (
    HERE.parent / "run-i3802-meiji-v6-trajectory-localization" / "line-review"
)
SPLITS = ("train", "val", "test")
MODES = ("reviewed_sequence", "annotated_sequence", "auto")
READINGS = ("strict", "teacher", "practical")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def short_clip(clip):
    return clip.rsplit("/", 1)[-1]


def check_splits(document):
    if set(document["scored_splits"]) != DEFAULT_SCORED_SPLITS:
        raise ValueError("The comparison only accepts train and val scores")


def score(evaluated, wrong):
    return {"evaluated": evaluated, "correct": evaluated - wrong, "wrong": wrong}


def rate(held, confirmed):
    return held / (held + confirmed) if held + confirmed else None


def fact_summary(before, after):
    counts, checks, reasons, kinds_by_phase = {}, {}, {}, {}
    for phase, audit in (("before", before), ("after", after)):
        check_splits(audit)
        counts[phase] = Counter()
        checks[phase] = Counter()
        reasons[phase] = Counter()
        kinds_by_phase[phase] = set()
        for row in audit["groups"]:
            kind, split, decision = row["kind"], row["split"], row["decision"]
            if row["count"] > 0:
                kinds_by_phase[phase].add(kind)
            counts[phase][kind, split, decision] += row["count"]
            if decision == "held":
                reasons[phase][kind, row["reason"], split] += row["count"]
            if decision == "confirmed" and split in DEFAULT_SCORED_SPLITS:
                for count in ("evaluated", "wrong"):
                    checks[phase][kind, split, count] += row[f"confirmed_{count}"]

    kinds = sorted(kinds_by_phase["before"] | kinds_by_phase["after"])
    facts, holds = [], []
    for split in SPLITS:
        for kind in kinds:
            row = {"kind": kind, "split": split}
            for phase in ("before", "after"):
                if phase == "before" and kind not in kinds_by_phase["before"]:
                    row["before"] = None
                    row["before_missing_reason"] = (
                        "fact_kind_absent_from_baseline_ledger"
                    )
                    continue
                confirmed = counts[phase][kind, split, "confirmed"]
                held = counts[phase][kind, split, "held"]
                row[phase] = {"confirmed": confirmed, "held": held}
                if split in DEFAULT_SCORED_SPLITS:
                    row[phase]["hold_rate"] = rate(held, confirmed)
                    if row[phase]["hold_rate"] is None:
                        row[phase]["hold_rate_missing_reason"] = (
                            "no_confirmed_or_held_facts"
                        )
            if split in DEFAULT_SCORED_SPLITS:
                row["confirmed_checked"] = {
                    phase: score(
                        values[kind, split, "evaluated"], values[kind, split, "wrong"]
                    )
                    for phase, values in checks.items()
                }
            facts.append(row)
    for kind, reason, split in sorted(
        reasons["before"].keys() | reasons["after"].keys()
    ):
        holds.append(
            {
                "kind": kind,
                "reason": reason,
                "split": split,
                **{
                    phase: values[kind, reason, split]
                    for phase, values in reasons.items()
                },
            }
        )
    return facts, holds


def hold_origins(ledger):
    counts = Counter()
    for fact in ledger["records"]:
        if fact["decision"] != "held":
            continue
        origin = fact.get("hold_origin")
        upstream = set(origin["upstream_reason_codes"]) if origin else {None}
        for code in upstream:
            counts[
                fact["kind"],
                fact["hold_reason"],
                fact["subject"]["split"],
                code,
                fact.get("hold_origin_missing_reason"),
            ] += 1
    return [
        {
            "kind": kind,
            "reason": reason,
            "split": split,
            "upstream": code,
            "after": total,
            **({"missing_reason": missing} if missing else {}),
        }
        for (kind, reason, split, code, missing), total in sorted(
            counts.items(), key=repr
        )
    ]


def readings(before, after):
    counts = {}
    for phase, payload in (("before", before), ("after", after)):
        check_splits(payload)
        totals = defaultdict(Counter)
        for row in payload["groups"]:
            split = row["split"]
            modes = totals[row["mode"], split]
            modes["adopted"] += row["adopted"]
            if split in DEFAULT_SCORED_SPLITS:
                modes["evaluated"] += row["evaluated"]
                modes["wrong"] += row["wrong"]
        counts[phase] = totals
    admitted, checked = {}, {}
    for reading in READINGS:
        by_split = {
            split: {
                phase: totals[reading, split]["adopted"]
                for phase, totals in counts.items()
            }
            for split in SPLITS
        }
        admitted[reading] = {
            **{phase: sum(row[phase] for row in by_split.values()) for phase in counts},
            "by_split": by_split,
        }
        checked[reading] = {
            **{
                phase: score(
                    sum(
                        totals[reading, split]["evaluated"]
                        for split in DEFAULT_SCORED_SPLITS
                    ),
                    sum(
                        totals[reading, split]["wrong"]
                        for split in DEFAULT_SCORED_SPLITS
                    ),
                )
                for phase, totals in counts.items()
            },
            "by_split": {
                split: {
                    phase: score(
                        totals[reading, split]["evaluated"],
                        totals[reading, split]["wrong"],
                    )
                    for phase, totals in counts.items()
                }
                for split in SPLITS
                if split in DEFAULT_SCORED_SPLITS
            },
        }
    return admitted, checked


def policy_groups(before, after):
    def index(document):
        if document["training"]["split"] != "train":
            raise ValueError("Policy must be derived from train")
        return {
            (row["kind"], row["hold_reason"], row["prediction_source_kind"]): row
            for row in document["groups"]
        }

    old, new = index(before), index(after)
    return [
        {
            "kind": key[0],
            "reason": key[1],
            "source": key[2],
            "before": old.get(key, {}).get("decision"),
            "before_present": key in old,
            "after": new.get(key, {}).get("decision"),
            "after_present": key in new,
            "n_train_before": old.get(key, {}).get("compared", 0),
            "n_train_after": new.get(key, {}).get("compared", 0),
            "count_train_before": old.get(key, {}).get("count", 0),
            "count_train_after": new.get(key, {}).get("count", 0),
        }
        for key in sorted(old.keys() | new.keys(), key=repr)
    ]


def mismatch_rows(facts, scenes):
    by_id = {row["id"]: row for row in facts["records"]}
    mismatches = {}
    for fact_id, scene in scenes["records"].items():
        if scene["split"] not in DEFAULT_SCORED_SPLITS:
            if "correct" in scene or "reference" in scene:
                raise ValueError("A count-only scene contains reference information")
            continue
        if scene["decision"] != "confirmed" or scene.get("correct") is not False:
            continue
        fact = by_id.get(fact_id)
        if fact is None:
            raise ValueError(f"Scored scene has no fact record: {fact_id}")
        subject = fact["subject"]
        witnesses = scene["reference"]["witnesses"]
        stable_refs = {
            (
                w["source"],
                w["evidence"].get("source_event_id"),
                w["evidence"].get("frame"),
            )
            for w in witnesses
        }
        locations = tuple(
            sorted((item for item in stable_refs if any(item[1:])), key=repr)
        )
        key = (
            scene["kind"],
            scene["clip_id"],
            locations or subject["source_event_id"] or subject["frame"],
            subject["local_player_id"],
            subject["end_frame"],
        )
        mismatches[fact_id] = (key, fact, scene)
    return mismatches


def mismatch_cause(fact, witnesses):
    kind = fact["kind"]
    refs = {json.dumps(witness["value"], sort_keys=True) for witness in witnesses}
    if kind in {"player_identity", "team_pair", "court_pair", "player_team"}:
        if len(refs) > 1:
            return (
                "確定した割当が区間内で切り替わる参照をまたいでいる",
                "参照の切替フレームで区間を分け、再連結の裏付けがない区間を保留する",
            )
        return (
            "自動連結またはペア割当の値が同じ区間の注釈と異なる",
            "区間前後のトラックと同一人物の映像を照合し、再連結を裏付けられなければ保留する",
        )
    if kind in {"landing_result", "serve_result"}:
        return (
            "着弾またはサーブの採用値が同じ接触の参照と異なる",
            "元の視点の接触を確認し、着弾の誤差範囲とサーブ試行の対応を照合する",
        )
    if kind in {"point_winner", "point_server_team", "score_before", "score_after"}:
        return (
            "保存した試合系列の値が得点台帳の対応点と異なる",
            "最初に台帳と分かれた系列の辺とサーバーのエンド割当を追い、証拠が揃わない辺を保留する",
        )
    return (
        "採用した観測または規則の出力と、このフレームの独立参照が食い違う",
        "記録した出典の入力と参照アンカーを映像で照合し、対応が確定できない場合は保留する",
    )


def mismatches(before, after):
    previous = {key for key, _, _ in before.values()}
    notes = {
        (row["kind"], row["clip"], row["frame"], row["reference_source"]): row
        for row in read(HERE / "mismatch_notes.json")
    }
    result = []
    for fact_id, (key, fact, scene) in sorted(after.items()):
        witnesses = scene["reference"]["witnesses"]
        unique = {json.dumps(row["value"], sort_keys=True) for row in witnesses}
        values = [json.loads(value) for value in sorted(unique)]
        reference_source = "+".join(sorted({row["source"] for row in witnesses}))
        clip = short_clip(scene["clip_id"])
        note = notes.get((fact["kind"], clip, scene["fact_frame"], reference_source))
        cause, proposal = (
            (note["cause"], note["proposed_action"])
            if note
            else mismatch_cause(fact, witnesses)
        )
        result.append(
            {
                "kind": fact["kind"],
                "clip": clip,
                "frame": scene["fact_frame"],
                "split": scene["split"],
                "value": scene["value"],
                "reference": values[0] if len(values) == 1 else values,
                "reference_source": "+".join(
                    sorted({row["source"] for row in witnesses})
                ),
                "new_in_after": key not in previous,
                "cause": cause,
                "proposed_action": proposal,
                "fact_id": fact_id,
                "reference_evidence": [row["evidence"] for row in witnesses],
            }
        )
    return result


def by_clip(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["clip_id"]].append(row)
    return grouped


def point_reference(clip, truth):
    labels = by_clip(truth["point_outcome_gt_labels"])
    points = by_clip(truth["points"])
    label = labels[clip["id"]]
    if len(label) != 1 or "human_review_conflict" in label[0]["evidence_json"]:
        return None
    [outcome] = label
    scores = [
        row
        for row in points[clip["id"]]
        if row["score_source"] == "projects_json"
        and row["score_status"] == "confirmed"
        and row["match_point_key"] == outcome["match_point_key"]
    ]
    events = {row["id"]: row for row in truth["ball_events"]}
    opening = [
        events.get(row["ball_event_id"])
        for row in truth["point_outcome_gt_serve_attempts"]
        if row["label_id"] == outcome["id"] and row["attempt_index"] == 0
    ]
    if len(scores) != 1 or len(opening) != 1 or opening[0] is None:
        return None
    [score_row] = scores
    end = opening[0]["court_side"]
    if end not in (-1, 1) or any(
        score_row[k] not in ("A", "B") for k in ("winner_team", "server_team")
    ):
        return None
    return end if score_row["winner_team"] == score_row["server_team"] else -end


def point_rows(tables, mode):
    points = by_clip(tables["points"])
    options = by_clip(tables.get("match_sequence_options", ()))
    series = by_clip(tables.get("match_sequence_points", ()))
    predictions = {
        row["id"]: row for row in tables.get("point_outcome_predictions", ())
    }
    result = {}
    for clip in tables["clips"]:
        clip_id = clip["id"]
        if mode == "auto":
            rows = points[clip_id]
            local = [
                {
                    **predictions[row["outcome_prediction_id"]]["evidence_json"],
                    "winner_side": predictions[row["outcome_prediction_id"]][
                        "winner_side"
                    ],
                }
                for row in rows
                if row["outcome_prediction_id"] in predictions
            ]
            transitions = [
                edge
                for row in rows
                for edge in row["evidence_json"]
                .get("score_reconstruction", {})
                .get("transitions", ())
            ]
            series_confirmed = (
                bool(transitions) and len({edge["winner"] for edge in transitions}) == 1
            )
        else:
            local = [
                row["evidence"]["local_outcome"]
                for row in options[clip_id]
                if row["evidence"].get("local_outcome") is not None
                and row["status"] == "supported"
                and not row["evidence"].get("latent")
            ]
            series_confirmed = any(
                row["facts"]["winner_team"]["confirmed"] is not None
                for row in series[clip_id]
            )
        winners = {row["winner_side"] for row in local}
        fields = {
            "local_winner": len(winners) == 1 and None not in winners,
            "series_winner": series_confirmed,
        }
        side = None
        if clip["split"] in DEFAULT_SCORED_SPLITS:
            side = next(iter(winners)) if fields["local_winner"] else None
            reasons = sorted(
                {row["hold_reason"] for row in local if row.get("hold_reason")}
            )
            fields["local_hold"] = (
                None
                if side is not None
                else reasons[0]
                if len(reasons) == 1
                else "multiple_candidates"
                if local
                else None
            )
            if not local:
                fields["local_hold_missing_reason"] = "local_outcome_unavailable"
        result[clip["clip_id"]] = (clip["split"], fields, side)
    return result


def point_status(candidate, reference):
    if candidate is None:
        return "held"
    if reference is None:
        return "reference_unresolved"
    return "correct" if candidate == reference else "wrong"


def compare_points(before, after, mode, baseline_truth, truth):
    old, new = point_rows(before, mode), point_rows(after, mode)
    if old.keys() != new.keys():
        raise ValueError("The baseline and remeasured clips differ")
    truth_by_name = {row["clip_id"]: row for row in truth["clips"]}
    baseline_by_name = {row["clip_id"]: row for row in baseline_truth["clips"]}
    details = []
    for name, (split, fields, side) in sorted(new.items()):
        if old[name][0] != split:
            raise ValueError(f"Split changed for {name}")
        row = {
            "clip": short_clip(name),
            "split": split,
            "before": old[name][1],
            "after": fields,
        }
        if split == "test":
            row["after_check"] = "not_scored"
        else:
            baseline_reference = point_reference(baseline_by_name[name], baseline_truth)
            reference = point_reference(truth_by_name[name], truth)
            row["before_check"] = point_status(old[name][2], baseline_reference)
            row["after_check"] = point_status(side, reference)
            if row["after_check"] == "wrong":
                row["after_wrong_evidence"] = {
                    "winner_side": side,
                    "projects_json_winner_side": reference,
                }
        details.append(row)
    return details


def statistics_cells(path, reading):
    payload = read(path)
    rows = payload["metric_snapshots"] if isinstance(payload, dict) else payload
    cells = {}
    for row in rows:
        filters = {
            key: value
            for key, value in row["filters"].items()
            if key
            not in {
                "confirmation_evidence",
                "generation",
                "input_policy",
                "mode",
                "fact_policy_sha256",
                "fact_policy",
            }
        }
        key = (
            row["metric_id"],
            row["subject_type"],
            row["subject_id"],
            json.dumps(filters, sort_keys=True),
        )
        if key in cells:
            raise ValueError(f"Duplicate statistic cell: {key}")
        evidence = (
            row
            if reading == "strict"
            else row["filters"]["confirmation_evidence"]["practical_estimate"]
        )
        value, lower, upper = (
            evidence["value"],
            evidence.get("lower_bound"),
            evidence.get("upper_bound"),
        )
        kind = (
            "interval"
            if lower is not None and upper is not None
            else "value"
            if value is not None
            else "unavailable"
        )
        cells[key] = {
            "kind": kind,
            "value": value,
            "lower_bound": lower,
            "upper_bound": upper,
        }
    return cells


def statistics(before, after):
    summary, changes = {}, {}
    for reading in ("strict", "practical"):
        old, new = statistics_cells(before, reading), statistics_cells(after, reading)
        deltas = [
            {
                "metric_id": key[0],
                "subject_type": key[1],
                "subject_id": key[2],
                "filters": json.loads(key[3]),
                "before": old.get(key),
                "after": new.get(key),
            }
            for key in sorted(old.keys() | new.keys(), key=repr)
            if old.get(key) != new.get(key)
        ]
        changes[reading] = deltas
        summary[reading] = {
            **{
                key: {
                    kind: sum(row["kind"] == kind for row in cells.values())
                    for kind in ("value", "interval", "unavailable")
                }
                for key, cells in (("before", old), ("after", new))
            },
            "changed": sum(
                row["before"] is not None and row["after"] is not None for row in deltas
            ),
            "added": sum(row["before"] is None for row in deltas),
            "removed": sum(row["after"] is None for row in deltas),
            "by_split": {split: None for split in SPLITS},
            "by_split_missing_reason": "Statistics are materialized at match scope without a split dimension.",
        }
    return summary, changes


def reviewed_baseline_qa():
    counts = {
        (row["split"], row["question_type"]): int(row["new"])
        for row in csv_rows(QA_BASELINE / "counts.csv")
    }
    evaluated, correct = Counter(), Counter()
    for row in csv_rows(QA_BASELINE / "agreement.csv"):
        key = row["split"], row["question_type"]
        if key[0] not in DEFAULT_SCORED_SPLITS:
            raise ValueError("Expected development-only QA comparisons")
        evaluated[key] += int(row["compared"])
        correct[key] += int(row["correct"])
    return counts, {key: score(n, n - correct[key]) for key, n in evaluated.items()}


def qa_results(directory, mode, references, qa_helper):
    tables, scope, snapshot_sha = load_snapshot(directory / "snapshot.json")
    policy = FactPolicy.load((directory / "policy.json").read_bytes())
    _, selected_gt = select_gt_release(tables, None)
    reviewed = {"reviewed_sequence": True, "annotated_sequence": False}.get(mode)
    ledger = project_facts(
        tables, scope, reviewed=reviewed, reviewed_gt_sha256=selected_gt
    )
    records, manifest, _ = qa_helper["read_release"](directory / "qa", LedgerQaRecord)
    if (
        manifest["snapshot_sha256"] != snapshot_sha
        or (directory / "qa" / "test.jsonl").exists()
    ):
        raise ValueError(f"{directory}: unexpected QA snapshot or test questions")
    builder = references(tables)
    refs, _ = builder.for_ledger(ledger, DEFAULT_SCORED_SPLITS)
    by_id = {row.id: row for row in ledger.records}
    events = {
        (row["clip_id"], row["source_event_id"]): row for row in tables["ball_events"]
    }
    geometry = {row["id"]: row for row in tables["shot_geometry_features"]}
    identities = defaultdict(list)
    for row in ledger.records:
        if row.kind == "player_identity":
            identities[row.subject.clip_db_id, row.subject.local_player_id].append(row)
    counts, evaluated, wrong = Counter(), Counter(), Counter()
    for question in records:
        key = question.split, question.question_type
        counts[key] += 1
        status, expected = qa_helper["answer_reference"](
            question, by_id, refs, builder, identities, geometry, events
        )
        if status == ReferenceStatus.INDEPENDENT:
            evaluated[key] += 1
            wrong[key] += question.answer.value != expected
    if manifest["policy_sha256"] != policy.sha256:
        raise ValueError(f"{directory}: QA used a different fact policy")
    return counts, {key: score(n, wrong[key]) for key, n in evaluated.items()}


def compare_qa(before, after):
    old_counts, old_checks = before
    new_counts, new_checks = after
    return [
        {
            "question_type": kind,
            "split": split,
            "before": old_counts.get((split, kind), 0),
            "after": new_counts.get((split, kind), 0),
            **(
                {
                    "before_checked": old_checks.get((split, kind), score(0, 0)),
                    "after_checked": new_checks.get((split, kind), score(0, 0)),
                }
                if split in DEFAULT_SCORED_SPLITS
                else {}
            ),
        }
        for split in SPLITS
        for kind in sorted(ALL_QUESTION_TYPES)
    ]


def line_review(tables):
    """Measure the fixed #3802 reviewed-sequence line reference cohort."""
    clips = {row["id"]: row["clip_id"] for row in tables["clips"]}
    events = {row["id"]: row for row in tables["ball_events"]}
    geometry = {
        (
            clips[events[row["ball_event_id"]]["clip_id"]],
            events[row["ball_event_id"]]["frame"],
        ): row
        for row in tables["shot_geometry_features"]
    }
    rows = []
    for reference in csv_rows(LINE_BASELINE / "line-references.csv"):
        if reference["split"] not in DEFAULT_SCORED_SPLITS:
            raise ValueError("The #3802 line cohort must contain only train and val")
        clip, frame = reference["clip"], int(reference["frame"])
        row = geometry.get((clip, frame))
        rows.append(
            {
                "clip": short_clip(clip),
                "frame": frame,
                "split": reference["split"],
                "reference": reference["label"],
                "reference_source": reference["source"],
                "before": reference["before_landing_result"],
                "previously_measured_after": reference["after_landing_result"],
                "after": row["landing_result"] if row else None,
                "after_missing_reason": row["landing_missing_reason"]
                if row
                else "geometry_row_missing",
                "margin_m": row["line_margin_m"] if row else None,
                "error_xy_m": row["quality_json"].get("line_call_error_xy_m")
                if row
                else None,
            }
        )
    return rows


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    baseline_truth, _, _ = load_snapshot(args.before / "truth" / "snapshot.json")
    truth, _, _ = load_snapshot(args.truth)
    if any(
        {row["v4_manifest_sha256"] for row in tables["ingest_runs"]} != {V6_MANIFEST}
        for tables in (baseline_truth, truth)
    ):
        raise ValueError(
            "The GT baseline and remeasurements must use the fixed V6 manifest"
        )
    after_gt_sha = read(args.after / "input-pins.json")["outcome_gt"]
    baseline_truth = for_scored_splits(
        {**baseline_truth, **_select_gt(baseline_truth, TERMINAL_GT_V2_SHA256)},
        DEFAULT_SCORED_SPLITS,
    )
    truth = for_scored_splits(
        {**truth, **_select_gt(truth, after_gt_sha)}, DEFAULT_SCORED_SPLITS
    )
    benchmark = IdentityBenchmark.load(args.benchmark, V6_MANIFEST)
    visual, visual_sha = read_visual_labels(
        args.hitter, {name: clip.split for name, clip in benchmark.clips.items()}
    )
    if visual_sha != "6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2":
        raise ValueError("Visual hitter reference changed")

    def reference_reader(reference_tables, gt_sha):
        policy = OutcomeGtPolicy.from_args(
            gt_sha, ("human_reviewed", "human_corrected"), "high"
        )
        annotation = None
        if not any(
            row["evidence_json"].get("source") == "annotation"
            for row in reference_tables["player_identity_maps"]
        ):
            annotation = _native_identity_reference(
                benchmark, reference_tables["clips"]
            )

        def references(tables):
            return References(
                for_scored_splits(tables, DEFAULT_SCORED_SPLITS),
                reference_tables,
                visual,
                visual_sha,
                policy,
                annotation=annotation,
            )

        return references

    baseline_references = reference_reader(baseline_truth, TERMINAL_GT_V2_SHA256)
    references = reference_reader(truth, after_gt_sha)
    qa_helper = runpy.run_path(str(QA_BASELINE / "compare.py"))
    configurations = {}
    all_changes = {}
    for mode in MODES:
        old, new = args.before / mode, args.after / mode
        facts, reasons = fact_summary(
            read(old / "audit.json"), read(new / "audit.json")
        )
        admits, checked = readings(
            read(old / "comparison.json"), read(new / "policy-comparison.json")
        )
        stats, changed = statistics(old / "statistics.json", new / "statistics.json")
        all_changes[mode] = changed
        old_tables, _, _ = load_snapshot(old / "snapshot.json")
        new_tables, _, _ = load_snapshot(new / "snapshot.json")
        if mode == "reviewed_sequence":
            write(out / "line_review.json", line_review(new_tables))
        old_qa = (
            reviewed_baseline_qa()
            if mode == "reviewed_sequence"
            else qa_results(old, mode, baseline_references, qa_helper)
        )
        new_qa = qa_results(new, mode, references, qa_helper)
        old_facts, new_facts = read(old / "facts.json"), read(new / "facts.json")
        configurations[mode] = {
            "facts": facts,
            "hold_reasons": reasons,
            "hold_origins": hold_origins(new_facts),
            "points": compare_points(
                old_tables, new_tables, mode, baseline_truth, truth
            ),
            "readings": admits,
            "reading_checked": checked,
            "policy_groups": policy_groups(
                read(old / "policy.json"), read(new / "policy.json")
            ),
            "statistics": stats,
            "qa": compare_qa(old_qa, new_qa),
            "mismatches": mismatches(
                mismatch_rows(old_facts, read(old / "scenes.json")),
                mismatch_rows(new_facts, read(new / "scenes.json")),
            ),
        }
    write(out / "statistics_changed.json", all_changes)
    write(
        out / "before_after.json",
        {
            "schema": "parent3714_before_after.v1",
            "before": {
                "commit": "86cc41d50eb81e4f878df614036f61a74b5d2e06",
                "outcome_gt_sha256": TERMINAL_GT_V2_SHA256,
                "description": "Frozen audits from #3718 and #3737, annotated scope and statistics from #3752, and reviewed QA from #3754.",
            },
            "after": {
                "commit": (args.after / "reviewed" / "implementation-head")
                .read_text()
                .strip(),
                "outcome_gt_sha256": after_gt_sha,
                "description": "Meiji V6 rebuilt in a dedicated PostgreSQL container with main's point rules. Only train and val are scored.",
            },
            "configurations": configurations,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "truth", "benchmark", "hitter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
