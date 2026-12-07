"""Check the pinned outputs and publish compact train/val and issue tables."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

MODES = ("reviewed_sequence", "auto")
READINGS = ("strict", "teacher", "practical")
SCORED = ("train", "val")
SERVE_HOLDS = {"gt_serve_number_unresolved", "terminal_gt_visual_serve_result_unknown"}
PAIR_HOLDS = {"court_roster_incomplete", "court_roster_not_stable"}
OLD_QA_VOCABULARY = {"video_000/clip_007", "video_000/clip_046", "video_000/clip_065"}
OUTPUT_FILES = ("audit", "policy", "comparison", "facts", "scenes", *READINGS)
BASELINE_AUDITS = {
    "reviewed_sequence": "61a36ddbfa23139e60c8b1d8ecf5b1f613507c799be8422c3fe9e1b1b4a72591",
    "auto": "76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e",
}


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows_by_id(path):
    return {row["id"]: row for row in load(path)["records"]}


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_profile(mode, out, before):
    paths = {name: out / f"{mode}-{name}.json" for name in OUTPUT_FILES}
    shas = {name: digest(path) for name, path in paths.items()}

    assert digest(before / f"{mode}-audit.json") == BASELINE_AUDITS[mode]
    assert (out / f"{mode}-policy-repeat.json").read_bytes() == paths[
        "policy"
    ].read_bytes()
    assert (out / f"{mode}-audit-repeat.json").read_bytes() == paths[
        "audit"
    ].read_bytes()
    audit, policy, comparison = (
        load(paths[name]) for name in ("audit", "policy", "comparison")
    )
    assert audit["clips_by_split"] == {"train": 47, "val": 11, "test": 11}
    assert policy["audit_sha256"] == comparison["audit_sha256"] == shas["audit"]
    assert audit["inputs"]["ledger_sha256"] == shas["facts"]
    assert comparison["policy_sha256"] == shas["policy"]
    assert policy["training"]["inputs"] == audit["inputs"]
    assert audit["scored_splits"] == comparison["scored_splits"] == list(SCORED)
    for rows in (
        audit["groups"],
        audit["held_prediction_groups"],
        audit["qa_exclusions"],
        comparison["groups"],
    ):
        assert all(
            all(
                not (
                    key.endswith(("_correct", "_wrong", "_evaluated"))
                    or key in ("wrong", "evaluated", "reference_available")
                )
                for key in row
            )
            for row in rows
            if row["split"] == "test"
        )

    raw = rows_by_id(paths["facts"])
    old = rows_by_id(before / f"{mode}-facts.json")
    assert old.keys() == raw.keys()
    old_confirmed = {
        key: row for key, row in old.items() if row["decision"] == "confirmed"
    }
    assert old_confirmed == {
        key: row for key, row in raw.items() if row["decision"] == "confirmed"
    }
    for key, row in raw.items():
        assert row["decision"] == old[key]["decision"]
        assert row["blocking_dependencies"] == old[key]["blocking_dependencies"]
    for reading in READINGS:
        selected = rows_by_id(paths[reading])
        if reading == "strict":
            assert selected.keys() == old_confirmed.keys()
        for key, entry in selected.items():
            original = raw[key]
            assert all(entry[field] == value for field, value in original.items())
            assert entry["adopted_value"] == (
                original["prediction"]["value"]
                if original["prediction"]
                else original["value"]
            )
            assert entry["policy"]["policy_sha256"] == shas["policy"]
            assert reading in entry["policy"]["readings"]
        adopted = Counter(
            (row["subject"]["split"], row["kind"]) for row in selected.values()
        )
        assert all(
            row["adopted"] == adopted[row["split"], row["kind"]]
            for row in comparison["groups"]
            if row["mode"] == reading
        )

    previous = load(before / f"{mode}-scenes.json")
    scenes = load(paths["scenes"])
    assert scenes["clips"] == previous["clips"]
    assert scenes["records"].keys() == previous["records"].keys()
    for key, row in scenes["records"].items():
        assert row.keys() == previous["records"][key].keys() | {"policy"}
        assert row["policy"]["policy_sha256"] == shas["policy"]
        if row["split"] == "test":
            assert {"correct", "reference"}.isdisjoint(row)
        elif row["kind"] == "scoring_team":
            for witness in row["reference"]["witnesses"]:
                assert all(
                    anchor["split"] == row["split"]
                    for anchor in witness["evidence"]["scoring_anchors"]
                )
    summary = {
        "head": (out / f"{mode}-head").read_text().strip(),
        "sha256": shas,
        "baseline_audit_sha256": BASELINE_AUDITS[mode],
        "strict_records": len(old_confirmed),
        "ledger_records": len(raw),
        "scenes": len(scenes["records"]),
        "audit_elapsed_seconds": float((out / f"{mode}-audit.seconds").read_text()),
        "policy_comparison_scenes_elapsed_seconds": float(
            (out / f"{mode}-scenes.seconds").read_text()
        ),
    }
    return raw, old, scenes["records"], comparison, summary


def new_predictions(mode, raw, old, scenes):
    counts = defaultdict(Counter)
    seen = set()
    for row in sorted(
        raw.values(), key=lambda row: (row["subject"]["split"] != "train", row["id"])
    ):
        prediction = row["prediction"]
        subject = row["subject"]
        if prediction is None or old[row["id"]]["prediction"] is not None:
            continue
        source = prediction["source"]["kind"]
        group = (row["kind"], row["hold_reason"], source)
        split = subject["split"]
        if split not in SCORED:
            continue
        key = (subject["match_context_id"], subject["identity_key"], *group)
        counts[split, *group]["added"] += 1
        scene = scenes[row["id"]]
        status = scene["reference"]["status"]
        counts[split, *group][status] += 1
        correct = scene.get("correct")
        if correct is not None and key not in seen:
            seen.add(key)
            counts[split, *group]["compared"] += 1
            counts[split, *group]["correct"] += correct
    for (split, kind, reason, source), count in sorted(counts.items()):
        yield {
            "configuration": mode,
            "split": split,
            "kind": kind,
            "hold_reason": reason,
            "prediction_source_kind": source,
            "added": count["added"],
            "compared": count["compared"],
            "correct": count["correct"],
            "same_source": count["reference_same_source"],
            "reference_unresolved": count["reference_unresolved"],
            "reference_missing": count["reference_missing"],
        }


def historical_qa(qa_path, pins):
    assert digest(qa_path) == pins["files_sha256"]["train.jsonl"]
    questions = {}
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["question_type"] == "point_terminal_cause":
            [label] = [
                item
                for item in row["evidence"]
                if item["table"] == "point_outcome_gt_labels"
            ]
            questions[label["row_id"]] = row["question_id"]
    assert (
        len(questions) == pins["question_type_counts"]["train"]["point_terminal_cause"]
    )
    return questions


def issue_rows(raw, scenes, qa, policy_sha256):
    matches = []
    old_end_frame = old_vocabulary = 0
    focused_serves = {
        row["subject"]["event_id"]
        for row in raw.values()
        if row["subject"]["event_id"] is not None and row["hold_reason"] in SERVE_HOLDS
    }
    for row in raw.values():
        subject, source = row["subject"], row["source"]
        kind, clip, reason = row["kind"], subject["clip_id"], row["hold_reason"]
        issue_condition = ""
        qa_question = ""
        if kind == "scoring_team" and reason == "no_confirmed_scoring_anchor":
            item = 1
        elif kind == "court_pair" and reason in PAIR_HOLDS:
            item = 2
        elif kind in {"serve_number", "serve_result"} and (
            reason in SERVE_HOLDS
            or subject["event_id"] in focused_serves
            or (clip == "video_000/clip_041" and subject["source_event_id"] == "e011")
        ):
            item = 3
        elif (
            kind == "terminal_cause"
            and source["table"] == "point_outcome_gt_labels"
            and subject["split"] == "train"
            and (subject["frame"] is None or clip in OLD_QA_VOCABULARY)
        ):
            item = 4
            issue_condition = (
                "terminal_frame_missing"
                if subject["frame"] is None
                else "outside_old_vocabulary"
            )
            old_end_frame += issue_condition == "terminal_frame_missing"
            old_vocabulary += issue_condition == "outside_old_vocabulary"
            qa_question = qa.get(source["row_id"], "")
        else:
            continue
        entry = scenes.get(row["id"])
        if row["decision"] == "confirmed":
            verdict, diagnostic, readings = "", "", "strict|teacher|practical"
        elif row["decision"] == "not_applicable":
            verdict, diagnostic, readings = "", "not_applicable", ""
        else:
            assert entry is not None
            annotation = entry["policy"]
            verdict = annotation["policy_decision"]
            diagnostic = annotation["reason"]
            readings = "|".join(annotation["readings"])
        prediction = row["prediction"] or {}
        origin = prediction.get("source", {})
        matches.append(
            {
                "issue_item": item,
                "split": subject["split"],
                "clip_id": clip,
                "record_id": row["id"],
                "kind": kind,
                "frame": subject["frame"],
                "end_frame": subject["end_frame"],
                "source_event_id": subject["source_event_id"],
                "decision": row["decision"],
                "value": row["value"],
                "hold_reason": reason,
                "prediction": prediction.get("value"),
                "prediction_source_kind": origin.get("kind"),
                "prediction_source": "/".join(
                    str(origin[key]) for key in ("table", "row_id", "field")
                )
                if origin
                else "",
                "prediction_missing_reason": row["prediction_missing_reason"],
                "candidate_values": json.dumps(
                    [value["value"] for value in row["candidates"]], ensure_ascii=False
                ),
                "policy_sha256": policy_sha256,
                "policy_decision": verdict,
                "policy_diagnostic": diagnostic,
                "readings": readings,
                "original_qa_exclusion": issue_condition,
                "current_qa_question_id": qa_question,
            }
        )
    assert (old_end_frame, old_vocabulary) == (11, 3)
    return sorted(
        matches,
        key=lambda row: (
            row["issue_item"],
            row["split"],
            row["clip_id"],
            row["record_id"],
        ),
    )


def main():
    out, before, bundle, baseline_receipts = map(Path, sys.argv[1:])
    baseline = load(baseline_receipts)
    receipts = {
        "configurations": {},
        "statistics_cells": {},
        "scored_splits": list(SCORED),
    }
    readings, additions = [], []
    for mode in MODES:
        raw, old, scenes, comparison, summary = validate_profile(mode, out, before)
        receipts["configurations"][mode] = summary
        for suffix in ("policy", "comparison"):
            name = f"{mode}-{suffix}.json"
            (bundle / name).write_bytes((out / name).read_bytes())
        readings.extend(
            {"configuration": mode, **row}
            for row in comparison["groups"]
            if row["split"] in SCORED
        )
        additions.extend(new_predictions(mode, raw, old, scenes))
        if mode == "reviewed_sequence":
            qa_path = before / "qa-recheck/qa/train.jsonl"
            qa = historical_qa(qa_path, baseline["db_qa"])
            selected = issue_rows(raw, scenes, qa, summary["sha256"]["policy"])
            write_csv(bundle / "issue-3694-records.csv", selected[0].keys(), selected)
            receipts["issue_3694"] = {
                "records_by_item": Counter(str(row["issue_item"]) for row in selected),
                "historical_qa_exclusions_now_asked": sum(
                    bool(row["current_qa_question_id"]) for row in selected
                ),
                "qa_train_sha256": digest(qa_path),
            }

    for mode, baseline_info in baseline["statistics_cells"].items():
        actual = out / f"{mode}-statistics.json"
        earlier = before / f"{mode}.after.json"
        count = len(load(actual))
        assert actual.read_bytes() == earlier.read_bytes()
        assert digest(actual) == baseline_info["identical_sha256"]
        assert count == baseline_info["count"]
        receipts["statistics_cells"][mode] = {"count": count, "sha256": digest(actual)}
    assert len({row["head"] for row in receipts["configurations"].values()}) == 1
    write_csv(bundle / "admitted-train-val.csv", readings[0].keys(), readings)
    write_csv(
        bundle / "added-predictions-train-val.csv", additions[0].keys(), additions
    )
    (bundle / "receipts.json").write_text(
        json.dumps(receipts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "Both policies reproduced byte for byte. Confirmed facts, scene keys and all 10,060 cells match. Scored splits: train, val."
    )


if __name__ == "__main__":
    main()
