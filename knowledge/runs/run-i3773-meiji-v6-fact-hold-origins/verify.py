"""Verify same-input fact, audit, scene, policy and statistics compatibility."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

MODES = ("reviewed_sequence", "auto")
ADDITIONS = ("hold_origin", "hold_origin_missing_reason")
SCORE_KINDS = ("point_winner", "point_winner_pair", "score_before", "score_after")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def legacy(row):
    return {key: value for key, value in row.items() if key not in ADDITIONS}


def readme_codes(path):
    lines = path.read_text().split("#### Hold reasons and upstream causes", 1)[1]
    table = lines.split("#### Audit the fact ledger", 1)[0]
    return {
        code
        for line in table.splitlines()
        if line.startswith("| `")
        for code in re.findall(r"`([a-z][a-z0-9_]+)`", line.split("|")[1])
    }


def validate_origins(records, scenes, documented):
    reasons = set()
    for row in records:
        if row["decision"] != "held":
            assert not set(ADDITIONS).intersection(row), row["id"]
            continue
        origin = row.get("hold_origin")
        missing = row.get("hold_origin_missing_reason")
        assert (origin is None) != (missing is None), row["id"]
        reasons.add(row["hold_reason"])
        scene = scenes["records"][row["id"]]
        assert [row.get(k) for k in ADDITIONS] == [scene.get(k) for k in ADDITIONS], (
            row["id"]
        )
        if missing is not None:
            reasons.add(missing)
            continue
        assert origin["stage"] and origin["rule"] == row["hold_reason"]
        assert isinstance(origin["thresholds"], dict) and origin["observations"]
        assert origin["upstream_reason_codes"]
        if row["prediction"] is not None:
            assert origin["prediction_selection"]["method"]
            assert isinstance(origin["prediction_selection"]["tied"], bool)
        reasons.update(origin["upstream_reason_codes"])
    assert not reasons - documented, sorted(reasons - documented)
    return sorted(reasons)


def validate_sequence_scenes(scenes):
    assert scenes["schema_version"] == "analytics_fact_audit_scenes.v1"
    points = scenes["score_sequence_points"]
    assert points
    for key, point in points.items():
        for direction, opposite in (("previous", "next"), ("next", "previous")):
            neighbor = point[f"{direction}_point_id"]
            if neighbor is not None:
                assert points[neighbor][f"{opposite}_point_id"] == key
                assert points[neighbor]["sequence_run_id"] == point["sequence_run_id"]
                assert points[neighbor]["match_context_id"] == point["match_context_id"]
        for field in ("score_before", "score_after", "winner_team"):
            assert set(point[field]) == {"confirmed", "candidates", "hold_reason"}
    for row in scenes["records"].values():
        point = row.get("score_sequence_point_id")
        origin = row.get("hold_origin") or {}
        if origin_point := origin.get("observations", {}).get("point_ref"):
            assert origin_point == point
        if point is not None:
            assert points[point]["clip_id"] == row["clip_id"]
        if row["split"] == "test":
            assert "reference" not in row and "correct" not in row


def mode_report(directory, mode, documented):
    before = directory / "before" / mode
    after = directory / "after" / mode

    def artifact(prefix, suffix):
        return prefix.with_name(prefix.name + "-" + suffix + ".json")

    def output(prefix, suffix):
        return load(artifact(prefix, suffix))

    old_facts = output(before, "facts")
    new_facts = output(after, "facts")
    records = new_facts["records"]
    assert {**new_facts, "records": [legacy(row) for row in records]} == old_facts, mode
    for reading in ("strict", "teacher", "practical"):
        old_view = output(before, reading)
        new_view = output(after, reading)
        assert {
            **new_view,
            "records": [legacy(row) for row in new_view["records"]],
        } == old_view, (mode, reading)

    old_policy = output(before, "policy")
    new_policy = output(after, "policy")
    # The receipts bind different audit and ledger digests. The policy groups,
    # evaluations and thresholds must be identical.
    for key in ("groups", "thresholds"):
        assert old_policy[key] == new_policy[key], (mode, key)
    old_audit = output(before, "audit")
    new_audit = output(after, "audit")
    assert new_audit["scored_splits"] == ["train", "val"]
    assert all(
        old_audit[key] == new_audit[key]
        for key in ("groups", "held_prediction_groups", "roots", "qa_exclusions")
    ), mode

    report = {
        name: digest(artifact(after, name)) for name in ("audit", "facts", "scenes")
    }
    for name in ("audit", "scenes"):
        assert report[name] == digest(artifact(after, name + "-replay")), (mode, name)
    scenes = output(after, "scenes")
    codes = validate_origins(records, scenes, documented)
    validate_sequence_scenes(scenes)
    for group in new_audit["held_origin_groups"]:
        if group["split"] == "test":
            assert set(group) == {
                "split",
                "kind",
                "upstream_reason_code",
                "count",
                "root",
                "inherited",
                "duplicate_clip_records",
            }, group

    statistics = artifact(after, "statistics")
    assert digest(statistics) == digest(artifact(before, "statistics")), mode
    cells = load(statistics)
    confirmed = Counter(
        row["subject"]["split"] for row in records if row["decision"] == "confirmed"
    )
    coverage = new_audit["hold_origin_coverage"]
    for row in coverage:
        assert row["held"] == row["available"] + sum(row["missing_by_reason"].values())
        assert row["held"] == sum(
            fact["subject"]["split"] == row["split"] and fact["decision"] == "held"
            for fact in records
        )
    return {
        "strict_cells_byte_equal": len(cells),
        "policy_groups_equal": len(new_policy["groups"]),
        "confirmed": dict(sorted(confirmed.items())),
        "hold_origin_coverage": coverage,
        "documented_codes_verified": codes,
        "sha256": {**report, "statistics": digest(statistics)},
        "scored_splits": new_audit["scored_splits"],
        "winner_and_score_causes": [
            {
                key: row[key]
                for key in (
                    "split",
                    "kind",
                    "upstream_reason_code",
                    "count",
                    "held_prediction_correct",
                    "held_prediction_evaluated",
                    "held_prediction_accuracy",
                )
                if key in row
            }
            for row in new_audit["held_origin_groups"]
            if row["kind"] in SCORE_KINDS
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("readme", type=Path)
    args = parser.parse_args()
    documented_codes = readme_codes(args.readme)
    results = {
        mode: mode_report(args.directory, mode, documented_codes) for mode in MODES
    }
    print(json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2))
