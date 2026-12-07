"""Compare two V6 S3 generations using half-open frames and independent annotation IDs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

MODES = ("reviewed_sequence", "auto")
SCORED_SPLITS = ("train", "val")
PAIR_FIELDS = ("court_side", "pair_key", "scoring_team")
ATTRIBUTION_FIELDS = (
    "global_player_id", "pair_key", "scoring_team", "court_side", "identity_missing_reason",
    "pair_missing_reason", "scoring_team_missing_reason",
)
STRICT_FIELDS = (
    "value", "numerator", "denominator", "candidate_count", "resolved_count", "unknown_count",
    "lower_bound", "upper_bound", "status", "estimate_kind", "excluded_by_reason",
)


def load(path: Path):
    return json.loads(path.read_bytes())


def dump(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def by_id(rows):
    return {row["id"]: row for row in rows}


def group(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    return grouped


def frames(row):
    return range(row["start_frame"], row["end_frame"])


def counts_by_length(lengths):
    return len(lengths), sum(lengths), median(lengths) if lengths else None, max(lengths, default=None)


def partition_clip_intervals(tables):
    for clip in tables["clips"]:
        rows = [row for row in tables["team_pair_assignments"] if row["clip_id"] == clip["id"]]
        grouped = group(rows, lambda row: (row["start_frame"], row["end_frame"]))
        intervals = []
        cursor = 0
        for (start, end), entries in sorted(grouped.items()):
            assert cursor == start
            assert len(entries) == 1 or {row["court_side"] for row in entries} == {-1, 1}
            reasons = {row["evidence_json"]["pair_missing_reason"] for row in entries}
            assert len(reasons) == 1
            reason = reasons.pop()
            assert (reason is None) == (len(entries) == 2)
            key = None if reason else tuple(
                row["pair_key"] for row in sorted(entries, key=lambda row: row["court_side"])
            )
            intervals.append((start, end, key, reason))
            cursor = end
        assert cursor == clip["num_frames"]
        yield clip, intervals


def gap_distributions(tables):
    result = defaultdict(list)
    for clip, intervals in partition_clip_intervals(tables):
        def store(grain, index, units):
            start, end, _, reason = units[index]
            if reason is None:
                return
            left = units[index - 1][2] if index > 0 else None
            right = units[index + 1][2] if index + 1 < len(units) else None
            if start == 0 or end == clip["num_frames"]:
                category = "clip_edge"
            elif left is None or right is None:
                category = "missing_flank"
            else:
                category = "same" if left == right else "different"
            result[grain, clip["split"], category].append(end - start)

        for index in range(len(intervals)):
            store("row", index, intervals)
        runs = []
        for held, run in groupby(intervals, key=lambda interval: interval[3] is not None):
            entries = list(run)
            if held:
                runs.append((entries[0][0], entries[-1][1], None, "held"))
            else:
                runs.extend(entries)
        for index in range(len(runs)):
            store("contiguous_gap", index, runs)
    return result


def assignment_counts(tables):
    clips = by_id(tables["clips"])
    result = defaultdict(list)
    for row in tables["team_pair_assignments"]:
        split = clips[row["clip_id"]]["split"]
        result[split, row["evidence_json"]["pair_missing_reason"] or "assigned"].append(len(frames(row)))
    return result


def assignments_at_frames(tables):
    clips = by_id(tables["clips"])
    active = {}
    for row in tables["team_pair_assignments"]:
        if row["pair_key"] is None:
            continue
        clip = clips[row["clip_id"]]["clip_id"]
        for frame in frames(row):
            key = clip, frame, row["court_side"]
            assert key not in active
            active[key] = row
    return active


def identity_map(tables):
    clips = by_id(tables["clips"])
    return sorted((
        clips[row["clip_id"]]["clip_id"], row["local_player_id"], row["start_frame"],
        row["end_frame"], row["global_player_id"] or "", row["mapping_version"],
    ) for row in tables["player_identity_maps"])


def verify_pairs(before, after, truth, identity_mapping):
    """Compare stable reference overlaps and newly filled frames with available GT track IDs."""
    assert identity_map(before) == identity_map(after)
    old_frames, new_frames, gt_frames = map(assignments_at_frames, (before, after, truth))
    assert set(old_frames) <= set(new_frames)
    assert all(tuple(row[field] for field in PAIR_FIELDS) == tuple(new_frames[key][field] for field in PAIR_FIELDS)
               for key, row in old_frames.items())
    before_clips, after_clips, truth_clips = (by_id(tables["clips"]) for tables in (before, after, truth))
    truth_maps = group(truth["player_identity_maps"], lambda row: (
        truth_clips[row["clip_id"]]["clip_id"], row["local_player_id"],
    ))
    local_maps = by_id(after["player_identity_maps"])
    confirmed_before = Counter()
    new_frames_by_side = Counter()
    new_gaps = set()
    assessed_gaps = set()
    for row in before["team_pair_assignments"]:
        clip = before_clips[row["clip_id"]]
        side, pair_key = row["court_side"], row["pair_key"]
        if pair_key is None or clip["split"] not in SCORED_SPLITS:
            continue
        referents = {reference["pair_key"] for frame in frames(row)
                     if (reference := gt_frames.get((clip["clip_id"], frame, side))) is not None}
        if referents:
            translated = sorted(identity_mapping[member] for member in json.loads(pair_key))
            assert all(translated == sorted(json.loads(key)) for key in referents), (clip["clip_id"], row)
            confirmed_before[clip["split"]] += 1

    for row in after["team_pair_assignments"]:
        clip = after_clips[row["clip_id"]]
        if not row["evidence_json"].get("bridged_gaps"):
            continue
        side = row["court_side"]
        mapped_players = [local_maps[row[key]] for key in ("first_identity_map_id", "second_identity_map_id")]
        for gap in row["evidence_json"]["bridged_gaps"]:
            gap_key = clip["clip_id"], gap["start_frame"], gap["end_frame"]
            new_gaps.add((clip["split"], gap_key))
            assert gap["start_frame"] - 1 in frames(row) and gap["end_frame"] in frames(row)
            for frame in frames(gap):
                key = clip["clip_id"], frame, side
                assert key not in old_frames
                assert all(frame in frames(player) for player in mapped_players)
                new_frames_by_side[clip["split"], "assigned"] += 1
                if clip["split"] not in SCORED_SPLITS:
                    continue
                observed_id_sets = [
                    {m["global_player_id"] for m in truth_maps[clip["clip_id"], player["local_player_id"]]
                     if frame in frames(m) and m["global_player_id"] is not None}
                    for player in mapped_players
                ]
                if all(len(ids) == 1 for ids in observed_id_sets):
                    new_frames_by_side[clip["split"], "independent_ids"] += 1
                    expected = {identity_mapping[player["global_player_id"]] for player in mapped_players}
                    assert expected == set.union(*observed_id_sets), (clip["clip_id"], frame, side)
                    assessed_gaps.add((clip["split"], gap_key, side))
                if key in gt_frames:
                    expected = sorted(identity_mapping[member] for member in json.loads(row["pair_key"]))
                    assert expected == sorted(json.loads(gt_frames[key]["pair_key"])), key
                    new_frames_by_side[clip["split"], "independent_court_end"] += 1
    assert len(new_frames) - len(old_frames) == sum(
        count for (_, kind), count in new_frames_by_side.items() if kind == "assigned"
    )
    return {
        "baseline_independent_assignments_preserved": dict(confirmed_before),
        "gaps": dict(Counter(split for split, _ in new_gaps)),
        "frame_side_counts": {f"{split}/{kind}": count for (split, kind), count in new_frames_by_side.items()},
        "bridged_gap_sides_with_independent_ids": dict(Counter(split for split, _, _ in assessed_gaps)),
    }


def verify_scoring_teams(ledger_path, tables, truth, identity_mapping):
    clips = by_id(tables["clips"])
    assignments = by_id(tables["team_pair_assignments"])
    ground_teams = group(
        (row for row in truth["team_pair_assignments"] if row["scoring_team"] is not None),
        lambda row: tuple(sorted(json.loads(row["pair_key"]))),
    )
    result = Counter()
    for fact in load(ledger_path)["records"]:
        if fact["kind"] != "scoring_team" or fact["decision"] != "confirmed":
            continue
        if fact["source"]["table"] != "team_pair_assignments":
            continue
        row = assignments[fact["source"]["row_id"]]
        if not row["evidence_json"].get("bridged_gaps"):
            continue
        start, stop = fact["subject"]["frame"], fact["subject"]["end_frame"]
        covered = sum(
            max(0, min(stop, gap["end_frame"]) - max(start, gap["start_frame"]))
            for gap in row["evidence_json"]["bridged_gaps"]
        )
        if not covered:
            continue
        split = clips[row["clip_id"]]["split"]
        result[split, "confirmed_gap_frames"] += covered
        if split in SCORED_SPLITS:
            gt_key = tuple(sorted(identity_mapping[gid] for gid in json.loads(row["pair_key"])))
            candidates = {item["scoring_team"] for item in ground_teams[gt_key]}
            if len(candidates) == 1:
                assert candidates == {fact["value"]}, (fact["subject"], candidates)
                result[split, "independent_team_frame_checks"] += covered
    return {f"{split}/{kind}": count for (split, kind), count in result.items()}


def audit_matches(audit):
    result = defaultdict(Counter)
    assert audit["scored_splits"] == list(SCORED_SPLITS)
    for row in audit["groups"]:
        if row["split"] not in SCORED_SPLITS or row["kind"] not in ("court_pair", "scoring_team"):
            continue
        result[f'{row["split"]}/{row["kind"]}'].update({
            field: row[field] for field in ("confirmed_correct", "confirmed_evaluated", "confirmed_wrong")
        })
    return result


def ledger_counts(path, position_pin=None):
    records = load(path)["records"]
    position_pins = {
        row["metadata"]["input_sha256"] for row in records if row["kind"] == "player_position_zone"
    }
    if position_pin is None and len(position_pins) > 1:
        raise ValueError(f"Select a positioning generation for {path}")
    if position_pin is not None and position_pin not in position_pins:
        raise ValueError(f"Positioning evidence {position_pin} is absent from {path}")
    counts = Counter()
    historical_positions = 0
    for row in records:
        if (row["kind"] == "player_position_zone" and position_pin is not None
                and row["metadata"]["input_sha256"] != position_pin):
            historical_positions += 1
            continue
        counts[row["subject"]["split"] or "unassigned", row["kind"], row["decision"], row["hold_reason"] or ""] += 1
    return counts, historical_positions


def stable_key(row):
    filters = {key: value for key, value in row["filters"].items()
               if key not in ("generation", "input_policy", "confirmation_evidence")}
    return row["metric_id"], row["subject_type"], row["subject_id"], row["bin_version"] or "", json.dumps(filters, sort_keys=True)


def stats_cells(path, reading):
    result = {}
    for row in load(path):
        key = stable_key(row)
        assert key not in result, key
        if reading == "strict":
            result[key] = {field: row.get(field) for field in STRICT_FIELDS}
        else:
            estimate = row["filters"].get("confirmation_evidence", {}).get("practical_estimate", {})
            result[key] = estimate
    return result


def changed_records(old, new):
    for key in sorted(old.keys() | new.keys()):
        left, right = old.get(key), new.get(key)
        if left != right:
            yield key, left, right


def contact_attributions(tables):
    return {
        (row["dataset_clip_id"], row["source_event_id"]): {field: row[field] for field in ATTRIBUTION_FIELDS}
        for row in tables["shot_attributions"]
    }


def point_teams(tables):
    clips = by_id(tables["clips"])
    return {
        (clips[row["clip_id"]]["clip_id"], row["point_key"]): {
            field: row[field] for field in ("server_team", "winner_team", "score_status")
        }
        for row in tables["points"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("baseline_audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, baseline, output = args.capture, args.baseline_audit, args.output
    output.mkdir(parents=True, exist_ok=True)
    reference = load(root / "gt/tables.json")
    position_pin = load(root / "reviewed-positioning.json")["input_sha256"]
    report = {}
    pair_rows, gap_rows, ledger_rows, stats_rows, attribution_rows = [], [], [], [], []
    value_rows = []
    changed_by_metric = Counter()
    value_changed_by_metric = Counter()
    for mode in MODES:
        old, new = (load(root / mode / version / "tables.json") for version in ("before", "after"))
        audit_before = load(baseline / f"{mode}-audit.json")
        audit_after = load(root / f"{mode}-audit-after.json")
        assert audit_before["identity_mapping_fit_on_train"] == audit_after["identity_mapping_fit_on_train"]
        pair_check = verify_pairs(old, new, reference, audit_after["identity_mapping_fit_on_train"])
        assert pair_check["baseline_independent_assignments_preserved"] == {"train": 164, "val": 38}
        after_accuracy = audit_matches(audit_after)
        assert all(not row["confirmed_wrong"] for key, row in after_accuracy.items() if key.endswith("/court_pair"))
        report[mode] = {
            "correctness_before": audit_matches(audit_before), "correctness_after": after_accuracy,
            **pair_check, "downstream": {},
        }
        for version, tables in (("before", old), ("after", new)):
            lengths = assignment_counts(tables)
            for (split, reason), group_lengths in sorted(lengths.items()):
                pair_rows.append((mode, version, split, reason, *counts_by_length(group_lengths)))
            if version == "before":
                for (grain, split, category), gaps in sorted(gap_distributions(tables).items()):
                    length_histogram = json.dumps(dict(sorted(Counter(gaps).items())))
                    gap_rows.append((mode, grain, split, category, *counts_by_length(gaps), length_histogram))
        clip_splits = {row["clip_id"]: row["split"] for row in old["clips"]}
        for label, extract in (("shot", contact_attributions), ("point", point_teams)):
            changes_by_split = Counter()
            for key, left, right in changed_records(extract(old), extract(new)):
                split = clip_splits[key[0]]
                changes_by_split[split] += 1
                if split in SCORED_SPLITS:
                    attribution_rows.append((mode, label, *key, json.dumps(left), json.dumps(right)))
            report[mode][f"changed_{label}_counts"] = changes_by_split
        for variant, capture_dir in (("main", root / mode), ("3752", root / "compat" / mode)):
            before_dir, after_dir = (capture_dir / stage for stage in ("before", "after"))
            before_ledger, _ = ledger_counts(before_dir / "facts.json")
            after_ledger, historical_positions = ledger_counts(
                after_dir / "facts.json", position_pin if mode == "reviewed_sequence" else None,
            )
            for key in sorted(before_ledger.keys() | after_ledger.keys()):
                old_count, new_count = before_ledger[key], after_ledger[key]
                if old_count != new_count or key[1] in ("court_pair", "scoring_team"):
                    ledger_rows.append((mode, variant, *key, old_count, new_count))
            series = report[mode]["downstream"][variant] = {
                "historical_position_facts_outside_comparison": historical_positions,
                "scoring_team_across_gap": verify_scoring_teams(
                    after_dir / "facts.json", new, reference, audit_after["identity_mapping_fit_on_train"],
                ),
            }
            for reading in ("strict", "practical"):
                previous, current = (stats_cells(path / "statistics.json", reading) for path in (before_dir, after_dir))
                changed = list(changed_records(previous, current))
                for key, left, right in changed:
                    stats_rows.append((mode, variant, reading, *key, json.dumps(left), json.dumps(right)))
                    metric = mode, variant, reading, key[0]
                    changed_by_metric[metric] += 1
                    old_value, new_value = (left or {}).get("value"), (right or {}).get("value")
                    if old_value != new_value:
                        value_rows.append((mode, variant, reading, *key, old_value, new_value))
                        value_changed_by_metric[metric] += 1
                series[reading] = {
                    "before": len(previous), "after": len(current), "changed": len(changed),
                    "value_changed": sum((left or {}).get("value") != (right or {}).get("value") for _, left, right in changed),
                }
    dump(output / "comparison.json", report)
    write_csv(output / "assignment-counts.csv",
              ("mode", "stage", "split", "reason", "rows", "frames", "median_frames", "max_frames"), pair_rows)
    write_csv(output / "baseline-gap-distribution.csv",
              ("mode", "grain", "split", "category", "rows", "frames", "median_frames", "max_frames", "histogram"), gap_rows)
    write_csv(output / "fact-diff.csv",
              ("mode", "variant", "split", "kind", "decision", "reason", "before", "after"), ledger_rows)
    write_csv(output / "changed-cells.csv",
              ("mode", "variant", "reading", "metric", "subject_type", "subject", "bin_version", "filters", "before", "after"), stats_rows)
    write_csv(output / "changed-cell-values.csv",
              ("mode", "variant", "reading", "metric", "subject_type", "subject", "bin_version", "filters", "before_value", "after_value"), value_rows)
    write_csv(output / "changed-cells-by-metric.csv",
              ("mode", "variant", "reading", "metric", "changed_cells", "changed_values"),
              ((*key, count, value_changed_by_metric[key]) for key, count in sorted(changed_by_metric.items())))
    write_csv(output / "attribution-diff.csv",
              ("mode", "kind", "clip", "key", "before", "after"), attribution_rows)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
